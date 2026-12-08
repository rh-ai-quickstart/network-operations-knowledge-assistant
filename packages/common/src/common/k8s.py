"""Minimal Kubernetes API client for the fine-tuning pipeline steps.

The pipeline's orchestration steps (``launch-trainjob``, ``eval-endpoints``,
``promote-checkpoint``) run in pods with the standard service-account
projection: API server from KUBERNETES_SERVICE_HOST/_PORT, bearer token and
CA from /var/run/secrets/kubernetes.io/serviceaccount/. Off-cluster
overrides for local experimentation: K8S_API_URL, K8S_TOKEN, K8S_CA_FILE,
K8S_NAMESPACE.

Only the operations the chain needs — server-side apply (create or
update), get, delete — for exactly the kinds the chain manages. No CRD
discovery: kind -> (group, version, plural) is an explicit table, so an
unsupported kind is a loud build-time error, not a silent 404. Follows
the common.mlflow registry conventions (stdlib-shaped errors, per-connection
CA) but uses requests, already a common dependency.
"""

import json
import os
from pathlib import Path
from uuid import UUID

import requests

EVALUATION_PREDICTOR_SUFFIX_LENGTH = 20
EVALUATION_OGX_PORT = 8321
RUN_LOCAL_EMBEDDING = "run-local"

SA_TOKEN_FILE = Path("/var/run/secrets/kubernetes.io/serviceaccount/token")
SA_CA_FILE = Path("/var/run/secrets/kubernetes.io/serviceaccount/ca.crt")
SA_NAMESPACE_FILE = Path("/var/run/secrets/kubernetes.io/serviceaccount/namespace")
FIELD_MANAGER = "noka-bootstrap"
REQUEST_TIMEOUT_SECONDS = 30.0

# (group, version, plural) per managed kind; group "" is core v1.
KIND_API = {
    "ConfigMap": ("", "v1", "configmaps"),
    "Deployment": ("apps", "v1", "deployments"),
    "EndpointSlice": ("discovery.k8s.io", "v1", "endpointslices"),
    "InferenceService": ("serving.kserve.io", "v1beta1", "inferenceservices"),
    "NetworkPolicy": ("networking.k8s.io", "v1", "networkpolicies"),
    "Pod": ("", "v1", "pods"),
    "ReplicaSet": ("apps", "v1", "replicasets"),
    "Service": ("", "v1", "services"),
    "TrainJob": ("trainer.kubeflow.org", "v1alpha1", "trainjobs"),
}


def evaluation_resource_name(run_id: str, role: str) -> str:
    return f"noka-eval-{role}-{UUID(run_id).hex}"


def evaluation_ogx_url(run_id: str) -> str:
    return f"http://{evaluation_resource_name(run_id, 'ogx')}:{EVALUATION_OGX_PORT}"


def evaluation_predictor_name(run_id: str, role: str) -> str:
    # KServe appends "-predictor-<namespace>" in its default hostname.
    suffix = UUID(run_id).hex[-EVALUATION_PREDICTOR_SUFFIX_LENGTH:]
    return f"noka-eval-{role}-{suffix}"


class K8sError(Exception):
    """Kubernetes API request failed (non-2xx beyond tolerated, or transport)."""


class K8sClient:
    """Authenticated client for one namespace of the cluster API."""

    def __init__(
        self,
        api_url: str | None = None,
        token: str | None = None,
        ca_file: str | None = None,
        namespace: str | None = None,
    ) -> None:
        host = os.environ.get("KUBERNETES_SERVICE_HOST", "")
        port = os.environ.get("KUBERNETES_SERVICE_PORT", "443")
        # An empty in-cluster host must not become "https://:443" — a
        # URL that looks configured but cannot work; leave it empty so
        # the required-fields check below names the real problem.
        in_cluster_url = f"https://{host}:{port}" if host else ""
        self.api_url = (api_url or os.environ.get("K8S_API_URL") or in_cluster_url).rstrip("/")
        self.token = token or os.environ.get("K8S_TOKEN") or _read_file(SA_TOKEN_FILE)
        self.ca_file = ca_file or os.environ.get("K8S_CA_FILE") or str(SA_CA_FILE)
        self.namespace = (
            namespace or os.environ.get("K8S_NAMESPACE") or _read_file(SA_NAMESPACE_FILE)
        )
        if not (self.api_url and self.token and self.namespace):
            raise K8sError(
                "Kubernetes API address, token, and namespace are all required "
                "(in-cluster service-account projection, or K8S_API_URL/K8S_TOKEN/"
                "K8S_NAMESPACE)"
            )
        # One session for the client's lifetime: a new Session per request
        # leaked a connection pool (and its sockets) on every API call.
        self._session = requests.Session()

    def close(self) -> None:
        """Release the underlying HTTP session's connections."""
        self._session.close()

    def __enter__(self) -> "K8sClient":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def apply(self, manifest: dict) -> dict:
        """Create or update one object via server-side apply; returns it.

        The manifest must carry apiVersion, kind, and metadata.name. JSON
        is valid apply-patch YAML, so the manifest is sent as-is.
        """
        kind = manifest.get("kind")
        name = (manifest.get("metadata") or {}).get("name")
        if kind not in KIND_API:
            raise K8sError(f"unsupported kind for apply: {kind!r}")
        if not name:
            raise K8sError(f"{kind} manifest has no metadata.name")
        response = self._request(
            "PATCH",
            self._url(kind, name),
            params={"fieldManager": FIELD_MANAGER, "force": "true"},
            headers={"Content-Type": "application/apply-patch+yaml"},
            body=manifest,
        )
        return response

    def get(self, kind: str, name: str) -> dict | None:
        """One object as raw JSON, or None when it does not exist."""
        self._check_kind(kind)
        return self._request("GET", self._url(kind, name), tolerated_codes=(404,))

    def create(self, manifest: dict) -> dict | None:
        """Create without adopting an existing name. A conflict returns None."""
        return self._request(
            "POST",
            self._url(manifest["kind"]),
            headers={"Content-Type": "application/json"},
            body=manifest,
            tolerated_codes=(409,),
        )

    def list(self, kind: str, *, label_selector: str) -> list[dict]:
        """Return all objects with the given labels in this namespace."""
        resources = []
        params = {"labelSelector": label_selector, "limit": "500"}
        while True:
            page = self._request("GET", self._url(kind), params=params)
            resources.extend(page["items"])
            continuation = page.get("metadata", {}).get("continue")
            if not continuation:
                return resources
            params["continue"] = continuation

    def delete(self, kind: str, name: str, *, uid: str | None = None) -> bool:
        """Delete one object; True when deleted, False when already gone."""
        self._check_kind(kind)
        options = (
            {"preconditions": {"uid": uid}, "propagationPolicy": "Foreground"} if uid else None
        )
        self._request(
            "DELETE",
            self._url(kind, name),
            body=options,
            tolerated_codes=(404,),
            headers={"Content-Type": "application/json"} if options else None,
        )
        return True

    def _url(self, kind: str, name: str = "") -> str:
        self._check_kind(kind)
        group, version, plural = KIND_API[kind]
        resource_root = (
            f"{self.api_url}/api/{version}"
            if not group
            else f"{self.api_url}/apis/{group}/{version}"
        )
        collection = f"{resource_root}/namespaces/{self.namespace}/{plural}"
        return f"{collection}/{name}" if name else collection

    def _check_kind(self, kind: str) -> None:
        if kind not in KIND_API:
            raise K8sError(f"unsupported kind: {kind!r}")

    def _request(
        self,
        method: str,
        url: str,
        params: dict | None = None,
        headers: dict | None = None,
        body: dict | None = None,
        tolerated_codes: tuple[int, ...] = (),
    ) -> dict | None:
        request = requests.Request(
            method,
            url,
            params=params,
            headers={**(headers or {}), "Authorization": f"Bearer {self.token}"},
            data=json.dumps(body).encode() if body is not None else None,
        )
        try:
            response = self._session.send(
                request.prepare(),
                timeout=REQUEST_TIMEOUT_SECONDS,
                verify=self.ca_file if Path(self.ca_file).is_file() else True,
            )
        except requests.RequestException as error:
            raise K8sError(f"Kubernetes API unreachable for {method} {url}: {error}") from error
        if response.status_code in tolerated_codes:
            return None
        if not response.ok:
            raise K8sError(
                f"Kubernetes API {method} {url} failed: HTTP {response.status_code} "
                f"{response.text[:500]}"
            )
        return response.json() if response.content else {}


def _read_file(path: Path) -> str:
    try:
        return path.read_text().strip()
    except OSError:
        return ""
