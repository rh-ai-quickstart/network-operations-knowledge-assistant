"""Resolve the project's Eval Hub instance and register the benchmark provider.

`EVAL_HUB_CREATE=true` lets a fresh cluster reach the split gate without
manual Eval Hub setup: the chart renders the EvalHub custom resource (the
TrustyAI operator reconciles it), `make up` pre-applies that rendered
manifest so the route is known before the split-gate compile, adopts it
into the release, and registers the digest-pinned noka-evals image as the
`telecom-qa` benchmark provider. Pre-applying the chart-rendered manifest
keeps helm the owner, so uninstall removes the instance with the release.
"""

import time
from pathlib import Path

from common.telecom_gate import PROVIDER_NAME, provider_definition

from .cluster import API_TIMEOUT, Cluster, UpError
from .release import Release, adopt_orphans

EVALHUB_NAME = "noka-evalhub"
EVALHUB_TEMPLATE = "evalhub"
PROVIDERS_PATH = "/api/v1/evaluations/providers"
READY_TIMEOUT_SECONDS = 600
POLL_SECONDS = 10


def _route_url(cluster: Cluster) -> str:
    route = cluster.get("route", EVALHUB_NAME)
    host = route.get("spec", {}).get("host")
    return f"https://{host}" if host else ""


def _wait_for_ready(cluster: Cluster) -> str:
    """Block until the operator reports the instance Ready; return its URL."""
    deadline = time.monotonic() + READY_TIMEOUT_SECONDS
    while time.monotonic() < deadline:
        resource = cluster.get("evalhub", EVALHUB_NAME)
        conditions = resource.get("status", {}).get("conditions", [])
        if any(c.get("type") == "Ready" and c.get("status") == "True" for c in conditions):
            url = _route_url(cluster)
            if url:
                return url
        time.sleep(POLL_SECONDS)
    raise UpError(
        f"EvalHub {EVALHUB_NAME} did not become Ready within {READY_TIMEOUT_SECONDS}s. "
        "Check the TrustyAI operator (EVALHUB service) is installed on the cluster."
    )


def _register_provider(
    cluster: Cluster, url: str, image: str, tenant: str, ca_file: Path | None = None
) -> str:
    """Upsert the NOKA provider against the instance's REST API."""
    try:
        import httpx
    except ImportError as error:  # pragma: no cover - httpx is a hard dep
        raise UpError("Eval Hub registration requires httpx.") from error
    if "@sha256:" not in image:
        raise UpError("Register the provider with a digest-pinned noka-evals image.")
    token = cluster.oc("whoami", "-t").strip()
    headers = {"Authorization": f"Bearer {token}", "X-Tenant": tenant}
    # A route signed by a private CA fails verification without the trust
    # file; httpx surfaces that as a TransportError, which the retry loop
    # below would spin on for the full timeout.
    verify: bool | str = str(ca_file) if ca_file else True
    # A freshly created instance can answer 503 for a few seconds after
    # the operator reports Ready, while its API warms up: retry 5xx and
    # transport errors, fail fast on anything else.
    deadline = time.monotonic() + READY_TIMEOUT_SECONDS
    last_error: Exception | None = None
    while time.monotonic() < deadline:
        try:
            with httpx.Client(
                base_url=url, headers=headers, timeout=API_TIMEOUT, verify=verify
            ) as client:
                response = client.get(PROVIDERS_PATH, params={"scope": "tenant"})
                response.raise_for_status()
                matches = [
                    provider
                    for provider in response.json()["items"]
                    if provider["name"] == PROVIDER_NAME
                ]
                if len(matches) > 1:
                    raise UpError(f"Multiple Eval Hub providers named {PROVIDER_NAME}.")
                definition = provider_definition(image)
                if matches:
                    provider_id = matches[0]["resource"]["id"]
                    response = client.put(f"{PROVIDERS_PATH}/{provider_id}", json=definition)
                else:
                    response = client.post(PROVIDERS_PATH, json=definition)
                response.raise_for_status()
                return response.json()["resource"]["id"]
        except httpx.HTTPStatusError as error:
            if error.response.status_code < 500:
                # main() reports OSError/UpError/PipelineError/ValueError;
                # a raw httpx error would traceback instead of failing clean.
                raise UpError(
                    f"Eval Hub provider registration failed (HTTP {error.response.status_code})."
                ) from error
            last_error = error
        except httpx.TransportError as error:
            last_error = error
        time.sleep(POLL_SECONDS)
    raise UpError(f"Eval Hub registration did not succeed: {last_error}")


def ensure_evalhub_url(release: Release, values: dict) -> None:
    """Resolve the gate URL in place, bootstrapping the chart-rendered instance."""
    gate = values["pipelines"]["gate"]
    if gate.get("url"):
        return
    manifests = release.render(values, EVALHUB_TEMPLATE)
    if not manifests:
        raise UpError(
            "gate.create is set but the chart rendered no EvalHub instance; "
            "check pipelines.enabled and pipelines.gate.create."
        )
    cluster = release.cluster
    if not cluster.get("evalhub", EVALHUB_NAME):
        cluster.apply(manifests[0])
        print("Created the EvalHub instance; waiting for the operator.", flush=True)
    # A pre-created or freshly applied instance carries no helm release
    # annotation yet; adopt it so install and uninstall both manage it.
    adopt_orphans(cluster, release.name, manifests)
    gate["url"] = _wait_for_ready(cluster)
    print(f"Using EVAL_HUB_URL={gate['url']}", flush=True)


def register_evalhub_provider(
    cluster: Cluster, gate: dict, image: str, tenant: str, ca_file: Path | None = None
) -> None:
    """Resolve the provider ID in place, registering when missing."""
    if gate.get("providerId"):
        return
    gate["providerId"] = _register_provider(cluster, gate["url"], image, tenant, ca_file=ca_file)
    print(f"Registered Eval Hub provider {gate['providerId']}", flush=True)
