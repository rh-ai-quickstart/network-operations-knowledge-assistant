"""Render a private chart copy and apply only the current deployment phase."""

import hashlib
import json
import shutil
from copy import deepcopy
from pathlib import Path

import yaml

from .cluster import HELM_TIMEOUT, Cluster, UpError, command, wait_for

SEED_TIMEOUT = 60 * 60
JOB_TEMPLATES = {"bootstrap": "bootstrap", "seed": "seed", "modelSync": "model-sync"}
JOB_HASH_LENGTH = 12

# The ownership keys Helm validates before adopting an existing object.
HELM_MANAGED_BY = "app.kubernetes.io/managed-by"
HELM_RELEASE_NAME = "meta.helm.sh/release-name"
HELM_RELEASE_NAMESPACE = "meta.helm.sh/release-namespace"
HELM_CHART_LABEL = "helm.sh/chart"
HELM_INSTANCE_LABEL = "app.kubernetes.io/instance"

# Chart-rendered claims whose request must never fall below the live
# claim: the API rejects decrease patches, failing the whole upgrade
# after the durable storage was once grown. Maps the rendered claim name
# to the values path its size comes from; a grown claim without an entry
# fails loudly instead of surfacing as a cryptic mid-upgrade API error.
PVC_VALUES_PATHS = {
    "model-cache": ("llm-service", "modelCache", "size"),
    "s4-data": ("aws-compatible-storage", "storage", "data", "size"),
    "sdg-teacher-cache": ("sdg", "teacher", "cacheSize"),
}
STORAGE_UNITS = {
    "Ki": 1024,
    "Mi": 1024**2,
    "Gi": 1024**3,
    "Ti": 1024**4,
    "Pi": 1024**5,
    "Ei": 1024**6,
}


def storage_bytes(quantity: str) -> int:
    """Kubernetes storage quantity to bytes (binary suffixes, as here)."""
    text = str(quantity).strip()
    for suffix, unit in STORAGE_UNITS.items():
        if text.endswith(suffix):
            return int(text[: -len(suffix)]) * unit
    return int(text)


def _live_items(cluster: Cluster, kind: str) -> dict[str, dict]:
    """Existing objects of a kind in the namespace, by name."""
    try:
        listing = cluster.get(kind)
    except UpError:
        # An unreadable kind (missing CRD) is Helm's error to raise.
        return {}
    return {item["metadata"]["name"]: item for item in listing.get("items", [])}


def reconcile_storage(values: dict, manifests: list[dict], live: dict[str, dict]) -> bool:
    """Raise chart PVC values to the size of grown durable claims.

    Claims only grow, so a rendered request below the live claim is a
    shrink patch the API rejects. Returns True when values changed.
    """
    changed = False
    for manifest in manifests:
        if manifest.get("kind") != "PersistentVolumeClaim":
            continue
        name = manifest["metadata"]["name"]
        claim = live.get(name)
        if not claim:
            continue
        rendered = manifest["spec"]["resources"]["requests"]["storage"]
        existing = claim["spec"]["resources"]["requests"]["storage"]
        if storage_bytes(existing) <= storage_bytes(rendered):
            continue
        path = PVC_VALUES_PATHS.get(name)
        if not path:
            raise UpError(
                f"Claim {name} requests {existing}, larger than the chart's "
                f"{rendered}, and no values path is known to raise it. Grow the "
                "chart value or delete the claim."
            )
        node = values
        for key in path[:-1]:
            node = node[key]
        node[path[-1]] = existing
        print(f"Raised {name} to {existing} to match the durable claim", flush=True)
        changed = True
    return changed


def _adoptable(manifest: dict, metadata: dict, release: str, namespace: str) -> bool:
    labels = metadata.get("labels") or {}
    annotations = metadata.get("annotations") or {}
    owner = annotations.get(HELM_RELEASE_NAME)
    owner_namespace = annotations.get(HELM_RELEASE_NAMESPACE)
    if owner not in (None, "", release) or owner_namespace not in (None, "", namespace):
        raise UpError(
            f"{manifest['kind']} {metadata['name']} belongs to Helm release {owner}; "
            "resolve the conflict manually."
        )
    manager = labels.get(HELM_MANAGED_BY)
    if manager not in (None, "", "Helm"):
        return False
    if owner == release and owner_namespace == namespace:
        return manager != "Helm"
    chart = manifest["metadata"].get("labels", {}).get(HELM_CHART_LABEL)
    return bool(
        chart
        and labels.get(HELM_CHART_LABEL) == chart
        and labels.get(HELM_INSTANCE_LABEL) == release
    )


def adopt_orphans(cluster: Cluster, release: str, manifests: list[dict]) -> None:
    """Recover ownership only where chart and release metadata identify the object."""
    by_kind: dict[str, list[dict]] = {}
    for manifest in manifests:
        if manifest.get("kind") and manifest["metadata"].get("labels", {}).get(HELM_CHART_LABEL):
            by_kind.setdefault(manifest["kind"], []).append(manifest)
    for kind, group in by_kind.items():
        existing = _live_items(cluster, kind)
        for manifest in group:
            name = manifest["metadata"]["name"]
            if name not in existing:
                continue
            metadata = existing[name]["metadata"]
            if not _adoptable(manifest, metadata, release, cluster.namespace):
                continue
            _adopt(cluster, release, kind, metadata)


def _adopt(cluster: Cluster, release: str, kind: str, metadata: dict) -> None:
    ownership = {
        "resourceVersion": metadata["resourceVersion"],
        "annotations": {
            HELM_RELEASE_NAME: release,
            HELM_RELEASE_NAMESPACE: cluster.namespace,
        },
        "labels": {HELM_MANAGED_BY: "Helm"},
    }
    cluster.check_write()
    cluster.oc(
        "patch", kind, metadata["name"], "--type=merge", "-p", json.dumps({"metadata": ownership})
    )
    print(f"Adopted existing {kind} {metadata['name']} into release {release}", flush=True)


def digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def service_name(values: dict, release: str, name: str) -> str:
    return f"{release}-{name}" if values["global"].get("prefixedServiceNames") else name


class Release:
    def __init__(self, cluster: Cluster, name: str, root: Path, workdir: Path):
        self.cluster = cluster
        self.name = name
        self.root = root
        self.chart = workdir / "chart"
        self.values_path = workdir / "resolved-values.yaml"
        shutil.copytree(root / "chart", self.chart)

    def _write_values(self, values: dict) -> tuple[str, ...]:
        self.values_path.write_text(yaml.safe_dump(values))
        return "-f", str(self.values_path)

    def render(self, values: dict, template: str = "") -> list[dict]:
        selected = ("--show-only", f"templates/{template}.yaml") if template else ()
        output = command(
            "helm",
            "template",
            self.name,
            str(self.chart),
            "-n",
            self.cluster.namespace,
            *self._write_values(values),
            *selected,
        )
        return [manifest for manifest in yaml.safe_load_all(output) if manifest]

    def _reconcile_apply(self, values: dict) -> None:
        """Before Helm touches the cluster: grow PVC values to durable
        claims and adopt chart-rendered objects left without ownership."""
        manifests = self.render(values)
        if reconcile_storage(values, manifests, _live_items(self.cluster, "PersistentVolumeClaim")):
            manifests = self.render(values)
        if self.status().get("info", {}).get("status") != "deployed":
            adopt_orphans(self.cluster, self.name, manifests)

    def apply(self, values: dict) -> int:
        deployment = deepcopy(values)
        self._reconcile_apply(deployment)
        checksum = command(
            "sh",
            str(self.root / "scripts/ogx-run-config-checksum.sh"),
            self.name,
            str(self.chart),
            self.cluster.namespace,
            *self._write_values(deployment),
        ).strip()
        if checksum:
            annotations = deployment["ogx-ai"].setdefault("podAnnotations", {})
            annotations["noka.io/ogx-run-config-checksum"] = checksum
        self.cluster.helm(
            "upgrade",
            "--install",
            self.name,
            str(self.chart),
            "--reset-values",
            "--timeout",
            f"{HELM_TIMEOUT}s",
            *self._write_values(deployment),
            write=True,
        )
        self._keep_bucket_storage(deployment)
        return int(self.status()["version"])

    def _keep_bucket_storage(self, values: dict) -> None:
        """Pin helm.sh/resource-policy=keep on the S4 data PVC after apply.

        The aws-compatible-storage subchart has no per-PVC annotation hook
        (commonAnnotations would keep every workload on uninstall), and
        its bucket PVC is helm-owned: without this annotation an uninstall
        deletes the PVC and with it the frozen dataset, model mirrors,
        and promoted checkpoints.
        """
        subchart = values.get("aws-compatible-storage", {})
        storage = (subchart.get("storage") or {}).get("data") or {}
        pvc = (
            storage.get("existingClaim")
            or f"{subchart.get('fullnameOverride') or 'aws-compatible-storage'}-data"
        )
        self.cluster.oc("annotate", "pvc", pvc, "helm.sh/resource-policy=keep", "--overwrite")

    def status(self) -> dict:
        try:
            return json.loads(self.cluster.helm("status", self.name, "-o", "json"))
        except UpError as error:
            if "release: not found" not in str(error):
                raise
            return {}

    def values(self) -> dict:
        return json.loads(self.cluster.helm("get", "values", self.name, "-o", "json")) or {}

    def rollback(self, revision: int) -> None:
        self.cluster.helm(
            "rollback",
            self.name,
            str(revision),
            "--no-hooks",
            "--timeout",
            f"{HELM_TIMEOUT}s",
            write=True,
        )

    def run_job(self, values: dict, name: str, job: str, *, retry: bool = False) -> None:
        current = self.cluster.get("job", name)
        if retry and job_condition(current, "Failed"):
            self.cluster.delete("job", name)
            wait_for(
                f"failed Job {name} to be deleted", lambda: not self.cluster.get("job", name), 120
            )
            current = {}
        if not current:
            job_values = deepcopy(values)
            job_values["orchestration"]["jobs"] = {f"{job}Name": name}
            manifests = self.render(job_values, JOB_TEMPLATES[job])
            if len(manifests) != 1 or manifests[0].get("kind") != "Job":
                raise UpError(f"Expected one Job from the {job} template.")
            self.cluster.apply(manifests[0])
        wait_for(f"Job {name}", lambda: self.job_complete(name), SEED_TIMEOUT)

    def job_complete(self, name: str) -> bool:
        current = self.cluster.get("job", name)
        if job_condition(current, "Failed"):
            raise UpError(f"Job {name} failed. Inspect its logs and use make up RETRY_FAILED=1.")
        return job_condition(current, "Complete")


def job_condition(job: dict, condition: str) -> bool:
    return any(
        entry.get("type") == condition and entry.get("status") == "True"
        for entry in job.get("status", {}).get("conditions", ())
    )


def job_name(release: str, job: str, identity: str) -> str:
    return f"{release[:30]}-{JOB_TEMPLATES[job]}-{digest([release, identity])[:JOB_HASH_LENGTH]}"
