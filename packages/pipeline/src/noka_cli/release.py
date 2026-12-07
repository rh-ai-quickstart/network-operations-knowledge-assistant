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

    def apply(self, values: dict) -> int:
        checksum = command(
            "sh",
            str(self.root / "scripts/ogx-run-config-checksum.sh"),
            self.name,
            str(self.chart),
            self.cluster.namespace,
            *self._write_values(values),
        ).strip()
        deployment = deepcopy(values)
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
        return int(self.status()["version"])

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
