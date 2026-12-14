"""Persist deployment progress and serialize changes per release."""

import json
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from threading import Event, Thread
from uuid import uuid4

from .cluster import Cluster, UpError

LEASE_SECONDS = 120
RENEW_SECONDS = 15
# Stop retrying a failing renewal this long after the last success: the
# lease is still unexpired then, so ownership can never overlap with a new
# holder, while a transient control-plane or DNS failure cannot forfeit it.
LEASE_TOLERANCE_SECONDS = LEASE_SECONDS - RENEW_SECONDS


def _resource(kind: str, version: str, name: str, namespace: str) -> dict:
    return {
        "apiVersion": version,
        "kind": kind,
        "metadata": {"name": name, "namespace": namespace},
    }


class ReleaseState:
    def __init__(self, cluster: Cluster, release: str):
        self.cluster = cluster
        self.name = f"{release}-up"
        record = cluster.get("configmap", self.name)
        self.values = json.loads(record.get("data", {}).get("state.json", "{}"))

    def save(self, **values: object) -> None:
        self.values.update(values)
        record = _resource("ConfigMap", "v1", self.name, self.cluster.namespace)
        record["data"] = {"state.json": json.dumps(self.values, sort_keys=True)}
        # The state ConfigMap is wholly the orchestrator's: a manual edit
        # (oc patch) would otherwise take field ownership and wedge every
        # later save behind a managed-fields conflict.
        self.cluster.apply(record, force=True)


class _ReleaseLease:
    def __init__(self, cluster: Cluster, release: str):
        self.cluster = cluster
        self.name = f"{release}-up"
        self.holder = str(uuid4())
        self.lost = Event()
        self.stop = Event()

    def check(self) -> None:
        if self.lost.is_set():
            raise UpError("Lost the deployment lease. Run make up to reconcile the release.")

    def update(self, *, acquire: bool = False, release: bool = False) -> None:
        record = self.cluster.get("lease", self.name)
        current = record.get("spec", {})
        now = datetime.now(UTC)
        holder = current.get("holderIdentity")
        if holder and holder != self.holder:
            latest = datetime.fromisoformat(current["renewTime"])
            if not acquire or now < latest + timedelta(seconds=current["leaseDurationSeconds"]):
                raise UpError("Another make up owns this release. Wait for it to finish.")
        if not acquire and holder != self.holder:
            raise UpError("Deployment lease ownership changed.")
        manifest = record or _resource(
            "Lease", "coordination.k8s.io/v1", self.name, self.cluster.namespace
        )
        manifest["spec"] = {
            "holderIdentity": "" if release else self.holder,
            "renewTime": now.isoformat(timespec="microseconds").replace("+00:00", "Z"),
            "leaseDurationSeconds": LEASE_SECONDS,
        }
        self.cluster.oc("replace" if record else "create", "-f", "-", payload=json.dumps(manifest))

    def renew(self) -> None:
        renewed_at = datetime.now(UTC)
        while not self.stop.wait(RENEW_SECONDS):
            try:
                self.update()
                renewed_at = datetime.now(UTC)
            except UpError:
                # A failed renewal does not free the lease until
                # LEASE_SECONDS passes without a renewal, so retry through
                # transient failures and only stop once another operator
                # could legitimately take over.
                expired = datetime.now(UTC) >= renewed_at + timedelta(
                    seconds=LEASE_TOLERANCE_SECONDS
                )
                if expired:
                    self.lost.set()
                    return


@contextmanager
def release_lock(cluster: Cluster, release: str):
    lease = _ReleaseLease(cluster, release)
    lease.update(acquire=True)
    thread = Thread(target=lease.renew, daemon=True)
    thread.start()
    cluster.check_write = lease.check
    try:
        yield
        lease.check()
    finally:
        lease.stop.set()
        thread.join()
        if not lease.lost.is_set():
            try:
                lease.update(release=True)
            except UpError:
                pass  # An unrenewed lease expires even when access was lost.
