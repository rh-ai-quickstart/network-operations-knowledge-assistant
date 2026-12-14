"""Regression checks for surviving transient host and control-plane failures.

Covers the two failure shapes observed on dev02: a flaky local resolver
killing ``helm``/``oc`` mid-activation, and the same blips forfeiting the
deployment lease through a single failed renewal.
"""

import json
from unittest.mock import Mock

import pytest
from noka_cli import cluster, state
from noka_cli.cluster import UpError
from noka_cli.state import _ReleaseLease


def test_transient_command_failure_is_retried(monkeypatch):
    attempts = []

    def flaky(*args, payload=None, timeout=None):
        attempts.append(args)
        if len(attempts) < cluster.COMMAND_ATTEMPTS:
            raise UpError(
                "helm failed: Error: Kubernetes cluster unreachable: "
                'Get "https://api.example:6443/version": dial tcp: lookup '
                "api.example on 127.0.0.53:53: server misbehaving"
            )
        return "recovered"

    monkeypatch.setattr(cluster, "command", flaky)
    monkeypatch.setattr(cluster, "COMMAND_RETRY_SECONDS", 0)
    assert cluster.command_with_retry("helm", "version") == "recovered"
    assert len(attempts) == cluster.COMMAND_ATTEMPTS


def test_non_transient_command_failure_is_not_retried(monkeypatch):
    calls = []

    def rejected(*args, payload=None, timeout=None):
        calls.append(args)
        raise UpError("helm failed: Error: rendered manifests contain a resource that exists")

    monkeypatch.setattr(cluster, "command", rejected)
    monkeypatch.setattr(cluster, "COMMAND_RETRY_SECONDS", 0)
    with pytest.raises(UpError):
        cluster.command_with_retry("helm", "upgrade", "noka")
    assert len(calls) == 1


def test_payload_commands_are_never_retried(monkeypatch):
    calls = []

    def failing(*args, payload=None, timeout=None):
        calls.append(payload)
        raise UpError("oc failed: request rejected")

    monkeypatch.setattr(cluster, "command", failing)
    monkeypatch.setattr(cluster, "COMMAND_RETRY_SECONDS", 0)
    with pytest.raises(UpError):
        cluster.command_with_retry("oc", "apply", payload='{"kind": "ConfigMap"}')
    assert calls == ['{"kind": "ConfigMap"}']


def _lease_with_update(update):
    lease = _ReleaseLease(Mock(), "noka")
    lease.update = update
    return lease


def test_lease_renewal_tolerates_transient_failures(monkeypatch):
    monkeypatch.setattr(state, "RENEW_SECONDS", 0)
    monkeypatch.setattr(state, "LEASE_TOLERANCE_SECONDS", 60)
    successes = []

    def flaky_update():
        # Three transient failures, then a successful renewal.
        if len(successes) == 0 and flaky_update.failures < 3:
            flaky_update.failures += 1
            raise UpError("oc failed: lookup api.example: server misbehaving")
        successes.append(True)

    flaky_update.failures = 0
    lease = _lease_with_update(flaky_update)
    original_wait = lease.stop.wait

    def stop_after_recovery(timeout):
        if successes:
            lease.stop.set()
        return original_wait(timeout)

    lease.stop.wait = stop_after_recovery
    lease.renew()
    assert successes, "renewal never recovered"
    assert not lease.lost.is_set()


def test_lease_renewal_stops_once_another_holder_could_acquire(monkeypatch):
    monkeypatch.setattr(state, "RENEW_SECONDS", 0)
    monkeypatch.setattr(state, "LEASE_TOLERANCE_SECONDS", 0)
    lease = _lease_with_update(Mock(side_effect=UpError("oc failed: connection refused")))
    lease.renew()
    assert lease.lost.is_set()


class _RecordingCluster:
    """Minimal cluster double for apply-level regression checks."""

    namespace = "test"

    def __init__(self, record=b""):
        self.record = record
        self.applied = []

    def get(self, kind, name="", *flags):
        return {"data": {"state.json": self.record}} if self.record else {}

    def apply(self, manifest, *, force=False):
        self.applied.append((manifest, force))


def test_state_save_forces_field_ownership():
    # A manual oc patch on the state ConfigMap takes field ownership;
    # every later save must take it back instead of wedging behind a
    # managed-fields conflict reported as a bare "request rejected".
    recording = _RecordingCluster(record='{"failure": "manual edit"}')
    release_state = state.ReleaseState(recording, "noka")
    release_state.save(attempt="noka-abc")
    manifest, force = recording.applied[0]
    assert force, "state.save must apply with --force-conflicts"
    saved = json.loads(manifest["data"]["state.json"])
    assert saved["attempt"] == "noka-abc"


def test_apply_names_the_api_error_for_non_secret_manifests(monkeypatch):
    def conflict(*args, payload=None, timeout=None):
        failure = UpError("oc failed: request rejected")
        failure.detail = (
            "Apply failed with 1 conflict: conflict with kubectl-patch "
            "using v1: .data.state.json"
        )
        raise failure

    monkeypatch.setattr(cluster, "command", conflict)
    cluster_obj = cluster.Cluster("test", context="dummy")
    cluster_obj.check_write = lambda: None
    manifest = {"apiVersion": "v1", "kind": "ConfigMap", "metadata": {"name": "noka-up"}}
    with pytest.raises(UpError) as raised:
        cluster_obj.apply(manifest)
    assert "conflict with kubectl-patch" in str(raised.value)


def test_apply_keeps_secret_echo_redacted(monkeypatch):
    def rejected(*args, payload=None, timeout=None):
        failure = UpError("oc failed: request rejected")
        failure.detail = "secret data leaked in the echo"
        raise failure

    monkeypatch.setattr(cluster, "command", rejected)
    cluster_obj = cluster.Cluster("test", context="dummy")
    cluster_obj.check_write = lambda: None
    manifest = {"apiVersion": "v1", "kind": "Secret", "metadata": {"name": "noka-up"}}
    with pytest.raises(UpError) as raised:
        cluster_obj.apply(manifest)
    assert "leaked" not in str(raised.value)
