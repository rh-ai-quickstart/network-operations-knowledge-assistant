"""Regression checks for surviving transient host and control-plane failures.

Covers the two failure shapes observed on dev02: a flaky local resolver
killing ``helm``/``oc`` mid-activation, and the same blips forfeiting the
deployment lease through a single failed renewal.
"""

import json
from unittest.mock import Mock

import pytest
from noka_cli import cluster, deploy, state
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
            "Apply failed with 1 conflict: conflict with kubectl-patch using v1: .data.state.json"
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


def _pipeline_with_fake_runs(monkeypatch, token_provider=None):
    """A Pipeline whose run API is replaced by a recording fake."""
    from noka_pipeline import up_pipeline

    pipeline = up_pipeline.Pipeline(
        "https://dspa.example", "stale-token", "noka", token_provider=token_provider
    )
    monkeypatch.setattr(pipeline, "_build_client", lambda token: None)
    return pipeline


def test_expired_token_is_refreshed_and_call_retried(monkeypatch):
    from kfp_server_api.exceptions import ApiException

    pipeline = _pipeline_with_fake_runs(monkeypatch, token_provider=lambda: "fresh-token")
    attempts = []

    class _Runs:
        def run_service_get_run(self, run_id, _request_timeout=None):
            attempts.append(run_id)
            if len(attempts) == 1:
                raise ApiException(status=401, reason="Unauthorized")
            return Mock(run_id=run_id, state="RUNNING", run_details=None)

    pipeline._runs = _Runs()
    status = pipeline.get_run("run-1")
    assert attempts == ["run-1", "run-1"]
    assert status.state == "running"


def test_retry_rebinds_to_the_rebuilt_client(monkeypatch):
    from kfp_server_api.exceptions import ApiException

    pipeline = _pipeline_with_fake_runs(monkeypatch, token_provider=lambda: "fresh-token")
    served_by = []

    class _Runs:
        def __init__(self, name):
            self.name = name

        def run_service_get_run(self, run_id, _request_timeout=None):
            served_by.append(self.name)
            if self.name == "stale-token":
                raise ApiException(status=401, reason="Unauthorized")
            return Mock(run_id=run_id, state="RUNNING", run_details=None)

    def build(token):
        pipeline._runs = _Runs(token)

    monkeypatch.setattr(pipeline, "_build_client", build)
    build("stale-token")
    pipeline.get_run("run-1")
    assert served_by == ["stale-token", "fresh-token"]


def test_401_without_provider_still_fails(monkeypatch):
    from kfp_server_api.exceptions import ApiException

    pipeline = _pipeline_with_fake_runs(monkeypatch)

    class _Runs:
        def run_service_get_run(self, run_id, _request_timeout=None):
            raise ApiException(status=401, reason="Unauthorized")

    pipeline._runs = _Runs()
    with pytest.raises(Exception) as raised:
        pipeline.get_run("run-1")
    assert "HTTP 401" in str(raised.value)
    assert not getattr(raised.value, "retryable", False)


def test_non_401_failure_is_not_refreshed(monkeypatch):
    from kfp_server_api.exceptions import ApiException

    provider_calls = []

    pipeline = _pipeline_with_fake_runs(
        monkeypatch,
        token_provider=lambda: provider_calls.append("called") or "fresh-token",
    )

    class _Runs:
        def run_service_get_run(self, run_id, _request_timeout=None):
            raise ApiException(status=404, reason="Not Found")

    pipeline._runs = _Runs()
    with pytest.raises(Exception) as raised:
        pipeline.get_run("run-1")
    assert "HTTP 404" in str(raised.value)
    assert provider_calls == []


def _state_with(values):
    recording = _RecordingCluster(record=json.dumps(values))
    return state.ReleaseState(recording, "noka"), recording


def test_recreated_release_resets_stale_verified_revision():
    # The helm release was reinstalled while the state ConfigMap survived;
    # verified_revision 37 points at a history the recreated release
    # (now at revision 7) never had, and rolling back to it fails with
    # "release has no 37 version".
    release_state, recording = _state_with(
        {
            "verified_revision": 37,
            "verified_checkpoint": "s3://old",
            "verified_phase": "abc",
            "verified_training_digest": "training",
        }
    )
    status = {"version": 7, "info": {"first_deployed": "2026-12-14 16:45:25 +0200"}}
    assert deploy._verified_revision(status, release_state) == 0
    saved = json.loads(recording.applied[0][0]["data"]["state.json"])
    assert saved["verified_revision"] == 0
    assert saved["verified_checkpoint"] == ""
    assert saved["verified_training_digest"] == ""
    assert saved["verified_phase"] == ""


def test_matching_generation_keeps_verified_revision():
    release_state, _ = _state_with(
        {"verified_revision": 3, "verified_release": "2026-12-14 16:45:25 +0200"}
    )
    status = {"version": 5, "info": {"first_deployed": "2026-12-14 16:45:25 +0200"}}
    assert deploy._verified_revision(status, release_state) == 3


def test_generation_mismatch_resets_even_within_live_history():
    release_state, recording = _state_with(
        {"verified_revision": 3, "verified_release": "old-generation"}
    )
    status = {"version": 5, "info": {"first_deployed": "new-generation"}}
    assert deploy._verified_revision(status, release_state) == 0
    saved = json.loads(recording.applied[0][0]["data"]["state.json"])
    assert saved["verified_release"] == ""


def test_legacy_revision_within_live_history_is_kept():
    release_state, _ = _state_with({"verified_revision": 3})
    status = {"version": 5, "info": {"first_deployed": "whenever"}}
    assert deploy._verified_revision(status, release_state) == 3


def test_version_wait_probe_rides_out_retryable_dspa_errors():
    from noka_pipeline.up_pipeline import PipelineError, PipelineVersion

    class _Pipeline:
        def __init__(self):
            self.calls = 0

        def find_version(self, compiled):
            self.calls += 1
            if self.calls == 1:
                raise PipelineError("DSPA could not connect", retryable=True)
            return PipelineVersion("pipe-1", "version-1")

    pipeline = _Pipeline()
    # The first probe swallows the transient error; wait_for polls again.
    assert deploy._find_version(pipeline, object()) is None
    assert deploy._find_version(pipeline, object()) == PipelineVersion("pipe-1", "version-1")


def test_version_wait_probe_raises_terminal_dspa_errors():
    from noka_pipeline.up_pipeline import PipelineError

    class _Pipeline:
        def find_version(self, compiled):
            raise PipelineError("DSPA pipeline_service_list_pipelines failed (HTTP 404)")

    with pytest.raises(PipelineError, match="HTTP 404"):
        deploy._find_version(_Pipeline(), object())


def test_link_version_crs_stamps_store_linkage():
    from noka_pipeline.up_pipeline import CompiledPipeline

    calls = []

    class _Cluster:
        def oc(self, *args):
            calls.append(args)
            return "uid-1\n" if args[0] == "get" else ""

    compiled = (CompiledPipeline("noka-fine-tuning", "noka-fine-tuning-abc", "digest", True), None)
    deploy._link_version_crs(_Cluster(), compiled)
    get_call, patch_call = calls
    assert get_call[:3] == ("get", "pipeline", "noka-fine-tuning")
    assert patch_call[:3] == ("patch", "pipelineversion", "noka-fine-tuning-abc")
    metadata = json.loads(patch_call[5])["metadata"]
    assert metadata["labels"]["pipelines.kubeflow.org/pipeline-id"] == "uid-1"
    owner = metadata["ownerReferences"][0]
    assert (owner["name"], owner["uid"]) == ("noka-fine-tuning", "uid-1")
