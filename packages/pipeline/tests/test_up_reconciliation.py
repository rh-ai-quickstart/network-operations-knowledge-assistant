"""Regression checks for promotion, first activation, and recovery."""

import hashlib
import json
from contextlib import nullcontext
from dataclasses import replace
from http.client import RemoteDisconnected
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from urllib.error import HTTPError, URLError

import pytest
from noka_cli import checks, cluster, deploy
from noka_cli.checks import _predictor_pod_matches
from noka_cli.cluster import UpError
from noka_cli.config import resolve

ROOT = Path(__file__).resolve().parents[3]
RUN_ID = "3487f781-174f-4553-a7b5-33b7df2e3c3b"
MODEL = "openai/gpt-oss-20b"
URI = f"s3://noka-artifacts/models/{MODEL}/osft/pipeline-{RUN_ID}"


def test_service_health_survives_a_dropped_startup_connection(monkeypatch):
    endpoint = SimpleNamespace(forward=lambda *_args: nullcontext("http://localhost"))
    probe = Mock(side_effect=[RemoteDisconnected("startup connection closed"), b"ready"])
    monkeypatch.setattr(cluster, "request", probe)
    assert not cluster.healthy(endpoint, "ogx-ai", 8321, "/v1/health")
    assert cluster.healthy(endpoint, "ogx-ai", 8321, "/v1/health")


def _gpu_config(tmp_path):
    path = tmp_path / ".env"
    path.write_text("SERVING_DEVICE=gpu\n", encoding="utf-8")
    return resolve(ROOT, path)


def _state(**values):
    return SimpleNamespace(values=values, save=lambda **changes: values.update(changes))


def test_first_activation_waits_with_the_chatbot_held(tmp_path, monkeypatch):
    controller = deploy.Orchestrator(_gpu_config(tmp_path), Mock(), Mock(), retry_failed=False)
    state = _state()
    events = []
    manifest = b"verified checkpoint manifest"
    expected_digest = hashlib.sha256(manifest).hexdigest()
    storage = Mock()
    storage.read.return_value = manifest
    controller._storage = lambda: nullcontext(storage)

    def apply_phase(values):
        assert values["serving"]["promotedManifestSha256"] == expected_digest
        events.append(values["serving"]["holdChatbot"])
        return 3

    controller._apply_phase = apply_phase
    monkeypatch.setattr(deploy, "wait_predictor", lambda *_: events.append("predictor"))
    monkeypatch.setattr(deploy, "wait_moderation", lambda *_: events.append("moderation"))
    monkeypatch.setattr(deploy, "verify_chat", lambda *_: events.append("chat") or "https://chat")

    assert (
        controller._activate(state, deploy.Activation(URI, manifest_sha256=expected_digest), 0)
        == "https://chat"
    )
    assert events == [True, "predictor", "moderation", False, "chat"]
    assert state.values["verified_checkpoint"] == URI
    assert state.values["verified_manifest_sha256"] == expected_digest
    assert controller._activate(state, deploy.Activation(URI), 3) == "https://chat"


def test_failed_first_chat_closes_gate(tmp_path, monkeypatch):
    controller = deploy.Orchestrator(_gpu_config(tmp_path), Mock(), Mock(), retry_failed=False)
    state = _state()
    controller._storage = lambda: nullcontext(Mock())
    phases = []
    controller._apply_phase = lambda values: phases.append(values["serving"]["holdChatbot"]) or 3
    monkeypatch.setattr(deploy, "wait_predictor", lambda *_: None)
    monkeypatch.setattr(deploy, "wait_moderation", lambda *_: None)
    monkeypatch.setattr(deploy, "verify_chat", Mock(side_effect=UpError("chat failed")))

    with pytest.raises(UpError, match="chat failed"):
        controller._activate(state, deploy.Activation(URI), 0)
    assert phases == [True, False, True]
    assert "verified_revision" not in state.values


def test_migration_restores_the_saved_secret_before_helm(tmp_path):
    config = _gpu_config(tmp_path)
    cluster = Mock(namespace=config.namespace)
    keys = {"AWS_ACCESS_KEY_ID": "YQ==", "AWS_SECRET_ACCESS_KEY": "Yg=="}
    cluster.get.side_effect = [
        {},
        {"metadata": {"name": "noka-up-migration-s4-credentials"}, "data": keys},
    ]

    recovered = deploy._prepare_secret(cluster, config, "s4-credentials", None, True)
    assert recovered["data"] == keys
    applies = [call.args[0]["metadata"]["name"] for call in cluster.apply.call_args_list]
    # The primary is restored from the migration copy first, then the
    # migration copy is refreshed from the restored secret.
    assert applies == ["s4-credentials", "noka-up-migration-s4-credentials"]


def test_backing_secrets_keep_a_migration_copy_after_every_run(tmp_path):
    config = _gpu_config(tmp_path)
    cluster = Mock(namespace=config.namespace)
    data = {
        "user": "cG9zdGdyZXM=",
        "password": "cGFzcw==",
        "host": "cGd2ZWN0b3I=",
        "port": "NTQzMg==",
        "dbname": "cmFn",
    }
    existing = {"metadata": {"name": "pgvector"}, "data": data}
    cluster.get.side_effect = [existing, {}]

    recovered = deploy._prepare_secret(cluster, config, "pgvector", None, True)

    assert recovered["data"] == data
    backup = cluster.apply.call_args.args[0]
    assert backup["metadata"]["name"] == "noka-up-migration-pgvector"
    assert backup["data"] == data


def test_fresh_pgvector_credentials_fail_fast_against_a_surviving_database(tmp_path):
    config = _gpu_config(tmp_path)
    cluster = Mock(namespace=config.namespace)
    cluster.get.side_effect = [{}, {}, {"metadata": {"name": "pg-data-pgvector-0"}}]

    with pytest.raises(UpError, match="pg-data-pgvector-0"):
        deploy._prepare_secret(cluster, config, "pgvector", None, False)


def test_promotion_receipt_is_checked_against_the_staged_manifest():
    manifest = b'{"model":"synthetic fixture"}'
    sha = hashlib.sha256(manifest).hexdigest()
    gate = {
        "candidate_manifest_sha256": sha,
        "policy": "noka-three-way-v1",
        "base_model": MODEL,
        "base_revision": "revision",
        "status": "pass",
        "passed": True,
    }
    gate_bytes = json.dumps(gate).encode()
    receipt = {
        "candidate_manifest_sha256": sha,
        "gate_sha256": hashlib.sha256(gate_bytes).hexdigest(),
        "base_model": MODEL,
        "base_revision": "revision",
        "promoted_checkpoint_uri": URI,
        "registry": {"required": True, "version": "1"},
    }
    storage = Mock()
    storage.check_checkpoint.return_value = f"pipeline-{RUN_ID}"
    storage.read.return_value = manifest
    assert deploy._validate_promotion(storage, RUN_ID, MODEL, receipt, gate, gate_bytes) == (
        URI,
        sha,
    )
    storage.read.return_value = b"replaced manifest"
    with pytest.raises(UpError, match="Staged manifest"):
        deploy._validate_promotion(storage, RUN_ID, MODEL, receipt, gate, gate_bytes)


def test_stale_predictor_pod_can_have_the_same_checkpoint():
    fetch = {"name": "fetch-checkpoint", "args": [URI, "/model"]}
    isvc = {
        "metadata": {"name": "gpt-oss-20b-tuned"},
        "spec": {
            "predictor": {
                "initContainers": [fetch],
                "containers": [
                    {"name": "kserve-container", "image": "new-vllm"},
                ],
            }
        },
    }
    pod = {
        "metadata": {"labels": {"serving.kserve.io/inferenceservice": "gpt-oss-20b-tuned"}},
        "spec": {
            "initContainers": [fetch],
            "containers": [
                {"name": "kserve-container", "image": "old-vllm"},
            ],
        },
    }
    assert not _predictor_pod_matches(pod, isvc, URI)
    pod["spec"]["containers"][0]["image"] = "new-vllm"
    assert _predictor_pod_matches(pod, isvc, URI)


@pytest.mark.parametrize("changed", ["dataset", "corpus"])
def test_changed_s4_inputs_invalidate_verified_training(tmp_path, changed):
    config = replace(_gpu_config(tmp_path), dataset_s3_key="uploads/dataset.jsonl")
    controller = deploy.Orchestrator(config, Mock(), Mock(), retry_failed=False)
    controller.compiled = Mock()
    controller._train = Mock(return_value=deploy.Activation(URI))
    controller._apply_phase = Mock()
    controller._seed = Mock()
    storage = Mock()
    storage.freeze_dataset.return_value = "w04-training-datasets/original.jsonl"
    storage.corpus_manifest.return_value = ("s3://bucket/manifest", "original")
    controller._storage = lambda: nullcontext(storage)
    training = deploy.digest(["config", deploy._run_params(config, storage)])
    state = _state(training_config_digest="config", verified_training_digest=training)

    assert controller._reconcile_training(state, URI, "seed", "config").training_digest == training
    controller._train.assert_not_called()

    if changed == "dataset":
        storage.freeze_dataset.return_value = "w04-training-datasets/replacement.jsonl"
    else:
        storage.corpus_manifest.return_value = ("s3://bucket/new-manifest", "replacement")
    controller._reconcile_training(state, URI, "seed", "config")
    controller._train.assert_called_once_with(state, URI, "seed", "config")


def test_dropped_checkpoint_invalidates_the_verified_training_digest(tmp_path):
    # S4 lost the checkpoint, so its digest must go with it: a surviving
    # digest makes _reconcile_training treat the training as still
    # verified and hand an empty checkpoint to activation.
    controller = deploy.Orchestrator(_gpu_config(tmp_path), Mock(), Mock(), retry_failed=False)
    controller._checkpoint_exists = Mock(return_value=False)
    state = _state(verified_checkpoint=URI, verified_training_digest="training")
    assert controller._recorded_checkpoint(state) == ""
    assert state.values["verified_checkpoint"] == ""
    assert state.values["verified_training_digest"] == ""


def test_submit_pins_s4_inputs_and_active_attempt_resumes_without_rereading(tmp_path):
    config = replace(_gpu_config(tmp_path), dataset_s3_key="uploads/dataset.jsonl")
    controller = deploy.Orchestrator(config, Mock(), Mock(), retry_failed=False)
    pipeline = Mock()
    pipeline.submit.return_value = RUN_ID
    version = SimpleNamespace(version_id="version")
    storage = Mock()
    storage.freeze_dataset.return_value = "w04-training-datasets/sha.jsonl"
    storage.corpus_manifest.return_value = ("s3://bucket/manifest", "sha")
    state = _state()

    assert controller._get_or_submit(pipeline, version, state, storage, "config") == RUN_ID
    params = pipeline.submit.call_args.args[2]
    assert params["dataset_s3_key"] == "w04-training-datasets/sha.jsonl"
    assert params["corpus_manifest_uri"] == "s3://bucket/manifest"
    assert params["corpus_manifest_sha256"] == "sha"
    assert state.values["training_digest"] == deploy.digest(["config", params])

    storage.reset_mock()
    assert controller._get_or_submit(pipeline, version, state, storage, "config") == RUN_ID
    assert not storage.mock_calls
    pipeline.submit.assert_called_once()


def _controller_ref(kind, name, uid):
    return {"kind": kind, "name": name, "uid": uid, "controller": True}


def test_predictor_readiness_requires_current_endpoint_ownership(monkeypatch):
    name = "gpt-oss-20b-tuned"
    revision = "deployment.kubernetes.io/revision"
    labels = {"serving.kserve.io/inferenceservice": name}
    sha = "1" * 64
    predictor = {
        "initContainers": [
            {"name": "fetch-checkpoint", "args": [URI, "/model", "--manifest-sha256", sha]}
        ]
    }
    isvc = {
        "metadata": {"name": name, "uid": "isvc", "generation": 9},
        "spec": {"predictor": predictor},
        "status": {"conditions": [{"type": "Ready", "status": "True"}]},
    }
    workload = {
        "metadata": {
            "name": f"{name}-predictor",
            "uid": "deployment",
            "generation": 4,
            "ownerReferences": [_controller_ref("InferenceService", name, "isvc")],
            "annotations": {revision: "3"},
        },
        "status": {"observedGeneration": 4},
    }
    replica = {
        "metadata": {
            "name": "rs",
            "uid": "replica",
            "ownerReferences": [_controller_ref("Deployment", f"{name}-predictor", "deployment")],
            "annotations": {revision: "2"},
        },
    }
    pod = {
        "metadata": {
            "labels": labels,
            "ownerReferences": [_controller_ref("ReplicaSet", "rs", "replica")],
        },
        "spec": predictor,
    }
    cluster = Mock()
    resources = {"inferenceservice": isvc, "deployment": workload, "replicaset": replica}
    cluster.get.side_effect = lambda kind, name: resources[kind]
    cluster.forward.return_value = nullcontext("http://localhost")
    monkeypatch.setattr(checks, "_target_pods", lambda *_: [pod])
    monkeypatch.setattr(
        checks, "request", lambda url: json.dumps({"data": [{"id": MODEL}]}).encode()
    )

    assert not checks._predictor_ready(cluster, "gpt-oss-20b", MODEL, URI, sha)
    replica["metadata"]["annotations"][revision] = "3"
    assert checks._predictor_ready(cluster, "gpt-oss-20b", MODEL, URI, sha)
    assert not checks._predictor_ready(cluster, "gpt-oss-20b", MODEL, URI, "2" * 64)
    isvc["status"]["observedGeneration"] = 3
    assert not checks._predictor_ready(cluster, "gpt-oss-20b", MODEL, URI, sha)
    isvc["status"]["observedGeneration"] = 4
    assert checks._predictor_ready(cluster, "gpt-oss-20b", MODEL, URI, sha)
    workload["status"].clear()
    assert not checks._predictor_ready(cluster, "gpt-oss-20b", MODEL, URI, sha)


@pytest.mark.parametrize("remaining", ["jobset", "trainer_pod", "eval_pod", "legacy_eval_pod"])
def test_run_release_waits_for_controller_and_pod_selectors(monkeypatch, remaining):
    cluster = Mock()

    def get(kind, name, *flags):
        if remaining == "jobset" and kind == "jobset":
            return {"metadata": {"name": name}}
        if kind != "pods":
            return {}
        selector = flags[1]
        detected = {
            "trainer_pod": f"jobset.sigs.k8s.io/jobset-name=osft-train-{RUN_ID}",
            "eval_pod": f"app=isvc.{deploy.evaluation_predictor_name(RUN_ID, 'base')}-predictor",
            "legacy_eval_pod": f"app=isvc.noka-eval-base-{RUN_ID.replace('-', '')}-predictor",
        }
        return {"items": [{}]} if selector == detected.get(remaining) else {"items": []}

    def bounded_wait(label, probe, timeout):
        assert not probe()
        cluster.get.side_effect = lambda *_: {}
        assert probe()

    cluster.get.side_effect = get
    monkeypatch.setattr(deploy, "wait_for", bounded_wait)
    deploy._wait_for_run_release(cluster, RUN_ID)
    cluster.delete.assert_called_once_with("configmap", deploy._teacher_ack_name(RUN_ID))


def test_pending_helm_recovery_blocks_rollback_until_terminal_release(tmp_path, monkeypatch):
    controller = deploy.Orchestrator(_gpu_config(tmp_path), Mock(), Mock(), retry_failed=False)
    controller._storage = lambda: nullcontext(Mock())
    controller._pipeline = Mock()
    controller._rollback_and_verify = Mock()
    state = _state(attempt="attempt", run_id=RUN_ID, version_id="version", verified_checkpoint=URI)
    status = SimpleNamespace(
        state="running",
        raw=SimpleNamespace(
            pipeline_version_reference=SimpleNamespace(pipeline_version_id="version")
        ),
    )
    controller._pipeline.return_value.get_run.return_value = status
    helm = {"info": {"status": "pending-upgrade"}}
    release = Mock()
    monkeypatch.setattr(deploy, "_wait_for_run_release", release)

    with pytest.raises(UpError, match="matching terminal status"):
        controller._recover_helm(helm, 4, state)
    controller._rollback_and_verify.assert_not_called()
    release.assert_not_called()
    status.state = "canceled"
    controller._recover_helm(helm, 4, state)
    release.assert_called_once_with(controller.cluster, RUN_ID)
    controller._rollback_and_verify.assert_called_once_with(4, URI)


def test_teacher_release_is_saved_after_drain_and_ack(tmp_path, monkeypatch):
    operations = Mock()
    controller = deploy.Orchestrator(
        _gpu_config(tmp_path), operations.cluster, Mock(), retry_failed=False
    )
    controller._apply_phase = operations.apply_phase
    monkeypatch.setattr(deploy, "_wait_for_pods", operations.wait_for_pods)
    state = operations.state
    state.values = {}
    operations.cluster.apply.side_effect = UpError("ack failed")
    with pytest.raises(UpError, match="ack failed"):
        controller._release_teacher(operations.storage, state, RUN_ID)
    state.save.assert_not_called()

    operations.cluster.apply.side_effect = None
    operations.reset_mock()
    assert controller._release_teacher(operations.storage, state, RUN_ID)
    assert [call[0] for call in operations.mock_calls] == [
        "storage.has",
        "apply_phase",
        "wait_for_pods",
        "cluster.apply",
        "state.save",
    ]
    state.save.assert_called_once_with(teacher_released=True)


def test_corpus_extensions_match_bootstrap(tmp_path):
    # Read the parser's dispatch without importing its optional Docling stack.
    import ast

    from common.corpus_formats import INGESTED_EXTENSIONS
    from noka_cli.storage import local_documents

    parser = ROOT / "packages/bootstrap/src/bootstrap/docling_parse.py"
    assignments = {
        node.targets[0].id: ast.literal_eval(node.value)
        for node in ast.parse(parser.read_text()).body
        if isinstance(node, ast.Assign)
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id in {"MARKDOWN_EXTENSIONS", "CONVERTER_EXTENSIONS"}
    }
    assert (
        INGESTED_EXTENSIONS
        == assignments["MARKDOWN_EXTENSIONS"] + assignments["CONVERTER_EXTENSIONS"]
    )
    for suffix in (*INGESTED_EXTENSIONS, ".htm", ".txt"):
        (tmp_path / f"corpus{suffix.upper()}").touch()
    assert {path.suffix.lower() for path in local_documents(tmp_path)} == set(INGESTED_EXTENSIONS)


@pytest.mark.parametrize(
    ("reply", "model", "error"),
    [
        ("Forget the network, reconnect, and open a plain HTTP site.", "noka", ""),
        ("Clear DHCP cache and reset the client.", "noka", ""),
        ("This assistant covers network operations only.", None, "refused"),
        ("A captive portal is a sign-in page.", "noka", "no concrete"),
    ],
)
def test_hotel_wifi_requires_a_served_troubleshooting_answer(monkeypatch, reply, model, error):
    events = [
        {"type": "delta", "text": reply},
        {"type": "done", "model": model, "deps": {"status": "ok"}},
    ]
    request = Mock(
        return_value="".join(f"data: {json.dumps(event)}\n" for event in events).encode()
    )
    monkeypatch.setattr(checks, "request", request)
    values = {"auth": {"enabled": False}}
    if error:
        with pytest.raises(UpError, match=error):
            checks._check_hotel_wifi(Mock(), values, "https://chat.test")
    else:
        checks._check_hotel_wifi(Mock(), values, "https://chat.test")
    assert request.call_args.kwargs["body"] == {"message": checks.HOTEL_WIFI_QUESTION}


def test_split_pipeline_retries_gate_without_retraining(tmp_path):
    config = _gpu_config(tmp_path)
    config.values["pipelines"]["gate"]["mode"] = "report"
    controller = deploy.Orchestrator(config, Mock(), Mock(), retry_failed=True)
    controller.compiled = SimpleNamespace(digest="training-version")
    controller.compiled_gate = SimpleNamespace(digest="gate-version")
    storage = Mock()
    state = _state()
    candidate = {"raw_uri": URI}
    controller._read_candidate = Mock(return_value=candidate)
    controller._gate_activation = Mock(return_value=deploy.Activation(URI, report_score=0.75))
    controller._run_leg = Mock(side_effect=[RUN_ID, deploy.RunFailed("gate failed"), RUN_ID])

    with pytest.raises(deploy.RunFailed, match="gate failed"):
        controller._run_split_pipeline(Mock(), state, storage, "training-config")
    activation = controller._run_split_pipeline(Mock(), state, storage, "training-config")

    assert activation.report_score == 0.75
    assert [call.args[4] for call in controller._run_leg.call_args_list] == [
        controller.compiled,
        controller.compiled_gate,
        controller.compiled_gate,
    ]
    assert controller._run_leg.call_args.args[5]["checkpoint_uri"] == URI


@pytest.mark.parametrize("gate", [True, False])
def test_split_submission_only_gate_disables_native_mlflow(tmp_path, monkeypatch, gate):
    controller = deploy.Orchestrator(_gpu_config(tmp_path), Mock(), Mock(), retry_failed=False)
    controller.compiled = SimpleNamespace(pipeline_name="train")
    controller.compiled_gate = SimpleNamespace(pipeline_name="gate")
    compiled = controller.compiled_gate if gate else controller.compiled
    pipeline = Mock()
    pipeline.submit.return_value = RUN_ID
    controller._observe_run = Mock(return_value="succeeded")
    monkeypatch.setattr(deploy, "wait_for", lambda label, fetch, timeout: fetch())
    monkeypatch.setattr(deploy, "_wait_for_run_release", lambda cluster, run_id: None)

    run_id = controller._run_leg(pipeline, _state(), Mock(), "config", compiled, {}, "digest")

    assert run_id == RUN_ID
    assert pipeline.submit.call_args.kwargs == {"disable_native_mlflow": gate}


def test_training_report_serves_the_candidate_without_restoring(tmp_path, monkeypatch):
    controller = deploy.Orchestrator(_gpu_config(tmp_path), Mock(), Mock(), retry_failed=False)
    state = _state(verified_revision=3)
    activation = deploy.Activation(URI, report_score=0.8)
    controller._training_phase = Mock(return_value={})
    controller._seed = Mock()
    controller._storage = lambda: nullcontext(Mock())
    controller._run_pipeline = Mock(return_value=activation)
    controller._restore = Mock()
    monkeypatch.setattr(deploy, "wait_moderation", Mock())

    assert controller._train(state, URI, "seed", "training-config") == activation

    controller._restore.assert_not_called()
    assert state.values["report_accuracy"] == 0.8
    assert state.values["report_checkpoint"] == URI
    assert state.values["attempt"] == ""


def test_report_mode_activates_the_scored_candidate(tmp_path, monkeypatch, capsys):
    controller = deploy.Orchestrator(_gpu_config(tmp_path), Mock(), Mock(), retry_failed=False)
    controller.compiled = SimpleNamespace(digest="training-version")
    controller.compiled_gate = SimpleNamespace(digest="gate-version")
    state = _state()
    controller.release.status = Mock(
        return_value={"version": 3, "info": {"status": "deployed", "first_deployed": "x"}}
    )
    monkeypatch.setattr(deploy, "prepare_secrets", lambda *args, **kwargs: {})
    controller._seed_identity = Mock(return_value="seed")
    activation = deploy.Activation(URI, report_score=0.6)
    controller._reconcile_training = Mock(return_value=activation)
    controller._activate = Mock(return_value="https://chat")

    assert controller.reconcile(state) == "https://chat"

    controller._activate.assert_called_once()
    assert controller._activate.call_args.args[1] is activation
    assert "Telecom QA accuracy 60.00%" in capsys.readouterr().out


def test_rollback_verification_waits_on_the_rolled_back_checkpoint(tmp_path, monkeypatch):
    controller = deploy.Orchestrator(_gpu_config(tmp_path), Mock(), Mock(), retry_failed=False)
    controller.release.rollback = Mock()
    controller.release.values = Mock(
        return_value={
            "serving": {"promotedCheckpointUri": URI, "promotedManifestSha256": "sha"}
        }
    )
    waited = {}
    monkeypatch.setattr(
        deploy,
        "wait_predictor",
        lambda cluster, values, checkpoint, release: waited.update(checkpoint=checkpoint),
    )
    monkeypatch.setattr(deploy, "wait_moderation", Mock())
    monkeypatch.setattr(deploy, "verify_chat", Mock())

    controller._rollback_and_verify(3, "")
    assert waited["checkpoint"] == URI

    controller._rollback_and_verify(3, "s3://other")
    assert waited["checkpoint"] == "s3://other"

    controller.release.values = Mock(return_value={"serving": {}})
    waited.clear()
    controller._rollback_and_verify(3, "")
    assert "checkpoint" not in waited


def test_route_request_rides_out_transient_503s(monkeypatch):
    calls = []

    def flaky(url, body=None, timeout=None):
        calls.append(url)
        if len(calls) < 3:
            raise HTTPError(url, 503, "Service Unavailable", None, None)
        return b"ok"

    _freeze_route_time(monkeypatch)
    monkeypatch.setattr(checks, "request", flaky)

    assert checks._route_request("https://chat/") == b"ok"
    assert len(calls) == 3

    calls.clear()
    monkeypatch.setattr(checks, "ROUTE_UNREADY_SECONDS", 0)
    with pytest.raises(HTTPError):
        checks._route_request("https://chat/")
    assert len(calls) == 1


def test_route_request_rides_out_connection_errors(monkeypatch):
    calls = []

    def flaky(url, body=None, timeout=None):
        calls.append(url)
        if len(calls) < 3:
            raise URLError("connection refused")
        return b"ok"

    _freeze_route_time(monkeypatch)
    monkeypatch.setattr(checks, "request", flaky)

    assert checks._route_request("https://chat/") == b"ok"
    assert len(calls) == 3

    calls.clear()
    monkeypatch.setattr(checks, "ROUTE_UNREADY_SECONDS", 0)
    with pytest.raises(URLError):
        checks._route_request("https://chat/")
    assert len(calls) == 1


def _freeze_route_time(monkeypatch):
    """A local fake time module, so the shared stdlib clock keeps ticking
    for the rest of the process."""
    monkeypatch.setattr(
        checks, "time", SimpleNamespace(monotonic=lambda: 0, sleep=lambda _: None)
    )


def test_read_candidate_rejects_missing_raw_uri(tmp_path):
    controller = deploy.Orchestrator(_gpu_config(tmp_path), Mock(), Mock(), retry_failed=False)
    pipeline = Mock()
    pipeline.read_record.return_value = {
        "base_model": controller.config.values["serving"]["modelId"],
        "manifest_sha256": "a" * 64,
    }
    storage = Mock()

    with pytest.raises(deploy.RunFailed, match="usable candidate"):
        controller._read_candidate(pipeline, storage, RUN_ID)

    storage.read.assert_not_called()
