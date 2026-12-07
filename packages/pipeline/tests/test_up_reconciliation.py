"""Regression checks for promotion, first activation, and recovery."""

import hashlib
import json
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from noka_cli import deploy
from noka_cli.checks import _predictor_pod_matches
from noka_cli.cluster import UpError
from noka_cli.config import resolve

ROOT = Path(__file__).resolve().parents[3]
RUN_ID = "3487f781-174f-4553-a7b5-33b7df2e3c3b"
MODEL = "openai/gpt-oss-20b"
URI = f"s3://noka-artifacts/models/{MODEL}/osft/pipeline-{RUN_ID}"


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
    assert cluster.apply.call_args.args[0]["metadata"]["name"] == "s4-credentials"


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
