"""Regression checks for promotion, first activation, and recovery."""

import hashlib
import json
from contextlib import nullcontext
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
    controller._storage = lambda: nullcontext(Mock())
    controller._apply_phase = lambda values: events.append(values["serving"]["holdChatbot"]) or 3
    monkeypatch.setattr(deploy, "wait_predictor", lambda *_: events.append("predictor"))
    monkeypatch.setattr(deploy, "wait_moderation", lambda *_: events.append("moderation"))
    monkeypatch.setattr(deploy, "verify_chat", lambda *_: events.append("chat") or "https://chat")

    assert controller._activate(state, deploy.Activation(URI), 0) == "https://chat"
    assert events == [True, "predictor", "moderation", False, "chat"]
    assert state.values["verified_checkpoint"] == URI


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
