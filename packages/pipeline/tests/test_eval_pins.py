import json
from pathlib import Path
from unittest.mock import Mock

import pytest
from noka_cli import eval_pins
from noka_cli.cluster import UpError
from noka_cli.config import EVAL_IMAGES, resolve, validate_comparison_profile
from noka_cli.deploy import Orchestrator
from noka_cli.release import Release

ROOT = Path(__file__).resolve().parents[3]
IMAGE_DIGEST = "sha256:" + "a" * 64
REVISION = "b" * 40
EXPLICIT_IMAGE = "registry.example/prebuilt-bootstrap@" + IMAGE_DIGEST
EXPLICIT_REVISION = "c" * 40


def _training_config(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text(
        f"""\
SERVING_DEVICE=gpu
RUN_FINETUNE_PIPELINE=true
DATASET_S3_KEY=sdg/ft_dataset.jsonl
EVAL_JUDGE_URL=https://judge.example/v1
EVAL_JUDGE_MODEL=independent-judge
EVAL_JUDGE_REVISION=judge-v1
EVAL_BOOTSTRAP_IMAGE={EXPLICIT_IMAGE}
EVAL_MCQ_REVISION={EXPLICIT_REVISION}
""",
        encoding="utf-8",
    )
    return resolve(ROOT, env_file)


def test_pins_compile_into_rendered_pipeline(tmp_path, monkeypatch, capsys):
    config = _training_config(tmp_path)
    registry = Mock(return_value=IMAGE_DIGEST)
    hf = Mock(return_value=json.dumps({"sha": REVISION}).encode())
    monkeypatch.setattr(eval_pins, "command", registry)
    monkeypatch.setattr(eval_pins, "request", hf)

    eval_pins.resolve_comparison_pins(config.values)
    validate_comparison_profile(config.values)
    pipeline = config.values["pipelines"]
    assert pipeline["evalImages"]["bootstrap"] == EXPLICIT_IMAGE
    assert pipeline["evalMcqRevision"] == EXPLICIT_REVISION
    assert config.values["osft"]["baseRevision"] == REVISION
    assert pipeline["evalEmbedding"]["revision"] == REVISION
    assert {call.args[0] for call in hf.call_args_list} == {
        "https://huggingface.co/api/models/openai/gpt-oss-20b/revision/main",
        "https://huggingface.co/api/models/farbodtavakkoli/OTel-Embedding-109M/revision/main",
    }
    log = capsys.readouterr().out
    for key, option in EVAL_IMAGES.items():
        if key != "bootstrap":
            assert f"Resolved {option}={pipeline['evalImages'][key]}" in log
    assert f"Resolved OSFT_BASE_REVISION={REVISION}" in log
    assert "Resolved EVAL_BOOTSTRAP_IMAGE" not in log

    cluster = Mock(namespace=config.namespace)
    release = Release(cluster, config.release, ROOT, tmp_path)
    controller = Orchestrator(config, cluster, release, retry_failed=False)
    monkeypatch.setattr("noka_cli.deploy.preflight", Mock())
    # preflight normally resolves this (checks.configure_auth); the stub above
    # bypasses it, so the host the render derives the redirect URL from is set here.
    config.values["ui"]["route"]["host"] = "chat.apps.test"
    controller.prepare()
    manifests = release.render(config.values)
    version = next(manifest for manifest in manifests if manifest["kind"] == "PipelineVersion")
    rendered = json.dumps(version)
    assert EXPLICIT_IMAGE in rendered
    assert pipeline["evalImages"]["trainer"] in rendered
    assert REVISION in rendered
    assert EXPLICIT_REVISION in rendered
    assert "run-local" in rendered
    assert "40Gi" in rendered
    runtime = next(manifest for manifest in manifests if manifest["kind"] == "TrainingRuntime")
    assert runtime["spec"]["mlPolicy"]["numNodes"] == 8


def test_registry_failure_identifies_the_option(tmp_path, monkeypatch):
    monkeypatch.setattr(eval_pins, "command", Mock(side_effect=UpError("registry unavailable")))
    with pytest.raises(UpError, match=r"Cannot resolve EVAL_TRAINER_IMAGE .*registry unavailable"):
        eval_pins.resolve_comparison_pins(_training_config(tmp_path).values)
