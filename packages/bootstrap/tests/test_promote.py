"""Promotion CLI tests: gate-report consumption, refusal semantics (no network)."""

import json
from pathlib import Path

import pytest
from bootstrap import checkpoint_sync
from bootstrap.checkpoint_sync import CheckpointLineage
from bootstrap.mlflow_registry import MlflowRegistryError
from bootstrap.promote import main as promote_main

from tests.fake_s3 import FakeS3Client

BUCKET = "test-bucket"
BASE_MODEL = "openai/gpt-oss-20b"
CHECKPOINT_NAME = "osft-run-1"
PREFIX = f"models/{BASE_MODEL}/osft/{CHECKPOINT_NAME}"


def make_checkpoint(tmp_path: Path) -> Path:
    checkpoint = tmp_path / CHECKPOINT_NAME
    checkpoint.mkdir()
    (checkpoint / "model.safetensors").write_bytes(b"tuned-weights")
    return checkpoint


def write_gate_report(tmp_path: Path, passed: bool = True, composite: float = 0.82) -> Path:
    """Gate report in the shape ``evals-gate --output`` writes."""
    report = {"composite": composite, "threshold": 0.7, "passed": passed}
    path = tmp_path / "gate.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    return path


def fake_s3(monkeypatch, registrations: list) -> FakeS3Client:
    client = FakeS3Client()
    client.buckets.add(BUCKET)
    # The CLI builds its S4Settings from env; point it at the test bucket.
    monkeypatch.setenv("S4_BUCKET", BUCKET)
    monkeypatch.setattr(checkpoint_sync, "s4_client", lambda settings: client)
    monkeypatch.setattr(
        checkpoint_sync,
        "_register_mlflow",
        lambda lineage, source, score: registrations.append((lineage, source, score)),
    )
    return client


def promote_args(tmp_path: Path, gate_report: Path) -> list[str]:
    return [
        str(make_checkpoint(tmp_path)),
        "--gate-report",
        str(gate_report),
        "--base-model",
        BASE_MODEL,
        "--training-data",
        "s3://noka-artifacts/data/sdg_output.jsonl",
        "--training-samples",
        "1250",
    ]


def test_promote_stages_and_registers_on_passed_gate(tmp_path, monkeypatch, capsys):
    client = fake_s3(monkeypatch, registrations := [])
    gate_report = write_gate_report(tmp_path)

    exit_code = promote_main(promote_args(tmp_path, gate_report))

    assert exit_code == 0
    uploaded_keys = {key for _bucket, key in client.upload_calls}
    assert uploaded_keys == {f"{PREFIX}/model.safetensors"}
    assert client.objects[(BUCKET, f"{PREFIX}/_complete")] == b""
    lineage, source, score = registrations[0]
    assert lineage == CheckpointLineage(
        base_model=BASE_MODEL,
        training_data="s3://noka-artifacts/data/sdg_output.jsonl",
        training_samples=1250,
    )
    assert source == f"s3://{BUCKET}/{PREFIX}"
    assert score == 0.82
    assert f"s3://{BUCKET}/{PREFIX}" in capsys.readouterr().out


def test_promote_forwards_checkpoint_name_and_parent_checkpoint(tmp_path, monkeypatch, capsys):
    """The CLI gives the caller a way to keep the incremental chain moving.

    Without ``--checkpoint-name`` every promotion of the TrainJob's fixed
    ``/output/model`` directory would land under the same S4 prefix and be
    silently skipped as an already-promoted re-staging; without
    ``--parent-checkpoint`` the registry never records which checkpoint a
    run continued from.
    """
    client = fake_s3(monkeypatch, registrations := [])
    gate_report = write_gate_report(tmp_path)
    parent = f"s3://{BUCKET}/models/{BASE_MODEL}/osft/osft-20261130-1200"
    args = [
        str(make_checkpoint(tmp_path)),
        "--gate-report",
        str(gate_report),
        "--base-model",
        BASE_MODEL,
        "--checkpoint-name",
        "osft-20261201-0900",
        "--parent-checkpoint",
        parent,
    ]

    exit_code = promote_main(args)

    assert exit_code == 0
    prefix = f"models/{BASE_MODEL}/osft/osft-20261201-0900"
    assert client.objects[(BUCKET, f"{prefix}/_complete")] == b""
    lineage, source, _score = registrations[0]
    assert lineage.parent_checkpoint == parent
    assert source == f"s3://{BUCKET}/{prefix}"


def test_promote_refuses_failed_gate(tmp_path, monkeypatch, capsys):
    """A failed gate blocks the promotion: nothing staged, exit 1."""
    client = fake_s3(monkeypatch, registrations := [])
    gate_report = write_gate_report(tmp_path, passed=False, composite=0.61)

    exit_code = promote_main(promote_args(tmp_path, gate_report))

    assert exit_code == 1
    assert client.upload_calls == []
    assert registrations == []
    assert "promotion refused: gate not passed" in capsys.readouterr().err


def test_promote_fails_closed_on_missing_gate_report(tmp_path, monkeypatch, capsys):
    """A vanished gate report is a refusal, never an ungated promotion."""
    client = fake_s3(monkeypatch, registrations := [])

    exit_code = promote_main(promote_args(tmp_path, tmp_path / "no-gate.json"))

    assert exit_code == 1
    assert client.upload_calls == []
    assert registrations == []
    assert "promotion refused: cannot read gate report" in capsys.readouterr().err


def test_promote_fails_closed_on_malformed_gate_report(tmp_path, monkeypatch, capsys):
    client = fake_s3(monkeypatch, registrations := [])
    gate_report = tmp_path / "gate.json"
    gate_report.write_text("not json", encoding="utf-8")

    exit_code = promote_main(promote_args(tmp_path, gate_report))

    assert exit_code == 1
    assert client.upload_calls == []
    assert registrations == []
    stderr = capsys.readouterr().err
    assert "promotion refused: gate report" in stderr
    assert "not valid JSON" in stderr


def test_cli_dispatches_promote_checkpoint(tmp_path, monkeypatch):
    """``python -m bootstrap promote-checkpoint ...`` wiring."""
    from bootstrap.__main__ import main as cli_main

    client = fake_s3(monkeypatch, registrations := [])
    gate_report = write_gate_report(tmp_path)

    exit_code = cli_main(["promote-checkpoint", *promote_args(tmp_path, gate_report)])

    assert exit_code == 0
    assert client.objects[(BUCKET, f"{PREFIX}/_complete")] == b""
    assert len(registrations) == 1


def test_promote_retry_after_registration_failure(tmp_path, monkeypatch, capsys):
    """A failed registration exits 1; the retry registers (already staged)."""
    client = fake_s3(monkeypatch, [])
    gate_report = write_gate_report(tmp_path)
    calls: list = []

    def flaky_registry(lineage, source, score):
        calls.append((lineage, source, score))
        if len(calls) == 1:
            raise MlflowRegistryError("MLflow model-versions/create failed: HTTP 503")

    monkeypatch.setattr(checkpoint_sync, "_register_mlflow", flaky_registry)
    args = promote_args(tmp_path, gate_report)

    exit_code = promote_main(args)

    assert exit_code == 1
    assert "promotion failed: MLflow" in capsys.readouterr().err
    # Staging completed (marker written) before registration raised.
    assert client.objects[(BUCKET, f"{PREFIX}/_complete")] == b""

    exit_code = promote_main(args)

    assert exit_code == 0
    assert len(calls) == 2
    # The retry took the already-staged path: no re-upload, one registration.
    assert len(client.upload_calls) == 1


def test_promote_fails_clean_on_missing_checkpoint_dir(tmp_path, monkeypatch, capsys):
    """Non-gate failures get the clean stderr + exit-1 shape, not a traceback."""
    client = fake_s3(monkeypatch, registrations := [])
    gate_report = write_gate_report(tmp_path)
    args = promote_args(tmp_path, gate_report)
    args[0] = str(tmp_path / "no-such-checkpoint")

    exit_code = promote_main(args)

    assert exit_code == 1
    stderr = capsys.readouterr().err
    assert "promotion failed: checkpoint directory is missing or empty" in stderr
    assert "Traceback" not in stderr
    assert client.upload_calls == []
    assert registrations == []


def test_promote_requires_exactly_one_checkpoint_source(tmp_path, monkeypatch):
    """The local directory and the raw S4 prefix are mutually exclusive."""
    gate_report = write_gate_report(tmp_path)
    base_args = ["--gate-report", str(gate_report), "--base-model", BASE_MODEL]

    with pytest.raises(SystemExit) as both:
        promote_main(
            [
                str(make_checkpoint(tmp_path)),
                "--checkpoint-s3-uri",
                f"s3://{BUCKET}/checkpoints/x/y",
                *base_args,
            ]
        )
    with pytest.raises(SystemExit) as neither:
        promote_main(base_args)

    assert both.value.code == 2
    assert neither.value.code == 2


def test_promote_dispatches_s3_uri_to_prefix_seam(tmp_path, monkeypatch, capsys):
    """``--checkpoint-s3-uri`` routes to the pipeline's S4 server-side copy."""
    gate_report = write_gate_report(tmp_path)
    calls: list = []
    monkeypatch.setattr(
        checkpoint_sync,
        "sync_checkpoint_from_prefix",
        lambda **kwargs: calls.append(kwargs) or {f"s3://{BUCKET}/{PREFIX}": "src"},
    )
    raw_uri = f"s3://{BUCKET}/checkpoints/openai_gpt-oss-20b/pipeline-r1"

    exit_code = promote_main(
        [
            "--checkpoint-s3-uri",
            raw_uri,
            "--gate-report",
            str(gate_report),
            "--base-model",
            BASE_MODEL,
            "--checkpoint-name",
            CHECKPOINT_NAME,
        ]
    )

    assert exit_code == 0
    assert len(calls) == 1
    assert calls[0]["checkpoint_uri"] == raw_uri
    assert calls[0]["checkpoint_name"] == CHECKPOINT_NAME
    assert calls[0]["lineage"].base_model == BASE_MODEL
    assert calls[0]["gate_report"]["passed"] is True
    assert f"s3://{BUCKET}/{PREFIX}" in capsys.readouterr().out
