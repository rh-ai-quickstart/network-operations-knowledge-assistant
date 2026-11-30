"""Promotion CLI tests: gate-report consumption, refusal semantics (no network)."""

import json
from pathlib import Path

from bootstrap import checkpoint_sync
from bootstrap.checkpoint_sync import CheckpointLineage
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
