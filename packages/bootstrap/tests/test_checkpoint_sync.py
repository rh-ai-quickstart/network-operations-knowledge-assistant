"""Checkpoint promotion tests (FakeS3Client + fake registry, no network)."""

from pathlib import Path

import pytest
from bootstrap import checkpoint_sync
from bootstrap.checkpoint_sync import (
    CheckpointGateError,
    CheckpointLineage,
    parse_gate_report,
    sync_checkpoint,
)
from bootstrap.model_sync import ModelSyncError
from bootstrap.s4 import S4Settings

from tests.fake_s3 import FakeS3Client

BUCKET = "test-bucket"
BASE_MODEL = "openai/gpt-oss-20b"
CHECKPOINT_NAME = "osft-run-1"
PREFIX = "models/openai/gpt-oss-20b/osft/osft-run-1"


def make_settings() -> S4Settings:
    return S4Settings(
        endpoint="http://s4-test",
        access_key="key",
        secret_key="secret",
        bucket=BUCKET,
        secure=False,
    )


def make_checkpoint(tmp_path: Path) -> Path:
    checkpoint = tmp_path / CHECKPOINT_NAME
    checkpoint.mkdir()
    (checkpoint / "model.safetensors").write_bytes(b"tuned-weights")
    (checkpoint / "config.json").write_text('{"model_type": "gpt_oss"}')
    return checkpoint


def make_lineage() -> CheckpointLineage:
    return CheckpointLineage(
        base_model=BASE_MODEL,
        training_data="s3://noka-artifacts/data/sdg_output.jsonl",
        training_samples=1250,
    )


def make_report(passed: bool = True, composite: float = 0.82) -> dict:
    """Gate report in the shape ``evals-gate --output`` writes."""
    return {
        "metrics": {"mcq_accuracy": 0.8},
        "composite": composite,
        "threshold": 0.7,
        "passed": passed,
    }


def fake_registry(registrations: list, monkeypatch) -> None:
    monkeypatch.setattr(
        checkpoint_sync,
        "_register_mlflow",
        lambda lineage, source, score: registrations.append((lineage, source, score)),
    )


def test_sync_uploads_and_registers_with_lineage(tmp_path, monkeypatch):
    client = FakeS3Client()
    client.buckets.add(BUCKET)
    registrations: list = []
    fake_registry(registrations, monkeypatch)
    checkpoint = make_checkpoint(tmp_path)

    results = sync_checkpoint(
        checkpoint_dir=checkpoint,
        lineage=make_lineage(),
        gate_report=make_report(),
        settings=make_settings(),
        client=client,
    )

    s3_url = f"s3://{BUCKET}/{PREFIX}"
    assert results == {s3_url: str(checkpoint)}
    uploaded_keys = {key for _bucket, key in client.upload_calls}
    assert uploaded_keys == {
        f"{PREFIX}/model.safetensors",
        f"{PREFIX}/config.json",
    }
    assert client.objects[(BUCKET, f"{PREFIX}/_complete")] == b""
    assert registrations == [(make_lineage(), s3_url, 0.82)]


def test_sync_refuses_failed_gate(tmp_path, monkeypatch):
    client = FakeS3Client()
    client.buckets.add(BUCKET)
    registrations: list = []
    fake_registry(registrations, monkeypatch)

    with pytest.raises(CheckpointGateError, match="gate not passed"):
        sync_checkpoint(
            checkpoint_dir=make_checkpoint(tmp_path),
            lineage=make_lineage(),
            gate_report=make_report(passed=False, composite=0.61),
            settings=make_settings(),
            client=client,
        )

    assert client.upload_calls == []
    assert registrations == []


def test_sync_refuses_malformed_report(tmp_path):
    client = FakeS3Client()
    client.buckets.add(BUCKET)

    with pytest.raises(CheckpointGateError, match="no composite score"):
        sync_checkpoint(
            checkpoint_dir=make_checkpoint(tmp_path),
            lineage=make_lineage(),
            gate_report={"passed": True},
            settings=make_settings(),
            client=client,
        )

    with pytest.raises(CheckpointGateError, match="must be a dict"):
        parse_gate_report("passed")


def test_sync_skips_when_already_staged(tmp_path, monkeypatch):
    client = FakeS3Client()
    client.buckets.add(BUCKET)
    client._put(BUCKET, f"{PREFIX}/config.json", b"stale copy")
    client._put(BUCKET, f"{PREFIX}/_complete", b"")
    registrations: list = []
    fake_registry(registrations, monkeypatch)

    results = sync_checkpoint(
        checkpoint_dir=make_checkpoint(tmp_path),
        lineage=make_lineage(),
        gate_report=make_report(),
        settings=make_settings(),
        client=client,
    )

    assert client.upload_calls == []
    assert client.objects[(BUCKET, f"{PREFIX}/config.json")] == b"stale copy"
    assert registrations == []
    assert results == {f"s3://{BUCKET}/{PREFIX}": "(already staged)"}


def test_sync_refuses_missing_or_empty_checkpoint_dir(tmp_path):
    client = FakeS3Client()
    client.buckets.add(BUCKET)

    with pytest.raises(ModelSyncError, match="missing or empty"):
        sync_checkpoint(
            checkpoint_dir=tmp_path / "missing",
            lineage=make_lineage(),
            gate_report=make_report(),
            settings=make_settings(),
            client=client,
        )

    empty = tmp_path / "empty-checkpoint"
    empty.mkdir()
    with pytest.raises(ModelSyncError, match="missing or empty"):
        sync_checkpoint(
            checkpoint_dir=empty,
            lineage=make_lineage(),
            gate_report=make_report(),
            settings=make_settings(),
            client=client,
        )


def test_sync_checks_gate_before_staging(tmp_path):
    """A failed gate leaves S4 untouched even before dir validation order."""
    client = FakeS3Client()
    client.buckets.add(BUCKET)

    with pytest.raises(CheckpointGateError):
        sync_checkpoint(
            checkpoint_dir=make_checkpoint(tmp_path),
            lineage=make_lineage(),
            gate_report=make_report(passed=False),
            settings=make_settings(),
            client=client,
        )

    assert client.objects == {}


def test_lineage_tags_carry_the_poc_step5_metadata():
    tags = CheckpointLineage(
        base_model=BASE_MODEL,
        training_data="s3://noka-artifacts/data/sdg_output.jsonl",
        training_samples=1250,
    ).to_tags(0.8234)

    assert tags == {
        "base_model": "openai/gpt-oss-20b",
        "training_algorithm": "osft",
        "training_data": "s3://noka-artifacts/data/sdg_output.jsonl",
        "training_samples": "1250",
        "evaluation_score": "0.8234",
    }


def test_parse_gate_report_returns_composite():
    assert parse_gate_report(make_report(composite=0.91)) == 0.91


def test_parse_gate_report_rejects_bool_composite():
    # bool is an int subclass, but a bare true is not a composite score.
    with pytest.raises(CheckpointGateError, match="no composite score"):
        parse_gate_report({"composite": True, "passed": True, "threshold": 0.8})
