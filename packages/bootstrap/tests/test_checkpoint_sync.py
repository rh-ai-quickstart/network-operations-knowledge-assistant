"""Checkpoint promotion tests (FakeS3Client + fake registry, no network)."""

import re
from datetime import datetime
from pathlib import Path

import pytest
from bootstrap import checkpoint_sync
from bootstrap.checkpoint_sync import (
    CheckpointGateError,
    CheckpointLineage,
    parse_gate_report,
    promoted_checkpoints,
    resolve_training_base,
    sync_checkpoint,
)
from bootstrap.mlflow_registry import MlflowRegistryError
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


def make_checkpoint(tmp_path: Path, name: str = CHECKPOINT_NAME) -> Path:
    checkpoint = tmp_path / name
    checkpoint.mkdir()
    (checkpoint / "model.safetensors").write_bytes(b"tuned-weights")
    (checkpoint / "config.json").write_text('{"model_type": "gpt_oss"}')
    return checkpoint


def make_lineage() -> CheckpointLineage:
    return CheckpointLineage(
        base_model=BASE_MODEL,
        training_data="s3://noka-artifacts/sdg/sdg_output.jsonl",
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
        checkpoint_name=CHECKPOINT_NAME,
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
            checkpoint_name=CHECKPOINT_NAME,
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
            checkpoint_name=CHECKPOINT_NAME,
        )

    with pytest.raises(CheckpointGateError, match="must be a dict"):
        parse_gate_report("passed")


def test_sync_skips_upload_but_ensures_registration_when_already_staged(tmp_path, monkeypatch):
    """Already-staged skips the upload only — registration is still attempted.

    A first run with MLflow env unset (info-level skip), or one whose
    registration raised after the marker was written, must not leave the
    checkpoint permanently unregistered just because S4 is complete.
    """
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
        checkpoint_name=CHECKPOINT_NAME,
    )

    assert client.upload_calls == []
    assert client.objects[(BUCKET, f"{PREFIX}/config.json")] == b"stale copy"
    s3_url = f"s3://{BUCKET}/{PREFIX}"
    assert registrations == [(make_lineage(), s3_url, 0.82)]
    assert results == {s3_url: "(already staged)"}


def test_sync_retry_after_registration_failure_registers(tmp_path, monkeypatch):
    """Retry after a failed registration: staged, so re-attempt registration.

    The completion marker is written before registration runs, so a first
    promotion whose registration raised (MLflow down, bad token) leaves
    S4 complete; the retry must register instead of silently succeeding
    with nothing registered (exit 0, CI green, no checkpoint version).
    """
    client = FakeS3Client()
    client.buckets.add(BUCKET)
    checkpoint = make_checkpoint(tmp_path)
    calls: list = []

    def flaky_registry(lineage, source, score):
        calls.append((lineage, source, score))
        if len(calls) == 1:
            raise MlflowRegistryError("registry down")

    monkeypatch.setattr(checkpoint_sync, "_register_mlflow", flaky_registry)

    with pytest.raises(MlflowRegistryError, match="registry down"):
        sync_checkpoint(
            checkpoint_dir=checkpoint,
            lineage=make_lineage(),
            gate_report=make_report(),
            settings=make_settings(),
            client=client,
        )

    # Marker present -> the retry takes the already-staged path.
    results = sync_checkpoint(
        checkpoint_dir=checkpoint,
        lineage=make_lineage(),
        gate_report=make_report(),
        settings=make_settings(),
        client=client,
    )

    s3_url = f"s3://{BUCKET}/{PREFIX}"
    assert len(calls) == 2
    assert calls[1] == (make_lineage(), s3_url, 0.82)
    assert results == {s3_url: "(already staged)"}


def test_register_mlflow_skips_when_source_already_registered(monkeypatch):
    """Idempotent by source: an existing version at the S4 URL is not duplicated."""
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "https://mlflow.example.svc:8443")
    monkeypatch.setenv("MLFLOW_WORKSPACE", "noka")
    s3_url = f"s3://{BUCKET}/{PREFIX}"
    monkeypatch.setattr(
        checkpoint_sync,
        "find_model_version",
        lambda name, source: {"name": name, "source": source, "version": "3"},
    )
    registrations: list = []
    monkeypatch.setattr(
        checkpoint_sync,
        "register_model_version",
        lambda **kwargs: registrations.append(kwargs) or "4",
    )

    checkpoint_sync._register_mlflow(make_lineage(), s3_url, 0.82)

    assert registrations == []


def test_register_mlflow_creates_when_source_not_registered(monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "https://mlflow.example.svc:8443")
    monkeypatch.setenv("MLFLOW_WORKSPACE", "noka")
    s3_url = f"s3://{BUCKET}/{PREFIX}"
    monkeypatch.setattr(checkpoint_sync, "find_model_version", lambda name, source: None)
    registrations: list = []
    monkeypatch.setattr(
        checkpoint_sync,
        "register_model_version",
        lambda **kwargs: registrations.append(kwargs) or "1",
    )

    checkpoint_sync._register_mlflow(make_lineage(), s3_url, 0.82)

    assert registrations == [
        {
            "name": "gpt-oss-20b-osft",
            "source": s3_url,
            "tags": make_lineage().to_tags(0.82),
        }
    ]


def test_register_mlflow_skips_when_env_unset(monkeypatch):
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    monkeypatch.delenv("MLFLOW_WORKSPACE", raising=False)
    looked_up: list = []
    monkeypatch.setattr(
        checkpoint_sync, "find_model_version", lambda name, source: looked_up.append(name)
    )

    checkpoint_sync._register_mlflow(make_lineage(), f"s3://{BUCKET}/{PREFIX}", 0.82)

    assert looked_up == []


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
            checkpoint_name=CHECKPOINT_NAME,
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
            checkpoint_name=CHECKPOINT_NAME,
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
            checkpoint_name=CHECKPOINT_NAME,
        )

    assert client.objects == {}


DEFAULT_NAME_URL = re.compile(
    rf"^s3://{BUCKET}/models/{BASE_MODEL}/osft/osft-\d{{8}}-\d{{6}}-[0-9a-f]{{4}}$"
)

FROZEN_STAMP = "osft-20261201-093000"


class FrozenDatetime:
    """Stand-in for datetime that pins now() to one wall-clock second."""

    @staticmethod
    def now(tz):
        return datetime(2026, 12, 1, 9, 30, 0, tzinfo=tz)


def test_sync_default_checkpoint_name_is_timestamped_and_unique_per_run(tmp_path, monkeypatch):
    """Two runs never share a prefix: run two is not mistaken for a re-staging
    of run one and silently skipped (the chain would freeze at run one)."""
    client = FakeS3Client()
    client.buckets.add(BUCKET)
    registrations: list = []
    fake_registry(registrations, monkeypatch)

    first = sync_checkpoint(
        checkpoint_dir=make_checkpoint(tmp_path, "run-one"),
        lineage=make_lineage(),
        gate_report=make_report(),
        settings=make_settings(),
        client=client,
    )
    second = sync_checkpoint(
        checkpoint_dir=make_checkpoint(tmp_path, "run-two"),
        lineage=make_lineage(),
        gate_report=make_report(),
        settings=make_settings(),
        client=client,
    )

    assert set(first) != set(second)
    for s3_url in set(first) | set(second):
        assert DEFAULT_NAME_URL.match(s3_url), s3_url
    assert len(registrations) == 2
    # Both runs are promoted, oldest-first.
    names = promoted_checkpoints(BASE_MODEL, settings=make_settings(), client=client)
    assert len(names) == 2
    assert names == sorted(names)


def test_sync_default_name_survives_a_same_second_collision(tmp_path, monkeypatch):
    """Two promotions in the same wall-clock second must not share a prefix:
    the second draws a fresh random suffix and still stages and registers
    (sharing one would freeze the incremental chain at the first run —
    the second run's weights would never be uploaded). Deterministic: the
    clock and the suffix draws are pinned, and the first candidate is
    pre-staged so the retry loop is guaranteed to run."""
    monkeypatch.setattr(checkpoint_sync, "datetime", FrozenDatetime)
    suffixes = iter(["aa01", "aa02"])
    monkeypatch.setattr(checkpoint_sync, "_random_suffix", lambda: next(suffixes))
    client = FakeS3Client()
    client.buckets.add(BUCKET)
    # An earlier promotion already claimed the first candidate name.
    stage_checkpoint(client, f"{FROZEN_STAMP}-aa01")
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

    expected_url = f"s3://{BUCKET}/models/{BASE_MODEL}/osft/{FROZEN_STAMP}-aa02"
    assert results == {expected_url: str(checkpoint)}
    assert registrations[0][1] == expected_url
    assert f"models/{BASE_MODEL}/osft/{FROZEN_STAMP}-aa02/model.safetensors" in {
        key for _bucket, key in client.upload_calls
    }
    # The suffixed names still sort chronologically in the chain.
    assert promoted_checkpoints(BASE_MODEL, settings=make_settings(), client=client) == [
        f"{FROZEN_STAMP}-aa01",
        f"{FROZEN_STAMP}-aa02",
    ]


def test_promoted_checkpoints_follows_s3_pagination():
    """A listing truncated at 1000 keys must not silently drop checkpoints."""
    client = FakeS3Client(page_size=1)
    stage_checkpoint(client, "osft-20261130-1200")
    stage_checkpoint(client, "osft-20261201-0900")
    # A partial upload (job died mid-staging) must not be resumable from.
    stage_checkpoint(client, "osft-20261202-1500", complete=False)

    assert promoted_checkpoints(BASE_MODEL, settings=make_settings(), client=client) == [
        "osft-20261130-1200",
        "osft-20261201-0900",
    ]


def test_promoted_checkpoints_refuses_a_truncated_listing_without_a_token():
    """A truncated page with no continuation token is an error, never a
    partial listing that silently drops the newest checkpoints."""
    client = FakeS3Client(truncate_without_token=True)
    stage_checkpoint(client, "osft-20261130-1200")
    stage_checkpoint(client, "osft-20261201-0900")

    with pytest.raises(ModelSyncError, match="sent no continuation token"):
        promoted_checkpoints(BASE_MODEL, settings=make_settings(), client=client)


def test_sync_skip_check_sees_the_marker_across_pages(tmp_path, monkeypatch):
    """The already-staged short-circuit must survive a paginated listing."""
    client = FakeS3Client(page_size=1)
    client.buckets.add(BUCKET)
    client._put(BUCKET, f"{PREFIX}/model.safetensors", b"weights")
    client._put(BUCKET, f"{PREFIX}/_complete", b"")
    registrations: list = []
    fake_registry(registrations, monkeypatch)

    results = sync_checkpoint(
        checkpoint_dir=make_checkpoint(tmp_path),
        lineage=make_lineage(),
        gate_report=make_report(),
        settings=make_settings(),
        client=client,
        checkpoint_name=CHECKPOINT_NAME,
    )

    assert client.upload_calls == []
    assert registrations == []
    assert results == {f"s3://{BUCKET}/{PREFIX}": "(already staged)"}


def test_lineage_tags_carry_the_poc_step5_metadata():
    tags = CheckpointLineage(
        base_model=BASE_MODEL,
        training_data="s3://noka-artifacts/sdg/sdg_output.jsonl",
        training_samples=1250,
    ).to_tags(0.8234)

    assert tags == {
        "base_model": "openai/gpt-oss-20b",
        "training_algorithm": "osft",
        "training_data": "s3://noka-artifacts/sdg/sdg_output.jsonl",
        "training_samples": "1250",
        "parent_checkpoint": "",
        "evaluation_score": "0.8234",
    }


def test_lineage_tags_record_the_incremental_parent():
    tags = CheckpointLineage(
        base_model=BASE_MODEL,
        training_data="s3://noka-artifacts/data/sdg_output.jsonl",
        training_samples=300,
        parent_checkpoint=f"s3://{BUCKET}/{PREFIX}",
    ).to_tags(0.81)

    assert tags["parent_checkpoint"] == f"s3://{BUCKET}/{PREFIX}"


def stage_checkpoint(client: FakeS3Client, name: str, complete: bool = True) -> None:
    """Stage a promoted (or partial, when complete=False) checkpoint in S4."""
    prefix = f"models/{BASE_MODEL}/osft/{name}"
    client._put(BUCKET, f"{prefix}/model.safetensors", b"weights")
    if complete:
        client._put(BUCKET, f"{prefix}/_complete", b"")


def test_promoted_checkpoints_lists_only_complete_ones():
    client = FakeS3Client()
    stage_checkpoint(client, "osft-20261130-1200")
    stage_checkpoint(client, "osft-20261201-0900")
    # A partial upload (job died mid-staging) must not be resumable from.
    stage_checkpoint(client, "osft-20261202-1500", complete=False)

    assert promoted_checkpoints(BASE_MODEL, settings=make_settings(), client=client) == [
        "osft-20261130-1200",
        "osft-20261201-0900",
    ]


def test_promoted_checkpoints_empty_when_chain_is_empty():
    client = FakeS3Client()

    assert promoted_checkpoints(BASE_MODEL, settings=make_settings(), client=client) == []


def test_resolve_training_base_reuses_previous_checkpoint():
    client = FakeS3Client()
    stage_checkpoint(client, "osft-20261130-1200")
    stage_checkpoint(client, "osft-20261201-0900")

    training_base = resolve_training_base(BASE_MODEL, settings=make_settings(), client=client)

    assert training_base.incremental is True
    assert training_base.source == f"s3://{BUCKET}/models/{BASE_MODEL}/osft/osft-20261201-0900"


def test_resolve_training_base_falls_back_to_bare_model():
    client = FakeS3Client()

    training_base = resolve_training_base(BASE_MODEL, settings=make_settings(), client=client)

    assert training_base.incremental is False
    assert training_base.source == BASE_MODEL


def test_parse_gate_report_returns_composite():
    assert parse_gate_report(make_report(composite=0.91)) == 0.91


def test_parse_gate_report_rejects_bool_composite():
    # bool is an int subclass, but a bare true is not a composite score.
    with pytest.raises(CheckpointGateError, match="no composite score"):
        parse_gate_report({"composite": True, "passed": True, "threshold": 0.8})
