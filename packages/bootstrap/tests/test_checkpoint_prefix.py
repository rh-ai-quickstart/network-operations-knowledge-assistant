"""Raw-prefix promotion seam tests (GAP-14, APPENG-7105): fetch + S4 copy, no network."""

import pytest
from bootstrap import checkpoint_sync
from bootstrap.checkpoint_sync import (
    CheckpointGateError,
    CheckpointLineage,
    fetch_checkpoint,
    parse_s3_uri,
    raw_checkpoint_prefix,
    sync_checkpoint_from_prefix,
)
from bootstrap.model_sync import COMPLETE_MARKER, ModelSyncError

from tests.fake_s3 import FakeS3Client

BUCKET = "test-bucket"
BASE_MODEL = "openai/gpt-oss-20b"
RUN_ID = "r1"
RAW_PREFIX = f"checkpoints/openai_gpt-oss-20b/pipeline-{RUN_ID}"
RAW_URI = f"s3://{BUCKET}/{RAW_PREFIX}"
GATED_PREFIX = f"models/{BASE_MODEL}/osft/pipeline-{RUN_ID}"

PASSED_GATE = {"composite": 0.82, "threshold": 0.7, "passed": True}
FAILED_GATE = {"composite": 0.61, "threshold": 0.7, "passed": False}


def seed_raw_checkpoint(client: FakeS3Client, name: str = RAW_PREFIX, marker: bool = True) -> None:
    client._put(BUCKET, f"{name}/model.safetensors", b"tuned-weights")
    client._put(BUCKET, f"{name}/tokenizer.json", b"tokenizer")
    if marker:
        client._put(BUCKET, f"{name}/{COMPLETE_MARKER}", b"")


def fake_s3(monkeypatch, registrations: list) -> FakeS3Client:
    client = FakeS3Client()
    client.buckets.add(BUCKET)
    monkeypatch.setenv("S4_BUCKET", BUCKET)
    monkeypatch.setattr(checkpoint_sync, "s4_client", lambda settings: client)
    monkeypatch.setattr(
        checkpoint_sync,
        "_register_mlflow",
        lambda lineage, source, score: registrations.append((lineage, source, score)),
    )
    return client


def test_parse_s3_uri_splits_bucket_and_prefix():
    assert parse_s3_uri(f"s3://{BUCKET}/checkpoints/base/name") == (
        BUCKET,
        "checkpoints/base/name",
    )
    assert parse_s3_uri(f"s3://{BUCKET}/checkpoints/base/name/") == (
        BUCKET,
        "checkpoints/base/name",
    )


def test_parse_s3_uri_rejects_malformed():
    with pytest.raises(ModelSyncError, match="not an s3:// URI"):
        parse_s3_uri("http://bucket/prefix")
    with pytest.raises(ModelSyncError, match="bucket and a prefix"):
        parse_s3_uri(f"s3://{BUCKET}")


def test_raw_checkpoint_prefix_sanitizes_base_model_only():
    assert raw_checkpoint_prefix(BASE_MODEL, "pipeline-r1") == RAW_PREFIX
    # The gated side keeps the slash — each prefix follows its writer.
    assert checkpoint_sync.checkpoint_s3_prefix(BASE_MODEL, "pipeline-r1") == GATED_PREFIX


def test_fetch_checkpoint_materializes_files_without_marker(tmp_path, monkeypatch):
    client = fake_s3(monkeypatch, [])
    seed_raw_checkpoint(client)

    destination = fetch_checkpoint(RAW_URI, tmp_path / "model", client=client)

    assert (destination / "model.safetensors").read_bytes() == b"tuned-weights"
    assert (destination / "tokenizer.json").read_bytes() == b"tokenizer"
    # The marker is upload bookkeeping, not part of the served checkpoint.
    assert not (destination / COMPLETE_MARKER).exists()


def test_fetch_checkpoint_refuses_partial_upload(tmp_path, monkeypatch):
    client = fake_s3(monkeypatch, [])
    seed_raw_checkpoint(client, marker=False)

    with pytest.raises(ModelSyncError, match="marker missing"):
        fetch_checkpoint(RAW_URI, tmp_path / "model", client=client)


def test_fetch_checkpoint_stays_inside_the_slash_boundary(tmp_path, monkeypatch):
    """A listing of pipeline-r1 must not pull in pipeline-r10's files."""
    client = fake_s3(monkeypatch, [])
    seed_raw_checkpoint(client, RAW_PREFIX)
    seed_raw_checkpoint(client, "checkpoints/openai_gpt-oss-20b/pipeline-r10")

    destination = fetch_checkpoint(RAW_URI, tmp_path / "model", client=client)

    assert sorted(path.name for path in destination.iterdir()) == [
        "model.safetensors",
        "tokenizer.json",
    ]


def test_sync_from_prefix_copies_and_registers_on_passed_gate(monkeypatch):
    client = fake_s3(monkeypatch, registrations := [])
    seed_raw_checkpoint(client)

    results = sync_checkpoint_from_prefix(
        checkpoint_uri=RAW_URI,
        lineage=CheckpointLineage(
            base_model=BASE_MODEL,
            training_data=f"s3://{BUCKET}/data/sdg_output.jsonl",
            training_samples=1250,
        ),
        gate_report=PASSED_GATE,
        client=client,
    )

    assert results == {f"s3://{BUCKET}/{GATED_PREFIX}": RAW_URI}
    assert client.objects[(BUCKET, f"{GATED_PREFIX}/model.safetensors")] == b"tuned-weights"
    assert client.objects[(BUCKET, f"{GATED_PREFIX}/tokenizer.json")] == b"tokenizer"
    assert client.objects[(BUCKET, f"{GATED_PREFIX}/{COMPLETE_MARKER}")] == b""
    lineage, source, score = registrations[0]
    assert lineage.training_samples == 1250
    assert source == f"s3://{BUCKET}/{GATED_PREFIX}"
    assert score == 0.82


def test_sync_from_prefix_refuses_failed_gate(monkeypatch):
    client = fake_s3(monkeypatch, registrations := [])
    seed_raw_checkpoint(client)

    with pytest.raises(CheckpointGateError, match="gate not passed"):
        sync_checkpoint_from_prefix(
            checkpoint_uri=RAW_URI,
            lineage=CheckpointLineage(base_model=BASE_MODEL),
            gate_report=FAILED_GATE,
            client=client,
        )

    assert registrations == []
    assert not any(key.startswith("models/") for _bucket, key in client.objects)


def test_sync_from_prefix_refuses_partial_upload(monkeypatch):
    client = fake_s3(monkeypatch, [])
    seed_raw_checkpoint(client, marker=False)

    with pytest.raises(ModelSyncError, match="marker missing"):
        sync_checkpoint_from_prefix(
            checkpoint_uri=RAW_URI,
            lineage=CheckpointLineage(base_model=BASE_MODEL),
            gate_report=PASSED_GATE,
            client=client,
        )


def test_sync_from_prefix_is_retry_safe(monkeypatch):
    """A retry after a successful copy skips the copy but re-registers."""
    client = fake_s3(monkeypatch, registrations := [])
    seed_raw_checkpoint(client)
    lineage = CheckpointLineage(base_model=BASE_MODEL)

    sync_checkpoint_from_prefix(RAW_URI, lineage, PASSED_GATE, client=client)
    copy_keys_before = {key for _bucket, key in client.objects if key.startswith("models/")}
    results = sync_checkpoint_from_prefix(RAW_URI, lineage, PASSED_GATE, client=client)

    assert results == {f"s3://{BUCKET}/{GATED_PREFIX}": "(already staged)"}
    assert {key for _bucket, key in client.objects if key.startswith("models/")} == copy_keys_before
    assert len(registrations) == 2


def test_sync_from_prefix_checkpoint_name_defaults_to_last_segment(monkeypatch):
    client = fake_s3(monkeypatch, [])
    seed_raw_checkpoint(client)

    sync_checkpoint_from_prefix(
        RAW_URI, CheckpointLineage(base_model=BASE_MODEL), PASSED_GATE, client=client
    )

    assert (BUCKET, f"{GATED_PREFIX}/{COMPLETE_MARKER}") in client.objects


def test_sync_from_prefix_explicit_name_redirects_destination(monkeypatch):
    client = fake_s3(monkeypatch, [])
    seed_raw_checkpoint(client)

    sync_checkpoint_from_prefix(
        RAW_URI,
        CheckpointLineage(base_model=BASE_MODEL),
        PASSED_GATE,
        client=client,
        checkpoint_name="osft-20261201-0900",
    )

    assert (BUCKET, f"models/{BASE_MODEL}/osft/osft-20261201-0900/{COMPLETE_MARKER}") in (
        client.objects
    )


def test_cli_dispatches_fetch_checkpoint(tmp_path, monkeypatch, capsys):
    """``python -m bootstrap fetch-checkpoint URI DIR`` — the eval endpoint
    initContainer's entrypoint."""
    from bootstrap.__main__ import main as cli_main

    client = fake_s3(monkeypatch, [])
    seed_raw_checkpoint(client)

    exit_code = cli_main(["fetch-checkpoint", RAW_URI, str(tmp_path / "model")])

    assert exit_code == 0
    assert (tmp_path / "model" / "model.safetensors").read_bytes() == b"tuned-weights"
    assert RAW_URI in capsys.readouterr().out
