"""Seed-corpus unit tests (FakeS3Client + FakeOgxClient, no network)."""

import json
from pathlib import Path

import pytest
from bootstrap.s4 import S4Settings
from bootstrap.seed_corpus import SeedError, seed_corpus

from tests.fake_ogx import FakeOgxClient
from tests.fake_s3 import FakeS3Client

BUCKET = "test-bucket"
STORE_NAME = "noc-corpus"
FT_DATASET_KEY = "sdg/ft_dataset.jsonl"

CORE_MD = (
    b"# core runbook\n\n"
    b"First paragraph of the core runbook.\n\n"
    b"Second paragraph of the core runbook.\n"
)
GNB_MD = b"# gnb restart\n\nSteps to restart the gNodeB.\n\n## Verification\n\nCheck the cell.\n"


def make_settings() -> S4Settings:
    return S4Settings(
        endpoint="http://s4-test",
        access_key="key",
        secret_key="secret",
        bucket=BUCKET,
        secure=False,
    )


def make_clients(tmp_path: Path) -> tuple[FakeS3Client, FakeOgxClient]:
    s3 = FakeS3Client()
    s3.create_bucket(BUCKET)
    s3._put(BUCKET, "corpus/core.md", CORE_MD)
    s3._put(BUCKET, "corpus/ran/gnb.md", GNB_MD)
    s3._put(BUCKET, "models/gpt-oss-20b.gguf", b"gguf")  # not corpus — ignored
    return s3, FakeOgxClient()


def ft_rows(s3: FakeS3Client) -> list[dict]:
    body = s3.objects[(BUCKET, FT_DATASET_KEY)].decode("utf-8")
    return [json.loads(line) for line in body.splitlines()]


def test_seed_uploads_docling_chunks_and_writes_ft_dataset(tmp_path):
    s3, ogx = make_clients(tmp_path)

    results = seed_corpus(
        settings=make_settings(), vector_store_name=STORE_NAME, ogx=ogx, client=s3
    )

    # One merged HybridChunker chunk per runbook section: core.md has a
    # single section (merged peers), gnb.md has two sections.
    expected = ["core.md#chunk-0000", "ran/gnb.md#chunk-0000", "ran/gnb.md#chunk-0001"]
    assert sorted(results) == expected
    assert set(results.values()) == {"completed"}
    filenames = [name for name, _ in ogx.uploads]
    assert filenames == ["core.md#chunk-0000", "ran/gnb.md#chunk-0000", "ran/gnb.md#chunk-0001"]
    chunk_texts = dict(ogx.uploads)
    assert b"First paragraph" in chunk_texts["core.md#chunk-0000"]
    assert b"Steps to restart the gNodeB." in chunk_texts["ran/gnb.md#chunk-0000"]
    store = ogx.list_vector_stores()[0]
    assert store["name"] == STORE_NAME
    assert store["provider_id"] == "pgvector"
    assert store["embedding_dimension"] == 768

    # The FT dataset (same single parse) lands in S4 with the SDG columns.
    rows = ft_rows(s3)
    assert {row["domain"] for row in rows} == {"general", "ran"}
    assert any(row["document_outline"] == "gnb restart > Verification" for row in rows)


def test_seed_is_idempotent_at_chunk_granularity(tmp_path):
    s3, ogx = make_clients(tmp_path)

    seed_corpus(settings=make_settings(), vector_store_name=STORE_NAME, ogx=ogx, client=s3)
    results = seed_corpus(
        settings=make_settings(), vector_store_name=STORE_NAME, ogx=ogx, client=s3
    )

    assert len(results) == 3
    assert len(ogx.uploads) == 3  # nothing re-uploaded
    assert len(ogx.list_vector_stores()) == 1  # store reused, not recreated


def test_seed_retries_chunks_that_failed_attachment(tmp_path):
    """Chunks left in 'failed' state are re-uploaded and re-attached."""
    s3, ogx = make_clients(tmp_path)
    ogx.attach_status = "failed"

    with pytest.raises(SeedError, match="failed to ingest"):
        seed_corpus(settings=make_settings(), vector_store_name=STORE_NAME, ogx=ogx, client=s3)

    ogx.attach_status = "completed"
    results = seed_corpus(
        settings=make_settings(), vector_store_name=STORE_NAME, ogx=ogx, client=s3
    )

    assert len(results) == 3
    # first chunk uploaded once before the failure and again on the retry
    assert [name for name, _ in ogx.uploads] == [
        "core.md#chunk-0000",
        "core.md#chunk-0000",
        "ran/gnb.md#chunk-0000",
        "ran/gnb.md#chunk-0001",
    ]
    assert len(ogx.list_vector_stores()) == 1  # store reused, not recreated


def test_seed_reuses_existing_store_by_name(tmp_path):
    s3, ogx = make_clients(tmp_path)
    existing = ogx.create_vector_store(
        name=STORE_NAME, provider_id="pgvector", embedding_model="m", embedding_dimension=768
    )

    seed_corpus(settings=make_settings(), vector_store_name=STORE_NAME, ogx=ogx, client=s3)

    assert len(ogx.list_vector_stores()) == 1
    assert ogx.list_store_files(existing["id"])


def test_seed_raises_when_attachment_fails(tmp_path):
    s3, ogx = make_clients(tmp_path)
    ogx.attach_status = "failed"

    with pytest.raises(SeedError, match="failed to ingest"):
        seed_corpus(settings=make_settings(), vector_store_name=STORE_NAME, ogx=ogx, client=s3)


def test_seed_raises_when_ogx_never_becomes_healthy(tmp_path, monkeypatch):
    s3, ogx = make_clients(tmp_path)
    ogx.healthy_value = False
    monkeypatch.setenv("OGX_WAIT_SECONDS", "0")

    with pytest.raises(SeedError, match="not healthy"):
        seed_corpus(settings=make_settings(), vector_store_name=STORE_NAME, ogx=ogx, client=s3)
