"""Seed-corpus unit tests (FakeS3Client + FakeOgxClient, no network)."""

import json
import logging
from pathlib import Path

import pytest
from bootstrap.docling_parse import chunk_digest, chunk_filename, parse_markdown, rag_chunks
from bootstrap.seed_corpus import (
    ATTACH_CHUNKING_ID,
    ATTACH_CHUNKING_STRATEGY,
    DEFAULT_EMBEDDING_MODEL,
    EMBEDDING_DIMENSION,
    SeedError,
    _chunk_tokenizer,
    _delete_superseded,
    _seed_chunk,
    seed_corpus,
)
from common.s4 import S4Settings

from tests.fake_ogx import AUTO_CHUNK_WINDOW_TOKENS, FakeOgxClient
from tests.fake_s3 import FakeS3Client
from tests.test_docling_parse import make_docx, make_html, make_pdf, make_scanned_pdf

BUCKET = "test-bucket"
STORE_NAME = "noc-corpus"
FT_DATASET_KEY = "sdg/ft_dataset.jsonl"

CORE_MD = (
    b"# core runbook\n\n"
    b"First paragraph of the core runbook.\n\n"
    b"Second paragraph of the core runbook.\n"
)
GNB_MD = b"# gnb restart\n\nSteps to restart the gNodeB.\n\n## Verification\n\nCheck the cell.\n"


@pytest.fixture(autouse=True)
def _offline_huggingface(monkeypatch):
    """Keep the tokenizer resolution off the network in every seed test.

    The whitespace fallback then matches ``expected_chunk_names``, which
    chunks with the offline default tokenizer.
    """
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")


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


def expected_chunk_names(filename: str, content: bytes) -> list[str]:
    """Digest-qualified chunk names the seeder derives from ``content``."""
    document = parse_markdown(filename, content)
    return [
        chunk_filename(filename, index, chunk_digest(text))
        for index, text in enumerate(rag_chunks(document))
    ]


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
    expected = sorted(
        expected_chunk_names("core.md", CORE_MD) + expected_chunk_names("ran/gnb.md", GNB_MD)
    )
    assert sorted(results) == expected
    assert set(results.values()) == {"completed"}
    filenames = [name for name, _ in ogx.uploads]
    assert sorted(filenames) == expected
    chunk_texts = dict(ogx.uploads)
    core_name = expected_chunk_names("core.md", CORE_MD)[0]
    assert b"First paragraph" in chunk_texts[core_name]
    store = ogx.list_vector_stores()[0]
    assert store["name"] == STORE_NAME
    assert store["provider_id"] == "pgvector"
    # No-env path: the store is created with the pinned defaults, asserted
    # as literals so changing them (and the chart embedding.* values they
    # must match) is a conscious act.
    assert store["embedding_model"] == "sentence-transformers/farbodtavakkoli/OTel-Embedding-109M"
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
    assert len(ogx.attaches) == 3  # nothing re-attached
    assert ogx.deletes == []  # nothing superseded
    assert len(ogx.list_vector_stores()) == 1  # store reused, not recreated


def test_seed_attaches_every_chunk_with_the_single_chunk_strategy(tmp_path):
    """Every attach carries the static single-chunk strategy, so OGX's
    inline::auto file processor stores the pre-chunked uploads verbatim
    instead of re-chunking them server-side."""
    s3, ogx = make_clients(tmp_path)

    seed_corpus(settings=make_settings(), vector_store_name=STORE_NAME, ogx=ogx, client=s3)

    assert ogx.attaches
    assert all(attach["chunking_strategy"] == ATTACH_CHUNKING_STRATEGY for attach in ogx.attaches)


def test_seed_stores_an_oversized_chunk_verbatim(tmp_path):
    """A chunk bigger than OGX's auto window lands as exactly one stored
    chunk, byte-identical to the seeded text — no second-pass splitting."""
    s3, ogx = make_clients(tmp_path)
    store_id = ogx.create_vector_store(
        name=STORE_NAME,
        provider_id="pgvector",
        embedding_model=DEFAULT_EMBEDDING_MODEL,
        embedding_dimension=EMBEDDING_DIMENSION,
    )["id"]
    # Oversized vs the server's 800-token auto window, still under the
    # strategy's 4096-token static window: the double-chunking case the
    # strategy must prevent.
    oversized = "\n".join(f"paragraph {index} of the oversized chunk." for index in range(400))
    assert len(oversized.split()) > AUTO_CHUNK_WINDOW_TOKENS

    status = _seed_chunk("core.md#chunk-0000-deadbeef.md", oversized, "core.md", ogx, store_id)

    assert status == "completed"
    (file_object,) = ogx.list_store_files(store_id)
    assert file_object["chunks"] == [oversized]

    # Contrast — the same content attached without a strategy (the
    # server default, auto) is what the fix prevents: several stored
    # chunks that no longer match the seeded chunk boundaries.
    unstrategized_id = ogx.upload_file("core.md#chunk-0000-deadbeef.md", oversized.encode("utf-8"))
    ogx.attach_file(store_id, unstrategized_id)
    (unstrategized,) = [
        file_object
        for file_object in ogx.list_store_files(store_id)
        if file_object["id"] == unstrategized_id
    ]
    assert len(unstrategized["chunks"]) > 1


def test_seed_reingests_edited_chunks_and_deletes_stale_ones(tmp_path):
    """Content edits change the digest-qualified name; stale chunks go."""
    s3, ogx = make_clients(tmp_path)
    seed_corpus(settings=make_settings(), vector_store_name=STORE_NAME, ogx=ogx, client=s3)
    original_names = set(expected_chunk_names("core.md", CORE_MD))
    store_id = ogx.list_vector_stores()[0]["id"]

    edited_md = CORE_MD.replace(b"First paragraph", b"Edited paragraph")
    s3._put(BUCKET, "corpus/core.md", edited_md)
    results = seed_corpus(
        settings=make_settings(), vector_store_name=STORE_NAME, ogx=ogx, client=s3
    )

    edited_names = set(expected_chunk_names("core.md", edited_md))
    assert edited_names != original_names
    assert edited_names <= set(results)
    remaining = {
        file_object["attributes"]["filename"] for file_object in ogx.list_store_files(store_id)
    }
    assert not (original_names - edited_names) & remaining  # stale chunk gone
    assert edited_names <= remaining
    assert ogx.deletes  # the superseded attachment was deleted


def test_seed_deletes_legacy_whole_document_files(tmp_path):
    """Pre-chunking whole-document attachments are removed on upgrade."""
    s3, ogx = make_clients(tmp_path)
    store = ogx.create_vector_store(
        name=STORE_NAME,
        provider_id="pgvector",
        embedding_model=DEFAULT_EMBEDDING_MODEL,
        embedding_dimension=EMBEDDING_DIMENSION,
    )
    legacy_file_id = ogx.upload_file("ran/gnb.md", GNB_MD)
    ogx.attach_file(store["id"], legacy_file_id, attributes={"filename": "ran/gnb.md"})

    seed_corpus(settings=make_settings(), vector_store_name=STORE_NAME, ogx=ogx, client=s3)

    remaining = {
        file_object["attributes"]["filename"] for file_object in ogx.list_store_files(store["id"])
    }
    assert "ran/gnb.md" not in remaining
    assert (store["id"], legacy_file_id) in ogx.deletes


def test_seed_reingests_files_attached_under_an_old_chunking_strategy(tmp_path):
    """A store seeded before the single-chunk strategy (APPENG-7177)
    re-seeds green while keeping the server-side re-chunked chunks,
    because the strategy was not part of the skip identity. The chunking
    stamp on the attach attributes now is: those files fail the skip,
    re-attach under the current strategy, and the stale attachments are
    deleted."""
    s3, ogx = make_clients(tmp_path)
    store = ogx.create_vector_store(
        name=STORE_NAME,
        provider_id="pgvector",
        embedding_model=DEFAULT_EMBEDDING_MODEL,
        embedding_dimension=EMBEDDING_DIMENSION,
    )
    # Pre-strategy seeding: the pre-7177 attach call — chunk-named and
    # source-stamped, but no chunking_strategy and no chunking stamp.
    document = parse_markdown("core.md", CORE_MD)
    stale_texts = list(rag_chunks(document))
    stale_file_ids = []
    for index, chunk_text in enumerate(stale_texts):
        name = chunk_filename("core.md", index, chunk_digest(chunk_text))
        file_id = ogx.upload_file(name, chunk_text.encode("utf-8"))
        ogx.attach_file(store["id"], file_id, attributes={"filename": name, "source": "core.md"})
        stale_file_ids.append(file_id)

    results = seed_corpus(
        settings=make_settings(), vector_store_name=STORE_NAME, ogx=ogx, client=s3
    )

    core_names = expected_chunk_names("core.md", CORE_MD)
    assert set(core_names) <= set(results)
    # every core.md chunk re-attached under the current strategy ...
    strategized = {
        attach["attributes"]["filename"]
        for attach in ogx.attaches
        if attach["attributes"].get("source") == "core.md"
        and attach["chunking_strategy"] == ATTACH_CHUNKING_STRATEGY
    }
    assert strategized == set(core_names)
    # ... the stale attachments were deleted, not left behind the skip ...
    assert all((store["id"], file_id) in ogx.deletes for file_id in stale_file_ids)
    # ... and what remains of the source is stamped current and verbatim.
    remaining = [
        file_object
        for file_object in ogx.list_store_files(store["id"])
        if file_object["attributes"].get("source") == "core.md"
    ]
    assert {file_object["attributes"]["filename"] for file_object in remaining} == set(core_names)
    assert all(
        file_object["attributes"]["chunking"] == ATTACH_CHUNKING_ID for file_object in remaining
    )
    stored_chunks = {
        file_object["attributes"]["filename"]: file_object["chunks"] for file_object in remaining
    }
    for name, chunk_text in zip(core_names, stale_texts, strict=True):
        assert stored_chunks[name] == [chunk_text]

    # Idempotency preserved: the run after the repair is a no-op.
    uploads_before, attaches_before = len(ogx.uploads), len(ogx.attaches)
    results = seed_corpus(
        settings=make_settings(), vector_store_name=STORE_NAME, ogx=ogx, client=s3
    )
    assert len(results) == 3
    assert len(ogx.uploads) == uploads_before  # nothing re-uploaded
    assert len(ogx.attaches) == attaches_before  # nothing re-attached
    assert ogx.deletes == [(store["id"], file_id) for file_id in stale_file_ids]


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
    first_name = expected_chunk_names("core.md", CORE_MD)[0]
    assert [name for name, _ in ogx.uploads][:2] == [first_name, first_name]
    assert len(ogx.list_vector_stores()) == 1  # store reused, not recreated


def test_seed_raises_when_attachment_fails(tmp_path):
    s3, ogx = make_clients(tmp_path)
    ogx.attach_status = "failed"

    with pytest.raises(SeedError, match="failed to ingest"):
        seed_corpus(settings=make_settings(), vector_store_name=STORE_NAME, ogx=ogx, client=s3)


def test_seed_raises_on_empty_corpus_without_touching_ft_dataset(tmp_path):
    s3 = FakeS3Client()
    s3.create_bucket(BUCKET)

    with pytest.raises(SeedError, match="no corpus objects"):
        seed_corpus(
            settings=make_settings(), vector_store_name=STORE_NAME, ogx=FakeOgxClient(), client=s3
        )

    assert (BUCKET, FT_DATASET_KEY) not in s3.objects


def test_seed_raises_when_objects_exist_but_none_are_supported(tmp_path):
    """The remedy for unsupported objects is not 'run upload-corpus'."""
    s3 = FakeS3Client()
    s3.create_bucket(BUCKET)
    s3._put(BUCKET, "corpus/ran/gnb.txt", b"plain text")

    with pytest.raises(SeedError, match="none have a supported extension"):
        seed_corpus(
            settings=make_settings(), vector_store_name=STORE_NAME, ogx=FakeOgxClient(), client=s3
        )

    assert (BUCKET, FT_DATASET_KEY) not in s3.objects


def test_seed_fails_loudly_when_a_source_parses_to_zero_chunks(tmp_path):
    """An empty source must fail the seed naming the file, not silently
    vanish from the store and the FT dataset."""
    s3 = FakeS3Client()
    s3.create_bucket(BUCKET)
    s3._put(BUCKET, "corpus/empty.md", b"")  # parses to zero chunks and rows

    with pytest.raises(SeedError, match=r"corpus object empty.md produced no chunks"):
        seed_corpus(
            settings=make_settings(), vector_store_name=STORE_NAME, ogx=FakeOgxClient(), client=s3
        )

    assert (BUCKET, FT_DATASET_KEY) not in s3.objects


def test_seed_fails_loudly_on_a_scanned_pdf(tmp_path):
    """A scanned/image-only PDF parses green (SUCCESS, zero text cells —
    no OCR in the model-free pipeline); the seed must still fail loudly,
    naming the file, instead of silently skipping the document."""
    s3, ogx = make_clients(tmp_path)
    s3._put(BUCKET, "documents/vendor/scan.pdf", make_scanned_pdf())

    with pytest.raises(SeedError, match=r"vendor/scan.pdf.*scanned"):
        seed_corpus(settings=make_settings(), vector_store_name=STORE_NAME, ogx=ogx, client=s3)

    assert (BUCKET, FT_DATASET_KEY) not in s3.objects


def test_seed_scanned_replacement_never_wipes_previously_good_chunks(tmp_path):
    """Replacing a text PDF with a scanned version and re-seeding must
    fail loudly and keep the good chunks — pre-fix, the zero-chunk parse
    made the superseded-cleanup delete every attachment of the source."""
    s3, ogx = make_clients(tmp_path)
    s3._put(BUCKET, "documents/vendor/manual.pdf", make_pdf())
    seed_corpus(settings=make_settings(), vector_store_name=STORE_NAME, ogx=ogx, client=s3)
    store_id = ogx.list_vector_stores()[0]["id"]
    seeded = {
        file_object["attributes"]["filename"] for file_object in ogx.list_store_files(store_id)
    }
    manual_chunks = {name for name in seeded if name.startswith("vendor/manual#")}
    assert manual_chunks

    s3._put(BUCKET, "documents/vendor/manual.pdf", make_scanned_pdf())
    with pytest.raises(SeedError, match=r"vendor/manual.pdf produced no chunks"):
        seed_corpus(settings=make_settings(), vector_store_name=STORE_NAME, ogx=ogx, client=s3)

    assert ogx.deletes == []  # nothing was wiped by the empty re-parse
    remaining = {
        file_object["attributes"]["filename"] for file_object in ogx.list_store_files(store_id)
    }
    assert manual_chunks <= remaining


def test_delete_superseded_keeps_attachments_when_no_current_chunks(tmp_path, caplog):
    """Structural guard: even if the zero-chunk SeedError were relaxed, an
    empty current set must never delete the source's existing chunks."""
    s3, ogx = make_clients(tmp_path)
    seed_corpus(settings=make_settings(), vector_store_name=STORE_NAME, ogx=ogx, client=s3)
    store_id = ogx.list_vector_stores()[0]["id"]
    store_files = ogx.list_store_files(store_id)

    with caplog.at_level(logging.WARNING, logger="bootstrap.seed_corpus"):
        _delete_superseded(ogx, store_id, "core.md", set(), store_files)

    assert ogx.deletes == []
    assert "keeping its existing attachments" in caplog.text


def test_seed_reuses_existing_store_by_name(tmp_path):
    s3, ogx = make_clients(tmp_path)
    existing = ogx.create_vector_store(
        name=STORE_NAME,
        provider_id="pgvector",
        embedding_model=DEFAULT_EMBEDDING_MODEL,
        embedding_dimension=EMBEDDING_DIMENSION,
    )

    seed_corpus(settings=make_settings(), vector_store_name=STORE_NAME, ogx=ogx, client=s3)

    assert len(ogx.list_vector_stores()) == 1
    assert ogx.list_store_files(existing["id"])


def test_seed_raises_when_reused_store_embeds_a_different_model(tmp_path):
    """A reused store keeps its original embedding — refuse loudly.

    Overriding embedding.* on an existing deployment would change the
    query-side model but not the store's, silently diverging the two.
    """
    s3, ogx = make_clients(tmp_path)
    ogx.create_vector_store(
        name=STORE_NAME,
        provider_id="pgvector",
        embedding_model="sentence-transformers/old-embed",
        embedding_dimension=EMBEDDING_DIMENSION,
    )

    with pytest.raises(SeedError, match="cannot be re-embedded") as excinfo:
        seed_corpus(settings=make_settings(), vector_store_name=STORE_NAME, ogx=ogx, client=s3)

    # The error names both models and the recovery path.
    message = str(excinfo.value)
    assert "sentence-transformers/old-embed" in message
    assert DEFAULT_EMBEDDING_MODEL in message
    assert "bff.ogxVectorStoreName" in message


def test_seed_raises_when_reused_store_embeds_a_different_dimension(tmp_path):
    s3, ogx = make_clients(tmp_path)
    ogx.create_vector_store(
        name=STORE_NAME,
        provider_id="pgvector",
        embedding_model=DEFAULT_EMBEDDING_MODEL,
        embedding_dimension=1024,
    )

    with pytest.raises(SeedError, match=r"dimension 1024 vs requested 768"):
        seed_corpus(settings=make_settings(), vector_store_name=STORE_NAME, ogx=ogx, client=s3)


def test_seed_reuses_store_matching_the_requested_embedding(tmp_path, monkeypatch):
    """The comparison uses the requested (env) embedding, not the default."""
    s3, ogx = make_clients(tmp_path)
    monkeypatch.setenv("EMBEDDING_MODEL", "sentence-transformers/other-embed")
    monkeypatch.setenv("EMBEDDING_DIMENSION", "1024")
    existing = ogx.create_vector_store(
        name=STORE_NAME,
        provider_id="pgvector",
        embedding_model="sentence-transformers/other-embed",
        embedding_dimension=1024,
    )

    results = seed_corpus(
        settings=make_settings(), vector_store_name=STORE_NAME, ogx=ogx, client=s3
    )

    assert len(results) == 3
    assert len(ogx.list_vector_stores()) == 1  # reused, not recreated
    assert ogx.list_store_files(existing["id"])


def test_seed_reuses_store_when_listing_omits_embedding_fields(tmp_path, caplog):
    """A listing without embedding fields has nothing to compare — reuse,
    with a warning so the skipped check is visible in the logs."""
    s3, ogx = make_clients(tmp_path)
    existing = ogx.create_vector_store(
        name=STORE_NAME,
        provider_id="pgvector",
        embedding_model=DEFAULT_EMBEDDING_MODEL,
        embedding_dimension=EMBEDDING_DIMENSION,
    )
    del ogx.stores[existing["id"]]["embedding_model"]
    del ogx.stores[existing["id"]]["embedding_dimension"]

    with caplog.at_level(logging.WARNING, logger="bootstrap.seed_corpus"):
        results = seed_corpus(
            settings=make_settings(), vector_store_name=STORE_NAME, ogx=ogx, client=s3
        )

    assert len(results) == 3
    assert len(ogx.list_vector_stores()) == 1
    assert "listing omitted embedding fields" in caplog.text


def test_seed_creates_store_with_env_embedding_model(tmp_path, monkeypatch):
    """EMBEDDING_MODEL / EMBEDDING_DIMENSION (set by the chart from the
    `embedding` values) override the pinned default on store creation."""
    s3, ogx = make_clients(tmp_path)
    monkeypatch.setenv("EMBEDDING_MODEL", "sentence-transformers/other-embed")
    monkeypatch.setenv("EMBEDDING_DIMENSION", "1024")

    seed_corpus(settings=make_settings(), vector_store_name=STORE_NAME, ogx=ogx, client=s3)

    store = ogx.list_vector_stores()[0]
    assert store["embedding_model"] == "sentence-transformers/other-embed"
    assert store["embedding_dimension"] == 1024


def test_seed_raises_when_embedding_dimension_env_is_not_an_integer(tmp_path, monkeypatch):
    """A bad EMBEDDING_DIMENSION fails with a SeedError naming the env var."""
    s3, ogx = make_clients(tmp_path)
    monkeypatch.setenv("EMBEDDING_DIMENSION", "not-a-number")

    with pytest.raises(SeedError, match=r"EMBEDDING_DIMENSION env is not an integer"):
        seed_corpus(settings=make_settings(), vector_store_name=STORE_NAME, ogx=ogx, client=s3)


def test_seed_raises_when_ogx_never_becomes_healthy(tmp_path, monkeypatch):
    s3, ogx = make_clients(tmp_path)
    ogx.healthy_value = False
    monkeypatch.setenv("OGX_WAIT_SECONDS", "0")

    with pytest.raises(SeedError, match="not healthy"):
        seed_corpus(settings=make_settings(), vector_store_name=STORE_NAME, ogx=ogx, client=s3)


VENDOR_MD = b"# vendor escalation\n\nOpen a TAC case per the contract.\n"


def test_seed_ingests_documents_prefix(tmp_path):
    """Proprietary documents under documents/ flow through the same parse."""
    s3, ogx = make_clients(tmp_path)
    s3._put(BUCKET, "documents/escalation/vendor.md", VENDOR_MD)

    results = seed_corpus(
        settings=make_settings(), vector_store_name=STORE_NAME, ogx=ogx, client=s3
    )

    vendor_names = expected_chunk_names("escalation/vendor.md", VENDOR_MD)
    assert set(vendor_names) <= set(results)
    assert {row["domain"] for row in ft_rows(s3)} == {"general", "ran", "escalation"}


def test_seed_skips_unsupported_extensions_alongside_ingestable_ones(tmp_path):
    """Formats nothing can parse are skipped, not fatal."""
    s3, ogx = make_clients(tmp_path)
    s3._put(BUCKET, "documents/escalation/manual.txt", b"plain text notes")
    s3._put(
        BUCKET, "documents/escalation/notes.md", b"# escalation notes\n\nA paragraph of notes.\n"
    )

    results = seed_corpus(
        settings=make_settings(), vector_store_name=STORE_NAME, ogx=ogx, client=s3
    )

    assert "manual.txt" not in {name.split("#")[0] for name in results}
    assert "escalation/notes" in {name.split("#")[0] for name in results}
    assert len(results) == 4  # the runbooks' chunks + one notes chunk


def test_seed_raises_when_a_prefix_holds_only_unsupported_files(tmp_path):
    """An operator prefix of only unparsable files must not be masked by the demo corpus."""
    s3, ogx = make_clients(tmp_path)
    s3._put(BUCKET, "documents/escalation/manual.txt", b"plain text notes")

    with pytest.raises(SeedError, match=r"documents/ but none have a supported extension"):
        seed_corpus(settings=make_settings(), vector_store_name=STORE_NAME, ogx=ogx, client=s3)

    assert (BUCKET, FT_DATASET_KEY) not in s3.objects


def test_seed_ingests_pdf_docx_and_html_documents_end_to_end(tmp_path):
    """Non-markdown operator documents flow through the same single parse."""
    from bootstrap.docling_parse import parse_document

    s3, ogx = make_clients(tmp_path)
    # Distinct stems: the chunk namespace drops the source extension.
    documents_by_name = {
        "vendor/manual.pdf": make_pdf(),
        "vendor/handbook.docx": make_docx(),
        "vendor/page.html": make_html(),
    }
    for name, content in documents_by_name.items():
        s3._put(BUCKET, f"documents/{name}", content)

    results = seed_corpus(
        settings=make_settings(), vector_store_name=STORE_NAME, ogx=ogx, client=s3
    )

    # Every chunk of every format carries the .md extension (OGX routes
    # processing by it) and the chunk set matches the single parse.
    assert results
    assert all(name.endswith(".md") for name in results)
    for name, content in documents_by_name.items():
        document = parse_document(name, content)
        expected = {
            chunk_filename(name, index, chunk_digest(text))
            for index, text in enumerate(rag_chunks(document))
        }
        assert expected <= set(results), name
    # The FT dataset carries the parsed text of all three formats.
    documents = "\n".join(row["document"] for row in ft_rows(s3))
    assert "BTS is down for more than 4 hours" in documents
    assert {row["domain"] for row in ft_rows(s3)} == {"general", "ran", "vendor"}


def test_seed_fails_loudly_on_a_corrupt_pdf(tmp_path):
    """A PDF docling cannot parse must not silently vanish from the store."""
    s3, ogx = make_clients(tmp_path)
    s3._put(BUCKET, "documents/vendor/broken.pdf", b"%PDF-1.7 definitely not a pdf")

    with pytest.raises(Exception, match="broken.pdf"):
        seed_corpus(settings=make_settings(), vector_store_name=STORE_NAME, ogx=ogx, client=s3)


def test_chunk_tokenizer_prefers_the_configured_huggingface_model(monkeypatch):
    """The seed resolves a HuggingFace tokenizer for chunk token counting."""
    import bootstrap.seed_corpus as seed_module
    from bootstrap.docling_parse import DEFAULT_CHUNK_MAX_TOKENS

    requested: list[tuple[str, int]] = []
    sentinel = object()

    def fake_hf_tokenizer(model_name, max_tokens):
        requested.append((model_name, max_tokens))
        return sentinel

    monkeypatch.setattr(seed_module, "hf_chunk_tokenizer", fake_hf_tokenizer)
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.setenv("CHUNK_TOKENIZER_MODEL", "org/tokenizer-model")

    tokenizer = _chunk_tokenizer()

    assert tokenizer is sentinel
    assert requested == [("org/tokenizer-model", DEFAULT_CHUNK_MAX_TOKENS)]


def test_chunk_tokenizer_falls_back_to_whitespace_offline(caplog):
    """No Hub egress must not break the seed job — chunk counts degrade loudly."""
    from bootstrap.docling_parse import DEFAULT_CHUNK_MAX_TOKENS, WordTokenizer

    with caplog.at_level(logging.ERROR):
        tokenizer = _chunk_tokenizer()

    assert isinstance(tokenizer, WordTokenizer)
    assert tokenizer.max_tokens == DEFAULT_CHUNK_MAX_TOKENS
    # The fallback degrades every chunk boundary — it must log at ERROR
    # so a restricted-v2 deploy (unwritable HF cache) can never pass
    # unnoticed and silently serve whitespace-counted chunks.
    assert "fall back to whitespace" in caplog.text
    assert any(record.levelno == logging.ERROR for record in caplog.records)


def test_chunk_tokenizer_strict_zero_keeps_the_fallback(monkeypatch):
    """CHUNK_TOKENIZER_STRICT=0 is exactly today's behavior: whitespace fallback."""
    from bootstrap.docling_parse import WordTokenizer

    monkeypatch.setenv("CHUNK_TOKENIZER_STRICT", "0")

    tokenizer = _chunk_tokenizer()

    assert isinstance(tokenizer, WordTokenizer)


def test_chunk_tokenizer_strict_raises_when_hf_offline(monkeypatch):
    """CHUNK_TOKENIZER_STRICT=1 + HF_HUB_OFFLINE=1: the seed must fail, not degrade."""
    monkeypatch.setenv("CHUNK_TOKENIZER_STRICT", "1")

    with pytest.raises(SeedError, match="HF_HUB_OFFLINE=1"):
        _chunk_tokenizer()


def test_chunk_tokenizer_strict_raises_when_hf_load_fails(monkeypatch):
    """CHUNK_TOKENIZER_STRICT=true + tokenizer load error: hard failure."""
    import bootstrap.seed_corpus as seed_module

    def unavailable(model_name, max_tokens):
        raise RuntimeError("no egress to the Hub")

    monkeypatch.setattr(seed_module, "hf_chunk_tokenizer", unavailable)
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.setenv("CHUNK_TOKENIZER_STRICT", "true")

    with pytest.raises(SeedError, match="no egress to the Hub"):
        _chunk_tokenizer()


def test_chunk_tokenizer_default_matches_the_served_embedding_model():
    """The chunker's token counts must come from the tokenizer family of
    the embedding model the chart actually serves (embedding.modelId),
    not an unrelated MiniLM default."""
    from bootstrap.seed_corpus import (
        DEFAULT_CHUNK_TOKENIZER_MODEL,
        DEFAULT_EMBEDDING_MODEL,
    )

    assert DEFAULT_EMBEDDING_MODEL.endswith(DEFAULT_CHUNK_TOKENIZER_MODEL)


def test_seed_raises_on_cross_prefix_name_collision(tmp_path):
    """Same relative name under two prefixes would supersede chunks — refuse."""
    s3, ogx = make_clients(tmp_path)
    s3._put(BUCKET, "documents/core.md", b"# some other document")

    with pytest.raises(SeedError, match="same document name"):
        seed_corpus(settings=make_settings(), vector_store_name=STORE_NAME, ogx=ogx, client=s3)


class PaginatingS3Client(FakeS3Client):
    """Serves list_objects_v2 in one-key pages via the continuation token."""

    def list_objects_v2(self, Bucket, Prefix="", ContinuationToken=None, **_):  # noqa: N803
        keys = sorted(key for b, key in self.objects if b == Bucket and key.startswith(Prefix))
        index = 0 if ContinuationToken is None else int(ContinuationToken)
        page = keys[index : index + 1]
        response = {"Contents": [{"Key": key} for key in page]}
        if index + 1 < len(keys):
            response["NextContinuationToken"] = str(index + 1)
        return response


def test_seed_ingests_a_corpus_larger_than_one_list_page(tmp_path):
    """list_objects_v2 caps at 1000 keys — pagination must be followed."""
    s3 = PaginatingS3Client()
    s3.create_bucket(BUCKET)
    s3._put(BUCKET, "corpus/core.md", CORE_MD)
    s3._put(BUCKET, "corpus/ran/gnb.md", GNB_MD)

    results = seed_corpus(
        settings=make_settings(), vector_store_name=STORE_NAME, ogx=FakeOgxClient(), client=s3
    )

    assert len(results) == 3  # both runbooks made it through the one-key pages
