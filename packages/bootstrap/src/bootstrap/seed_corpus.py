"""Seed OGX + the FT dataset from a single Docling parse of the corpus.

Creates (or reuses) the vector store by name, then parses every corpus
object once with Docling (``bootstrap.docling_parse``) — markdown via
the pinned markdown adapter, PDF/DOCX/HTML/PPTX via the docling
converter. From that single parse the HybridChunker chunks (token
counts from a HuggingFace tokenizer when the Hub is reachable, else the
offline whitespace fallback) are uploaded to OGX and attached — OGX
embeds each pre-chunked file on attach, with a static single-chunk
strategy so the file processor stores the chunk verbatim instead of
re-chunking it — and the HierarchicalChunker output is written to S4 as
the SDG seed dataset (``sdg/ft_dataset.jsonl``).

The attach request stamps the chunk-qualified filename and the chunking
strategy identity into the file's attributes; files whose attachment
already reached ``completed`` under the current strategy are skipped,
so re-running the seed is idempotent at chunk granularity. The chunk
name carries a content digest, so an edited chunk is re-ingested under
its new name and the superseded attachment (stale chunk of the same
source, or a legacy whole-document file from the pre-chunking seeding
path) is deleted from the store. A completed attachment stamped with a
missing or older strategy — e.g. a store seeded before the
single-chunk strategy landed, whose files the server re-chunked — also
fails the skip, re-ingests under the current strategy, and has its
stale copy deleted, so a green re-seed can never leave double-chunked
chunks behind. Attachments left in ``failed`` (e.g. by a server-side
processing error) are re-uploaded and re-attached on the next run.

A source that parses to zero chunks (empty, scanned/image-only, or
corrupt document) fails the seed loudly instead of silently vanishing
from the store — and never triggers the superseded-chunk cleanup, so a
bad re-parse cannot wipe previously-seeded chunks.
"""

import logging
import os
import time

from common.s4 import (
    CORPUS_S3_PREFIX,
    DOCUMENTS_S3_PREFIX,
    S4Settings,
    s4_client,
)

from bootstrap.docling_parse import (
    DEFAULT_CHUNK_MAX_TOKENS,
    FT_DATASET_S3_KEY,
    INGESTED_EXTENSIONS,
    WordTokenizer,
    chunk_digest,
    chunk_filename,
    domain_for,
    ft_dataset_jsonl,
    ft_dataset_rows,
    hf_chunk_tokenizer,
    parse_document,
    rag_chunks,
)
from bootstrap.ogx import OgxClient, OgxError

logger = logging.getLogger(__name__)

DEFAULT_OGX_BASE_URL = "http://ogx-ai:8321"
DEFAULT_VECTOR_STORE_NAME = "noc-corpus"
DEFAULT_PROVIDER_ID = "pgvector"
# GSMA OTel embedding model (small, ungated), loaded inline on CPU by
# OGX's sentence-transformers provider. Kept in sync with the chart's
# embedding.modelId — the store-drift guard below ties the two together.
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/farbodtavakkoli/OTel-Embedding-109M"
EMBEDDING_DIMENSION = 768
FILE_COMPLETED = "completed"
FILE_FAILED = "failed"
POLL_INTERVAL_SECONDS = 2
DEFAULT_WAIT_TIMEOUT_SECONDS = 900
# The demo corpus (bootstrap job writes) and the proprietary documents
# (operator writes); both flow through one Docling parse.
INGEST_S3_PREFIXES = (CORPUS_S3_PREFIX, DOCUMENTS_S3_PREFIX)
# Tokenizer for HybridChunker token counting: the tokenizer of the
# embedding model the chart actually serves (chart value
# embedding.modelId), tokenizer files only (no weights). Any
# AutoTokenizer-loadable model works; override for offline mirrors.
DEFAULT_CHUNK_TOKENIZER_MODEL = "farbodtavakkoli/OTel-Embedding-109M"
# Attach-time chunking strategy: store each pre-chunked upload verbatim.
# An omitted strategy (or ``auto``) makes OGX's file processor re-chunk
# the file server-side — 800-token windows with 400-token overlap — so
# an oversized seed chunk would be split a second time and what lands in
# pgvector would no longer match the HybridChunker output. ``static``
# with the attach API's hard max window (4096 tokens) and zero overlap
# keeps every file a single chunk: HybridChunker caps chunks at 512
# tokens (DEFAULT_CHUNK_MAX_TOKENS), leaving 8x headroom. A chunk larger
# than 4096 tokens cannot be expressed by this API — the chunker cap
# must stay well below it.
ATTACH_CHUNKING_STRATEGY = {
    "type": "static",
    "static": {"max_chunk_size_tokens": 4096, "chunk_overlap_tokens": 0},
}
# Identity of the strategy above, derived so the two cannot drift:
# stamped into every attach's attributes and compared on re-seed. A
# completed attachment stamped differently (or not at all) fails the
# skip and re-ingests, and the stale copy is deleted — the strategy is
# part of the skip identity because it decides what the server stored.
ATTACH_CHUNKING_ID = (
    f"{ATTACH_CHUNKING_STRATEGY['type']}"
    f"-{ATTACH_CHUNKING_STRATEGY['static']['max_chunk_size_tokens']}"
    f"-{ATTACH_CHUNKING_STRATEGY['static']['chunk_overlap_tokens']}"
)


class SeedError(Exception):
    """Seeding failed (store attachment error, empty corpus, or timeout)."""


def seed_corpus(
    settings: S4Settings | None = None,
    vector_store_name: str | None = None,
    ogx: OgxClient | None = None,
    client=None,
    chunk_tokenizer=None,
) -> dict:
    """Seed OGX + the FT dataset from one Docling parse; returns per-chunk statuses.

    Waits for OGX health first (the pod downloads the embedding model on
    first start), so this is safe to run as a post-install Job.
    ``chunk_tokenizer`` overrides the HybridChunker token counter
    (tests inject a deterministic one; production resolves a
    HuggingFace tokenizer, see ``_chunk_tokenizer``).
    """
    settings = settings or S4Settings.from_env()
    ogx = ogx or OgxClient(os.environ.get("OGX_BASE_URL", DEFAULT_OGX_BASE_URL))
    vector_store_name = vector_store_name or os.environ.get(
        "OGX_VECTOR_STORE_NAME", DEFAULT_VECTOR_STORE_NAME
    )
    client = client or s4_client(settings)
    chunk_tokenizer = chunk_tokenizer or _chunk_tokenizer()

    _wait_for_ogx(ogx)
    store_id = _find_or_create_store(ogx, vector_store_name)
    # Completed attachments: skip-check identity and superseded-cleanup
    # candidates.
    store_files = ogx.list_store_files(store_id)
    attached = _completed_filenames(store_files)

    ingest_sources = _ingest_sources(client, settings.bucket)
    prefixes = ", ".join(f"s3://{settings.bucket}/{prefix}/" for prefix in INGEST_S3_PREFIXES)
    if not ingest_sources:
        raise SeedError(
            f"no corpus objects under {prefixes} (run 'python -m bootstrap upload-corpus' first)"
        )

    results: dict[str, str] = {}
    ft_rows: list[dict] = []
    for filename, key in ingest_sources.items():
        content = client.get_object(Bucket=settings.bucket, Key=key)["Body"].read()
        document = parse_document(filename, content)
        source_chunks = rag_chunks(document, tokenizer=chunk_tokenizer)
        if not source_chunks:
            # A scanned/image-only PDF (or any empty parse) reaches here
            # with a green docling status; without this check the source
            # would silently vanish from RAG and its superseded-cleanup
            # below would wipe any previously-seeded chunks.
            raise SeedError(
                f"corpus object {filename} produced no chunks "
                f"(empty, scanned, or corrupt document); refusing to seed"
            )
        ft_rows.extend(ft_dataset_rows(document, domain_for(filename)))
        chunk_statuses = _seed_chunks(filename, source_chunks, ogx, store_id, attached)
        results.update(chunk_statuses)
        _delete_superseded(ogx, store_id, filename, set(chunk_statuses), store_files)
    _write_ft_dataset(client, settings.bucket, ft_rows)
    logger.info("seeded %d chunks into store %s", len(results), store_id)
    return results


def _chunk_tokenizer():
    """HybridChunker token counter: HuggingFace tokenizer, offline fallback.

    The tokenizer files are tiny and ungated, so the download is a
    one-time seed-job cost; when the Hub is unreachable (air-gapped
    cluster, offline dev loop) the whitespace-counting WordTokenizer
    keeps the seed running with approximate token counts — loudly: the
    fallback degrades every chunk boundary, so it logs at ERROR and can
    never pass unnoticed in the job logs again. ``CHUNK_TOKENIZER_STRICT``
    (env, opt-in) turns that fallback into a hard seed failure for
    deployments that refuse silently-degraded chunk boundaries.
    """
    model = os.environ.get("CHUNK_TOKENIZER_MODEL", DEFAULT_CHUNK_TOKENIZER_MODEL)
    if os.environ.get("HF_HUB_OFFLINE") == "1":
        return _whitespace_tokenizer_fallback(model, "HF_HUB_OFFLINE=1")
    try:
        return hf_chunk_tokenizer(model, DEFAULT_CHUNK_MAX_TOKENS)
    except Exception as error:  # noqa: BLE001 - best effort by contract
        return _whitespace_tokenizer_fallback(model, str(error))


def _whitespace_tokenizer_fallback(model: str, reason: str):
    """The WordTokenizer fallback — or a SeedError when strict mode is on.

    ``CHUNK_TOKENIZER_STRICT`` (``1``/``true``) is the opt-in for
    deployments where whitespace-counted chunks are worse than no seed
    at all (air-gapped clusters without a Hub mirror): the seed fails
    with the reason instead of degrading. Default off — exactly the
    historical fallback.
    """
    if os.environ.get("CHUNK_TOKENIZER_STRICT", "").strip().lower() in {"1", "true"}:
        raise SeedError(
            f"chunk tokenizer {model!r} unavailable ({reason}) and CHUNK_TOKENIZER_STRICT "
            f"is set: refusing to seed with whitespace token counts. Point "
            f"CHUNK_TOKENIZER_MODEL at a tokenizer already in the image/HF "
            f"cache, or unset CHUNK_TOKENIZER_STRICT to allow the fallback"
        )
    logger.error(
        "chunk tokenizer %r unavailable (%s); chunk token counts fall back to whitespace",
        model,
        reason,
    )
    return WordTokenizer(max_tokens=DEFAULT_CHUNK_MAX_TOKENS)


def _wait_for_ogx(ogx: OgxClient, timeout_seconds: int | None = None) -> None:
    timeout_seconds = timeout_seconds or int(
        os.environ.get("OGX_WAIT_SECONDS", DEFAULT_WAIT_TIMEOUT_SECONDS)
    )
    deadline = time.monotonic() + timeout_seconds
    while not ogx.healthy():
        if time.monotonic() > deadline:
            raise SeedError(f"OGX not healthy after {timeout_seconds}s")
        logger.info("waiting for OGX health ...")
        time.sleep(5)


def _completed_filenames(store_files: list[dict]) -> set[str]:
    """Filenames already ingested under the current chunking strategy.

    Only ``completed`` attachments stamped with ``ATTACH_CHUNKING_ID``
    count: a ``failed`` entry, one from a pre-attributes seed run, or
    one attached under an older strategy (whose stored chunks the
    server re-chunked) is re-uploaded and re-attached.
    """
    return {
        file_object["attributes"]["filename"]
        for file_object in store_files
        if file_object.get("status") == FILE_COMPLETED
        and file_object.get("attributes", {}).get("filename")
        and file_object["attributes"].get("chunking") == ATTACH_CHUNKING_ID
    }


def _find_or_create_store(
    ogx: OgxClient,
    name: str,
    *,
    embedding_model: str | None = None,
    embedding_dimension: int | None = None,
) -> str:
    if embedding_model is None:
        embedding_model = os.environ.get("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)
    if embedding_dimension is None:
        embedding_dimension = _embedding_dimension()
    for store in ogx.list_vector_stores():
        if store.get("name") == name:
            _check_store_embedding(store, name, embedding_model, embedding_dimension)
            logger.info("reusing vector store %s (%s)", name, store["id"])
            return store["id"]
    store = ogx.create_vector_store(
        name=name,
        provider_id=DEFAULT_PROVIDER_ID,
        embedding_model=embedding_model,
        embedding_dimension=embedding_dimension,
    )
    logger.info(
        "created vector store %s (%s) with embedding model %s (dim %d)",
        name,
        store["id"],
        embedding_model,
        embedding_dimension,
    )
    return store["id"]


def _embedding_dimension() -> int:
    """EMBEDDING_DIMENSION from env, failing with an error that names it.

    A bare ``int()`` ValueError names neither the offending env var nor
    the remediation.
    """
    raw_dimension = os.environ.get("EMBEDDING_DIMENSION", str(EMBEDDING_DIMENSION))
    try:
        return int(raw_dimension)
    except ValueError as error:
        raise SeedError(f"EMBEDDING_DIMENSION env is not an integer: {raw_dimension!r}") from error


def _check_store_embedding(
    store: dict, name: str, requested_model: str, requested_dimension: int
) -> None:
    """Refuse store reuse when the requested embedding differs from the store's.

    An existing store's embeddings cannot be re-dimensioned: overriding
    ``embedding.*`` on an existing deployment changes the OGX run-config's
    ``default_embedding_model`` (query side) but not the store's embedding
    (data side), and retrieval would silently diverge. The store listing
    omits the embedding fields only if OGX stops returning them; then
    there is nothing to compare — reuse proceeds, with a warning so the
    skipped check is visible in the seed-job logs.
    """
    mismatches = []
    existing_model = store.get("embedding_model")
    existing_dimension = store.get("embedding_dimension")
    if existing_model is None and existing_dimension is None:
        logger.warning(
            "store %s listing omitted embedding fields; skipping embedding consistency check",
            name,
        )
    if existing_model is not None and existing_model != requested_model:
        mismatches.append(f"model {existing_model!r} vs requested {requested_model!r}")
    if existing_dimension is not None and existing_dimension != requested_dimension:
        mismatches.append(f"dimension {existing_dimension} vs requested {requested_dimension}")
    if not mismatches:
        return
    raise SeedError(
        f"vector store {name!r} ({store['id']}) was created with embedding "
        f"{'; '.join(mismatches)}, so reusing it would leave the store's "
        f"embeddings on the old model while queries embed with the new one. "
        f"An existing store cannot be re-embedded: set bff.ogxVectorStoreName "
        f"to a fresh name (this job creates and fills the new store; the old "
        f"one can be deleted once the new store verifies) or restore the "
        f"previous embedding.* values"
    )


def _list_prefix_keys(client, bucket: str, prefix: str):
    """Every key under ``prefix``, following list_objects_v2 pagination.

    A single call caps at 1000 keys; without the continuation token a
    larger corpus would be silently truncated.
    """
    token: str | None = None
    while True:
        request: dict = {"Bucket": bucket, "Prefix": prefix}
        if token is not None:
            request["ContinuationToken"] = token
        response = client.list_objects_v2(**request)
        for item in response.get("Contents", []):
            yield item["Key"]
        token = response.get("NextContinuationToken")
        if not token:
            return


def _ingest_sources(client, bucket: str) -> dict[str, str]:
    """Ingestable documents across the corpus prefixes.

    Returns relative filename -> S3 key. Only ``INGESTED_EXTENSIONS``
    files are ingestable; a document appearing under more than one
    prefix with the same relative name is an error — the OGX chunk
    identity is the relative name, so the prefixes would silently
    supersede each other's chunks. Each prefix is also checked on its
    own: a prefix holding objects but none ingestable is an error,
    because the demo ``corpus/`` prefix always carries runbooks —
    without the per-prefix check, unsupported objects an operator put
    under ``documents/`` would be silently masked by the demo corpus.
    """
    sources: dict[str, str] = {}
    for prefix in INGEST_S3_PREFIXES:
        listed = 0
        ingestable = 0
        for key in _list_prefix_keys(client, bucket, f"{prefix}/"):
            listed += 1
            if not key.lower().endswith(INGESTED_EXTENSIONS):
                logger.warning("skip (unsupported extension): s3://%s/%s", bucket, key)
                continue
            ingestable += 1
            relative = key.removeprefix(f"{prefix}/")
            if relative in sources:
                raise SeedError(
                    f"s3://{bucket}/{sources[relative]} and s3://{bucket}/{key} "
                    f"map to the same document name {relative!r}: rename one of them"
                )
            sources[relative] = key
        if listed and not ingestable:
            raise SeedError(
                f"found {listed} object(s) under s3://{bucket}/{prefix}/ but none have a "
                f"supported extension (supported: {', '.join(INGESTED_EXTENSIONS)})"
            )
    return dict(sorted(sources.items()))


def _seed_chunks(
    source_filename: str,
    chunk_texts: list[str],
    ogx: OgxClient,
    store_id: str,
    attached: set[str],
) -> dict[str, str]:
    """Upload + attach every chunk of one source; returns name -> status."""
    results: dict[str, str] = {}
    for index, chunk_text in enumerate(chunk_texts):
        name = chunk_filename(source_filename, index, chunk_digest(chunk_text))
        if name in attached:
            logger.info("skip (already attached): %s", name)
            results[name] = FILE_COMPLETED
            continue
        results[name] = _seed_chunk(name, chunk_text, source_filename, ogx, store_id)
    return results


def _seed_chunk(
    chunk_name: str, chunk_text: str, source_filename: str, ogx: OgxClient, store_id: str
) -> str:
    logger.info("uploading %s (%d chars) to OGX", chunk_name, len(chunk_text))
    file_id = ogx.upload_file(chunk_name, chunk_text.encode("utf-8"))
    ogx.attach_file(
        store_id,
        file_id,
        attributes={
            "filename": chunk_name,
            "source": source_filename,
            "chunking": ATTACH_CHUNKING_ID,
        },
        chunking_strategy=ATTACH_CHUNKING_STRATEGY,
    )
    return _wait_for_file(ogx, store_id, file_id, chunk_name)


def _delete_superseded(
    ogx: OgxClient,
    store_id: str,
    source_filename: str,
    current_names: set[str],
    store_files: list[dict],
) -> None:
    """Delete completed attachments of this source that this run replaced.

    Three cases: a chunk whose content changed (its digest-qualified
    name is no longer current), legacy whole-document files from the
    pre-chunking seeding path (``attributes.filename`` equals the source
    name), and an attachment of a current chunk stamped with an older or
    missing chunking strategy — re-ingested this run under the current
    one, so its server-side re-chunked copy must not stay behind. Best
    effort: a failed delete logs a warning and seeding continues — one
    stale embedding degrades recall, it does not break the store.
    """
    if not current_names:
        # Defense in depth: an empty current set would delete every
        # completed attachment of this source. The zero-chunk SeedError
        # in seed_corpus makes this unreachable today; the guard keeps a
        # future relaxation of that check from wiping a seeded store.
        logger.warning(
            "no current chunks for %s; keeping its existing attachments", source_filename
        )
        return
    for file_object in store_files:
        if file_object.get("status") != FILE_COMPLETED:
            continue
        attributes = file_object.get("attributes", {})
        name = attributes.get("filename")
        from_this_source = attributes.get("source") == source_filename or name == source_filename
        stale_chunking = attributes.get("chunking") != ATTACH_CHUNKING_ID
        if not from_this_source or (name in current_names and not stale_chunking):
            continue
        try:
            # Listed file objects carry the id as "id" (OpenAI vector-store
            # schema), not "file_id" (attach request bodies only).
            ogx.delete_store_file(store_id, file_object["id"])
            logger.info("deleted superseded attachment %s", name)
        except (KeyError, OgxError) as error:
            # Best effort by contract: must not fail the whole seed run.
            logger.warning("could not delete superseded attachment %s: %s", name, error)


def _write_ft_dataset(client, bucket: str, rows: list[dict]) -> None:
    if not rows:
        raise SeedError(
            f"refusing to overwrite s3://{bucket}/{FT_DATASET_S3_KEY} with an empty dataset"
        )
    logger.info("writing %d FT dataset rows to s3://%s/%s", len(rows), bucket, FT_DATASET_S3_KEY)
    client.put_object(Bucket=bucket, Key=FT_DATASET_S3_KEY, Body=ft_dataset_jsonl(rows))


def _wait_for_file(ogx: OgxClient, store_id: str, file_id: str, filename: str) -> str:
    deadline = time.monotonic() + DEFAULT_WAIT_TIMEOUT_SECONDS
    while True:
        status = ogx.store_file_status(store_id, file_id)
        if status in (FILE_COMPLETED, FILE_FAILED):
            if status == FILE_FAILED:
                raise SeedError(f"OGX failed to ingest {filename} (file {file_id})")
            return status
        if time.monotonic() > deadline:
            raise SeedError(f"timed out waiting for {filename} (file {file_id})")
        time.sleep(POLL_INTERVAL_SECONDS)
