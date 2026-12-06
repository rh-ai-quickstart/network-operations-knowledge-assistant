"""Fetch GSMA telecom-standards subsets from HuggingFace into S4.

POC input sources (step-1 table): GSMA/3GPP, GSMA/etsi, GSMA/oran,
GSMA/itu, GSMA/Telco-Common-Corpus. The first four are raw-file
mirrors that publish a markdown twin per document
(``marked/**/raw.md``) and a ``manifest.jsonl`` listing what parsed
successfully — the 3GPP mirror ships no manifest, so its raw.md paths
are enumerated from the repo tree under one release. Telco-Common-
Corpus is a parquet dataset served page-wise through the public
datasets-server rows API.

Every fetched document is stored under ``corpus/<source>/<doc-id>.md``
so the seed job's single Docling parse picks it up with domain
``<source>``. Uploads are idempotent: the remote S3 ETag is compared
against the content MD5 before each put.
"""

import json
import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path

import requests
from huggingface_hub import HfApi, hf_hub_download

from bootstrap.s4 import (
    CORPUS_S3_PREFIX,
    S4Settings,
    bytes_md5_etag,
    ensure_bucket,
    remote_etag,
    s4_client,
)

logger = logging.getLogger(__name__)

DEFAULT_SOURCES = "3gpp,etsi,oran,itu,tcc"
DEFAULT_PER_SOURCE = 5
# Newest 3GPP release with full markdown coverage (mirror spans Rel-8..Rel-20).
DEFAULT_3GPP_RELEASE = "Rel-19"
RAW_MD_FILENAME = "raw.md"
PARSE_STATUS_OK = "OK"
TCC_SOURCE = "tcc"
TCC_DATASET_ID = "GSMA/Telco-Common-Corpus"
TCC_CONFIG = "default"
TCC_SPLIT = "train"
ROWS_API_URL = "https://datasets-server.huggingface.co/rows"
ROWS_PAGE_SIZE = 100
REQUEST_TIMEOUT_SECONDS = 60
# The rows API rate-limits bursts (harder when unauthenticated); retry
# HTTP 429 with exponential backoff (1, 2, 4, ... seconds) before
# giving up, so a seed job paging a dataset survives a throttle window.
HTTP_TOO_MANY_REQUESTS = 429
ROWS_MAX_ATTEMPTS = 6
ROWS_BACKOFF_BASE_SECONDS = 1.0
# Doc ids are a single S3-key segment under corpus/<source>/; the full
# mirror directory path below the root is joined with this separator.
DOC_ID_PATH_SEPARATOR = "__"


class GsmaFetchError(Exception):
    """A GSMA source could not be fetched (unknown source, bad response)."""


@dataclass(frozen=True)
class MirrorSource:
    """One raw.md standards mirror on HuggingFace."""

    dataset_id: str
    # None -> raw.md paths are enumerated from the repo tree (3GPP has
    # no manifest).
    manifest_key: str | None
    path_prefix: str = "marked/"


def mirror_sources() -> dict[str, MirrorSource]:
    """The raw.md mirror sources, keyed by corpus source name."""
    release = os.environ.get("GSMA_3GPP_RELEASE", DEFAULT_3GPP_RELEASE)
    return {
        "3gpp": MirrorSource("GSMA/3GPP", manifest_key=None, path_prefix=f"marked/{release}/"),
        "etsi": MirrorSource("GSMA/etsi", manifest_key="manifest.jsonl"),
        "oran": MirrorSource("GSMA/oran", manifest_key="manifest.jsonl"),
        "itu": MirrorSource("GSMA/itu", manifest_key="manifest.jsonl"),
    }


class HfHubReader:
    """huggingface_hub-backed reads from the GSMA dataset mirrors."""

    def __init__(self, api: HfApi | None = None) -> None:
        self._api = api or HfApi()

    def file_bytes(self, dataset_id: str, filename: str) -> bytes:
        """Contents of one file in a dataset repo (HF hub cache-backed)."""
        path = hf_hub_download(repo_id=dataset_id, repo_type="dataset", filename=filename)
        return Path(path).read_bytes()

    def raw_md_paths(self, dataset_id: str, path_prefix: str, limit: int) -> list[str]:
        """First ``limit`` raw.md paths under ``path_prefix``, in repo order."""
        paths: list[str] = []
        entries = self._api.list_repo_tree(
            dataset_id, repo_type="dataset", path_in_repo=path_prefix, recursive=True
        )
        for entry in entries:
            if not getattr(entry, "path", "").endswith(f"/{RAW_MD_FILENAME}"):
                continue
            if len(paths) >= limit:
                break
            paths.append(entry.path)
        return paths


def parse_manifest(manifest: bytes) -> list[str]:
    """Sorted marked_path list of successfully-parsed raw.md documents."""
    paths: list[str] = []
    for line in manifest.decode("utf-8").splitlines():
        if not line.strip():
            continue
        entry = json.loads(line)
        if entry.get("parse_status") != PARSE_STATUS_OK:
            continue
        path = entry.get("marked_path", "")
        if path.endswith(f"/{RAW_MD_FILENAME}"):
            paths.append(path)
    return sorted(paths)


def sanitize_doc_id(document_id: str) -> str:
    """Doc ids are a single S3-key segment under ``corpus/<source>/``.

    A ``/`` would nest the object and break the flat
    ``<source>/<doc-id>.md`` corpus layout. Identifiers that still
    collide after sanitization (``a/b`` vs ``a_b``) are rejected by the
    duplicate guard in ``_store_documents``.
    """
    return document_id.replace("/", "_")


def doc_id(marked_path: str) -> str:
    """Path-aware document id from a marked path.

    ``marked/EN/en_x/raw.md`` -> ``EN__en_x``: the whole directory path
    below the mirror root, not just the leaf, so documents sharing a
    leaf folder name no longer collide — the leaf-only id made
    ``marked/EN/en_x`` and ``marked/FR/en_x`` the same document, and
    the second silently overwrote the first.
    """
    parts = Path(marked_path).parts
    if len(parts) < 3 or parts[-1] != RAW_MD_FILENAME:
        raise GsmaFetchError(
            f"marked path {marked_path!r} is not <mirror-root>/<dir>/{RAW_MD_FILENAME}"
        )
    return DOC_ID_PATH_SEPARATOR.join(parts[1:-1])


def _auth_headers(token: str | None) -> dict[str, str] | None:
    """Bearer headers for the datasets-server API; None when unauthenticated."""
    if not token:
        return None
    return {"Authorization": f"Bearer {token}"}


def _rows_get(session, params: dict, headers: dict | None, sleep):
    """One rows-API GET, retrying HTTP 429 with exponential backoff."""
    for attempt in range(1, ROWS_MAX_ATTEMPTS + 1):
        response = session.get(
            ROWS_API_URL,
            params=params,
            headers=headers,
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
        if response.status_code != HTTP_TOO_MANY_REQUESTS:
            return response
        if attempt == ROWS_MAX_ATTEMPTS:
            break
        delay = ROWS_BACKOFF_BASE_SECONDS * 2 ** (attempt - 1)
        logger.warning(
            "datasets-server rows API rate-limited (429) for %s; retry %d of %d in %.1fs",
            TCC_DATASET_ID,
            attempt,
            ROWS_MAX_ATTEMPTS - 1,
            delay,
        )
        sleep(delay)
    raise GsmaFetchError(
        f"datasets-server rows API kept returning 429 for {TCC_DATASET_ID} "
        f"after {ROWS_MAX_ATTEMPTS} attempts"
    )


def tcc_rows(
    limit: int,
    session=None,
    token: str | None = None,
    sleep=time.sleep,
) -> list[dict]:
    """Up to ``limit`` Telco-Common-Corpus rows from the datasets-server API.

    Sends an authenticated request when ``token`` (or, by default, the
    ``HF_TOKEN`` environment variable) is set — authenticated requests
    get a higher rate-limit budget on the datasets server.
    """
    if token is None:
        token = os.environ.get("HF_TOKEN") or None
    session = session or requests
    headers = _auth_headers(token)
    rows: list[dict] = []
    offset = 0
    while len(rows) < limit:
        response = _rows_get(
            session,
            {
                "dataset": TCC_DATASET_ID,
                "config": TCC_CONFIG,
                "split": TCC_SPLIT,
                "offset": offset,
                "length": ROWS_PAGE_SIZE,
            },
            headers,
            sleep,
        )
        if response.status_code != 200:
            raise GsmaFetchError(
                f"datasets-server rows API returned {response.status_code} for {TCC_DATASET_ID}"
            )
        try:
            payload = response.json()
        except requests.JSONDecodeError as error:
            # A proxy error page served with HTTP 200 must not read as
            # end-of-data.
            raise GsmaFetchError(
                f"datasets-server rows API returned non-JSON for {TCC_DATASET_ID}: {error}"
            ) from error
        if "rows" not in payload:
            # A malformed 200 must not read as end-of-data.
            raise GsmaFetchError(
                f"datasets-server rows API returned a malformed payload for {TCC_DATASET_ID}"
            )
        try:
            page = [item["row"] for item in payload["rows"]]
        except KeyError as error:
            raise GsmaFetchError(
                f"datasets-server rows API items for {TCC_DATASET_ID} are missing {error} "
                "(dataset schema drift?)"
            ) from error
        if not page:
            break
        rows.extend(page[: limit - len(rows)])
        # Advance by rows actually returned: a short page (response-size
        # cap) would otherwise skip the unreturned rows.
        offset += len(page)
    return rows[:limit]


def fetch_gsma(
    settings: S4Settings | None = None,
    sources: list[str] | None = None,
    per_source_limit: int | None = None,
    client=None,
    hf: HfHubReader | None = None,
    session=None,
) -> dict[str, str]:
    """Fetch a subset of each GSMA source into S4; returns source/doc-id -> S3 key.

    ``sources`` and ``per_source_limit`` default to the ``GSMA_SOURCES``
    and ``GSMA_PER_SOURCE`` environment variables (then to all sources,
    5 documents each).
    """
    settings = settings or S4Settings.from_env()
    requested = sources if sources is not None else _env_sources()
    if not requested:
        # An empty source list is a configuration error, not an
        # empty-but-successful fetch.
        raise GsmaFetchError("no GSMA sources requested (GSMA_SOURCES is empty)")
    if per_source_limit is not None:
        limit = per_source_limit
    else:
        raw_limit = os.environ.get("GSMA_PER_SOURCE", str(DEFAULT_PER_SOURCE))
        try:
            limit = int(raw_limit)
        except ValueError as error:
            # The chart pipes corpus.gsma.perSource through | quote, so a
            # blank or non-numeric value lands here directly.
            raise GsmaFetchError(
                f"GSMA_PER_SOURCE must be a non-negative integer, got {raw_limit!r}"
            ) from error
    if limit < 0:
        raise GsmaFetchError(f"per-source limit must be >= 0, got {limit}")
    client = client or s4_client(settings)
    hf = hf or HfHubReader()
    ensure_bucket(client, settings.bucket)

    mirrors = mirror_sources()
    fetched: dict[str, str] = {}
    for name in requested:
        if name == TCC_SOURCE:
            source_results = fetch_tcc(limit, client, settings.bucket, session=session)
        elif name in mirrors:
            source_results = fetch_mirror(name, mirrors[name], limit, hf, client, settings.bucket)
        else:
            known = sorted([*mirrors, TCC_SOURCE])
            raise GsmaFetchError(f"unknown GSMA source {name!r} (expected one of {known})")
        if limit > 0 and not source_results:
            # Zero stored docs while documents were requested is upstream
            # drift — must not exit 0 with a smaller corpus.
            raise GsmaFetchError(f"source {name!r} yielded 0 documents (expected up to {limit})")
        fetched.update(source_results)
    return fetched


def _env_sources() -> list[str]:
    raw = os.environ.get("GSMA_SOURCES", DEFAULT_SOURCES)
    return [name.strip() for name in raw.split(",") if name.strip()]


def fetch_mirror(
    name: str,
    source: MirrorSource,
    limit: int,
    hf: HfHubReader,
    client,
    bucket: str,
) -> dict[str, str]:
    """Fetch ``limit`` documents of one raw.md mirror into S4."""
    if source.manifest_key is not None:
        manifest = hf.file_bytes(source.dataset_id, source.manifest_key)
        paths = parse_manifest(manifest)[:limit]
    else:
        paths = hf.raw_md_paths(source.dataset_id, source.path_prefix, limit)
    logger.info("fetching %d %s documents from %s", len(paths), name, source.dataset_id)
    documents = [(doc_id(path), hf.file_bytes(source.dataset_id, path)) for path in paths]
    return _store_documents(client, bucket, name, documents)


def fetch_tcc(limit: int, client, bucket: str, session=None) -> dict[str, str]:
    """Fetch ``limit`` Telco-Common-Corpus documents into S4."""
    rows = tcc_rows(limit, session=session)
    logger.info("fetching %d Telco-Common-Corpus rows", len(rows))
    documents = []
    for row in rows:
        try:
            identifier = str(row["identifier"])
            text = str(row["text"])
        except KeyError as error:
            raise GsmaFetchError(
                f"Telco-Common-Corpus row is missing {error} (dataset schema drift?)"
            ) from error
        documents.append((sanitize_doc_id(identifier), text.encode("utf-8")))
    return _store_documents(client, bucket, TCC_SOURCE, documents)


def _store_documents(
    client, bucket: str, source: str, documents: list[tuple[str, bytes]]
) -> dict[str, str]:
    """Store documents under the corpus prefix; returns source/doc-id -> S3 key."""
    stored: dict[str, str] = {}
    for document_id, content in documents:
        if not content:
            logger.warning("document %s/%s is empty (parses to zero chunks)", source, document_id)
        if f"{source}/{document_id}" in stored:
            # Same-key documents would silently overwrite each other
            # (duplicate TCC identifiers, or identifiers that collide
            # after sanitization).
            raise GsmaFetchError(
                f"duplicate document id {document_id!r} in source {source!r}: "
                f"both would be stored as {CORPUS_S3_PREFIX}/{source}/{document_id}.md"
            )
        key = f"{CORPUS_S3_PREFIX}/{source}/{document_id}.md"
        if remote_etag(client, bucket, key) == bytes_md5_etag(content):
            logger.info("skip (unchanged): %s", key)
        else:
            logger.info("storing %s (%d bytes)", key, len(content))
            client.put_object(Bucket=bucket, Key=key, Body=content)
        stored[f"{source}/{document_id}"] = key
    return stored
