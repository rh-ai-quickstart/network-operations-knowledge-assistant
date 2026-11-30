"""Upload markdown document trees to S4 (idempotent).

Only files whose content changed are re-uploaded — the S3 ETag is compared
against the local MD5 before each put.
"""

import logging
from pathlib import Path

from bootstrap.s4 import (
    CORPUS_S3_PREFIX,
    S4Settings,
    ensure_bucket,
    file_md5_etag,
    remote_etag,
    s4_client,
)

logger = logging.getLogger(__name__)

DEFAULT_CORPUS_DIR = "corpus/runbooks"
RUNBOOK_GLOB = "*.md"


def corpus_files(corpus_dir: str | Path) -> list[Path]:
    """All markdown files under the tree, including domain subdirectories.

    Serves both ``upload-corpus`` (demo runbooks) and ``upload-documents``
    (proprietary document trees).
    """
    root = Path(corpus_dir)
    if not root.is_dir():
        # rglob on a missing directory silently yields nothing; an operator
        # pointing upload-documents at a typo'd path must not see success.
        raise FileNotFoundError(f"corpus directory does not exist: {root}")
    return sorted(path for path in root.rglob(RUNBOOK_GLOB) if path.is_file())


def upload_corpus(
    settings: S4Settings | None = None,
    corpus_dir: str | Path | None = None,
    client=None,
    prefix: str = CORPUS_S3_PREFIX,
) -> dict[str, str]:
    """Upload changed documents under ``prefix``; returns local path -> S3 key."""
    settings = settings or S4Settings.from_env()
    corpus_dir = Path(corpus_dir or DEFAULT_CORPUS_DIR)
    client = client or s4_client(settings)
    ensure_bucket(client, settings.bucket)

    uploaded: dict[str, str] = {}
    files = corpus_files(corpus_dir)
    if not files:
        # A tree with no markdown (e.g. operator PDFs) must not read as a
        # successful no-op upload: nothing would ever reach RAG.
        raise FileNotFoundError(f"no markdown files under {corpus_dir} (supported extensions: .md)")
    for path in files:
        key = f"{prefix}/{path.relative_to(corpus_dir).as_posix()}"
        etag = remote_etag(client, settings.bucket, key)
        if etag is not None and etag == file_md5_etag(path):
            logger.info("skip (unchanged): %s", key)
        else:
            logger.info("uploading %s -> s3://%s/%s", path, settings.bucket, key)
            client.upload_file(str(path), settings.bucket, key)
        uploaded[str(path)] = key
    return uploaded
