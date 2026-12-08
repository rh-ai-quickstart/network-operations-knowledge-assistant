"""S4 (S3-compatible) storage client and settings.

Single canonical client for every package: the bootstrap jobs (corpus
upload, artifact fetch, checkpoint staging) and the OSFT trainer
(checkpoint store) share it. The chart's ``noka.s4Env`` helper feeds
both the same env contract (``S4_ENDPOINT`` / ``S4_ACCESS_KEY`` /
``S4_SECRET_KEY`` / ``S4_BUCKET`` / ``S4_SECURE``); ``S4_CA_FILE``
optionally names a CA bundle for internally-signed HTTPS gateways.
"""

import hashlib
import os
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from uuid import UUID

import boto3
import botocore.client

# In-cluster S4 service endpoint — the chart's ``noka.s4Env`` default and
# the BFF status probe's default health URL.
DEFAULT_S4_ENDPOINT = "http://s4:7480"
DEFAULT_BUCKET = "network-operations-knowledge-assistant"
# S3 key prefix shared by the corpus uploader (write) and the OGX
# seeder (read).
CORPUS_S3_PREFIX = "corpus"
# Proprietary operator documents: same seed-job ingestion as the demo
# corpus, but populated by the operator instead of the bootstrap job.
DOCUMENTS_S3_PREFIX = "documents"
READ_CHUNK_BYTES = 1024 * 1024
# Boto3's legacy default retries only twice with no backoff for 5xx and
# connection errors, which turns a briefly unhealthy gateway (observed as
# ``UnknownError ... CreateMultipartUpload`` during checkpoint promotion)
# into a failed pipeline stage. Standard mode adds exponential backoff.
S3_RETRY_MODE = "standard"
S3_TOTAL_MAX_ATTEMPTS = 5
S3_SCHEME = "s3://"
# CA bundle for HTTPS S4 endpoints signed by an internal cluster CA
# (mirrors MLFLOW_CA_FILE in common.mlflow: per-client, never
# SSL_CERT_FILE, which would replace the process-wide CA bundle).
S4_CA_FILE_ENV = "S4_CA_FILE"
PIPELINE_RECEIPT_PREFIX_ENV = "NOKA_W04_RECEIPTS_PREFIX"
PIPELINE_RECEIPT_PREFIX = "pipeline-receipts"


def bytes_md5_etag(content: bytes) -> str:
    """MD5 of in-memory content, quoted like an S3 ETag (content comparison only)."""
    digest = hashlib.md5(content)  # noqa: S324 - ETag comparison, not security
    return f'"{digest.hexdigest()}"'


def file_md5_etag(path: Path) -> str:
    """MD5 of a file, quoted like an S3 ETag (content comparison only)."""
    digest = hashlib.md5()  # noqa: S324 - ETag comparison, not security
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(READ_CHUNK_BYTES), b""):
            digest.update(chunk)
    return f'"{digest.hexdigest()}"'


# head_object error codes that mean "the object is not there"; anything
# else (403 AccessDenied, 5xx, ...) is a real failure and must surface
# rather than read as a deleted object.
MISSING_OBJECT_ERROR_CODES = ("404", "NoSuchKey", "NotFound")


def remote_etag(client, bucket: str, key: str) -> str | None:
    """Remote object ETag, or None when the object does not exist.

    Only not-found codes map to None; other ClientError responses
    propagate so a permission or service failure is not misread as a
    missing object (which would trigger redundant re-staging).
    """
    try:
        head = client.head_object(Bucket=bucket, Key=key)
    except client.exceptions.ClientError as error:
        code = error.response.get("Error", {}).get("Code", "")
        if code not in MISSING_OBJECT_ERROR_CODES:
            raise
        return None
    return head.get("ETag")


def parse_s3_uri(uri: str) -> tuple[str, str]:
    rest = uri[len(S3_SCHEME) :]
    bucket, _, key = rest.partition("/")
    if not uri.startswith(S3_SCHEME) or not bucket or not key:
        raise ValueError(f"expected s3://bucket/key, got {uri}")
    return bucket, key


@dataclass(frozen=True)
class S4Settings:
    endpoint: str
    access_key: str
    secret_key: str
    bucket: str
    secure: bool

    @classmethod
    def from_env(cls, default_bucket: str = DEFAULT_BUCKET) -> "S4Settings":
        """Settings from the S4_* env contract.

        ``default_bucket`` is the bucket when S4_BUCKET is unset: the
        bootstrap jobs pass the quickstart's DEFAULT_BUCKET; the trainer
        passes "" so an unset S4_BUCKET reads as unconfigured (its
        checkpoint store is optional and must not fall back to a
        guessed bucket).
        """
        return cls(
            endpoint=os.environ.get("S4_ENDPOINT", ""),
            access_key=os.environ.get("S4_ACCESS_KEY", ""),
            secret_key=os.environ.get("S4_SECRET_KEY", ""),
            bucket=os.environ.get("S4_BUCKET", default_bucket),
            secure=os.environ.get("S4_SECURE", "true").lower() == "true",
        )

    def configured(self) -> bool:
        """True when enough env was set to talk to S4 at all."""
        return bool(self.endpoint and self.access_key and self.secret_key and self.bucket)


def s4_client(settings: S4Settings):
    """Build a boto3 S3 client against the S4 endpoint.

    ``S4_CA_FILE`` (optional) names a CA bundle for HTTPS endpoints
    signed by an internal cluster CA; without it boto3 cannot verify
    the S4 gateway's certificate.
    """
    ca_file = os.environ.get(S4_CA_FILE_ENV, "")
    return boto3.client(
        "s3",
        endpoint_url=settings.endpoint or None,
        aws_access_key_id=settings.access_key,
        aws_secret_access_key=settings.secret_key,
        verify=ca_file if settings.secure and ca_file else settings.secure,
        config=botocore.client.Config(
            signature_version="s3v4",
            retries={"mode": S3_RETRY_MODE, "total_max_attempts": S3_TOTAL_MAX_ATTEMPTS},
        ),
    )


def ensure_bucket(client, bucket: str) -> None:
    """Create the bucket when it does not exist yet (idempotent)."""
    try:
        client.head_bucket(Bucket=bucket)
    except client.exceptions.ClientError:
        client.create_bucket(Bucket=bucket)


def mirror_pipeline_receipt(
    run_id: str,
    filename: str,
    payload: bytes,
    *,
    client=None,
    settings: S4Settings | None = None,
) -> None:
    """Publish exact artifact bytes for the operator using an immutable run key."""
    prefix = os.environ.get(PIPELINE_RECEIPT_PREFIX_ENV)
    if not prefix:
        return
    if str(UUID(run_id)) != run_id:
        raise ValueError("pipeline receipt requires a canonical run ID")
    settings = settings if settings is not None else S4Settings.from_env()
    client = client if client is not None else s4_client(settings)
    key = f"{prefix}/{run_id}/{filename}"
    try:
        client.put_object(Bucket=settings.bucket, Key=key, Body=payload, IfNoneMatch="*")
    except client.exceptions.ClientError as error:
        if error.response.get("Error", {}).get("Code") not in {"412", "PreconditionFailed"}:
            raise
        with closing(client.get_object(Bucket=settings.bucket, Key=key)["Body"]) as existing:
            if existing.read() != payload:
                raise ValueError(
                    "existing pipeline receipt differs from the retried artifact"
                ) from None
