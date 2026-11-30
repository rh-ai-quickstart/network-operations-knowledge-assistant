"""S4 (S3-compatible) storage client and settings."""

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path

import boto3
import botocore.client

DEFAULT_BUCKET = "network-operations-knowledge-assistant"
# S3 key prefix shared by the corpus uploader (write side) and the
# OGX seeder (read side).
CORPUS_S3_PREFIX = "corpus"
# S3 key prefix for proprietary operator documents: same ingestion
# (seed job) as the demo corpus, but populated by the operator instead
# of the bootstrap job.
DOCUMENTS_S3_PREFIX = "documents"
READ_CHUNK_BYTES = 1024 * 1024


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


def remote_etag(client, bucket: str, key: str) -> str | None:
    """Remote object ETag, or None when the object does not exist."""
    try:
        head = client.head_object(Bucket=bucket, Key=key)
    except client.exceptions.ClientError:
        return None
    return head.get("ETag")


@dataclass(frozen=True)
class S4Settings:
    endpoint: str
    access_key: str
    secret_key: str
    bucket: str
    secure: bool

    @classmethod
    def from_env(cls) -> "S4Settings":
        return cls(
            endpoint=os.environ.get("S4_ENDPOINT", ""),
            access_key=os.environ.get("S4_ACCESS_KEY", ""),
            secret_key=os.environ.get("S4_SECRET_KEY", ""),
            bucket=os.environ.get("S4_BUCKET", DEFAULT_BUCKET),
            secure=os.environ.get("S4_SECURE", "true").lower() == "true",
        )


def s4_client(settings: S4Settings):
    """Build a boto3 S3 client against the S4 endpoint."""
    return boto3.client(
        "s3",
        endpoint_url=settings.endpoint or None,
        aws_access_key_id=settings.access_key,
        aws_secret_access_key=settings.secret_key,
        verify=settings.secure,
        config=botocore.client.Config(signature_version="s3v4"),
    )


def ensure_bucket(client, bucket: str) -> None:
    """Create the bucket when it does not exist yet (idempotent)."""
    try:
        client.head_bucket(Bucket=bucket)
    except client.exceptions.ClientError:
        client.create_bucket(Bucket=bucket)
