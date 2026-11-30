"""S4 (S3-compatible) settings for the trainer.

Same env contract as ``packages/bootstrap`` ``bootstrap.s4`` (the chart's
``noka.s4Env`` helper feeds both), kept local so the trainer image does
not depend on the bootstrap package.
"""

import os
from dataclasses import dataclass

import boto3
import botocore.client

S3_SCHEME = "s3://"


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
            bucket=os.environ.get("S4_BUCKET", ""),
            secure=os.environ.get("S4_SECURE", "true").lower() == "true",
        )

    def configured(self) -> bool:
        """True when enough env was set to talk to S4 at all."""
        return bool(self.endpoint and self.access_key and self.secret_key and self.bucket)


def s4_client(settings: S4Settings):
    return boto3.client(
        "s3",
        endpoint_url=settings.endpoint or None,
        aws_access_key_id=settings.access_key,
        aws_secret_access_key=settings.secret_key,
        verify=settings.secure,
        config=botocore.client.Config(signature_version="s3v4"),
    )


def parse_s3_uri(uri: str) -> tuple[str, str]:
    rest = uri[len(S3_SCHEME) :]
    bucket, _, key = rest.partition("/")
    if not uri.startswith(S3_SCHEME) or not bucket or not key:
        raise ValueError(f"expected s3://bucket/key, got {uri}")
    return bucket, key
