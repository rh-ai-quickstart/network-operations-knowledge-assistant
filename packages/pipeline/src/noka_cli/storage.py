"""Use the namespace S4 service for corpus and promotion data."""

import base64
import hashlib
import json
from contextlib import contextmanager
from pathlib import Path

from common.corpus_formats import INGESTED_EXTENSIONS
from common.s4 import (
    CORPUS_S3_PREFIX,
    DOCUMENTS_S3_PREFIX,
    MISSING_OBJECT_ERROR_CODES,
    S4Settings,
    file_md5_etag,
    parse_s3_uri,
    remote_etag,
    s4_client,
)

from .cluster import Cluster, UpError

S4_PORT = 7480
SEED_DATASET_KEY = "sdg/ft_dataset.jsonl"
EVALUATION_PREFIX = "w04-eval-corpus"
DATASET_SNAPSHOT_PREFIX = "w04-training-datasets"
COMPLETE_MARKER = "_complete"


@contextmanager
def open_storage(cluster: Cluster, bucket: str):
    credentials = cluster.get("secret", "s4-credentials").get("data", {})
    key = secret_value(credentials, "AWS_ACCESS_KEY_ID")
    secret = secret_value(credentials, "AWS_SECRET_ACCESS_KEY")
    if not key or not secret:
        raise UpError("S4 Secret is missing AWS_ACCESS_KEY_ID or AWS_SECRET_ACCESS_KEY.")
    with cluster.forward("service/s4", S4_PORT) as endpoint:
        yield Storage(s4_client(S4Settings(endpoint, key, secret, bucket, False)), bucket)


def secret_value(credentials: dict, key: str) -> str:
    return base64.b64decode(credentials.get(key, "")).decode()


class Storage:
    def __init__(self, client, bucket: str):
        self.client = client
        self.bucket = bucket

    def has(self, key: str) -> bool:
        return remote_etag(self.client, self.bucket, key) is not None

    def read(self, key: str) -> bytes | None:
        try:
            response = self.client.get_object(Bucket=self.bucket, Key=key)
        except self.client.exceptions.ClientError as error:
            if error.response["Error"]["Code"] in MISSING_OBJECT_ERROR_CODES:
                return None
            raise UpError(f"S4 read failed for {key}.") from error
        with response["Body"] as body:
            return body.read()

    def write(self, key: str, content) -> None:
        self.client.put_object(Bucket=self.bucket, Key=key, Body=content)

    def keys(self, prefix: str):
        pages = self.client.get_paginator("list_objects_v2").paginate(
            Bucket=self.bucket, Prefix=prefix
        )
        for page in pages:
            yield from (entry["Key"] for entry in page.get("Contents", ()))

    def check_checkpoint(self, uri: str, model: str, *, raw_prefix: str = "") -> str:
        bucket, key = parse_s3_uri(uri)
        prefix = raw_prefix or f"models/{model}/osft/"
        name = key.removeprefix(prefix).rstrip("/")
        if bucket != self.bucket or not key.startswith(prefix) or not name or "/" in name:
            raise UpError(f"Checkpoint must be in s3://{self.bucket}/{prefix}<checkpoint>.")
        if not self.has(f"{prefix}{name}/{COMPLETE_MARKER}"):
            raise UpError("Checkpoint is missing its S4 completion marker.")
        return name

    def upload_corpus(self, root: Path) -> None:
        for path in local_documents(root):
            key = f"{DOCUMENTS_S3_PREFIX}/{path.relative_to(root).as_posix()}"
            if remote_etag(self.client, self.bucket, key) != file_md5_etag(path):
                with path.open("rb") as content:
                    self.write(key, content)

    def freeze_dataset(self, key: str) -> str:
        content = self.read(key)
        if content is None:
            raise UpError("The configured prebuilt S4 dataset does not exist.")
        sha = hashlib.sha256(content).hexdigest()
        snapshot = f"{DATASET_SNAPSHOT_PREFIX}/{sha}.jsonl"
        self._write_snapshot(snapshot, content)
        return snapshot

    def _write_snapshot(self, key: str, content: bytes) -> None:
        try:
            self.client.put_object(Bucket=self.bucket, Key=key, Body=content, IfNoneMatch="*")
        except self.client.exceptions.ClientError as error:
            if error.response["Error"]["Code"] not in {"412", "PreconditionFailed"}:
                raise
            if self.read(key) != content:
                raise UpError(f"S4 snapshot contains unexpected bytes: {key}.") from error

    def corpus_manifest(self) -> tuple[str, str]:
        documents = []
        for prefix in (CORPUS_S3_PREFIX, DOCUMENTS_S3_PREFIX):
            for key in sorted(self.keys(f"{prefix}/")):
                if Path(key).suffix.lower() in INGESTED_EXTENSIONS:
                    documents.append(self._freeze_document(key))
        if not documents:
            raise UpError("No S4 corpus documents were available to freeze for W-03.")
        manifest = json.dumps(
            {"schema_version": 1, "documents": documents}, sort_keys=True
        ).encode()
        sha = hashlib.sha256(manifest).hexdigest()
        key = f"{EVALUATION_PREFIX}/manifests/{sha}.json"
        self._write_snapshot(key, manifest)
        return f"s3://{self.bucket}/{key}", sha

    def _freeze_document(self, key: str) -> dict:
        content = self.read(key)
        if content is None:
            raise UpError(f"Corpus document changed while freezing evaluation: {key}.")
        sha = hashlib.sha256(content).hexdigest()
        snapshot = f"{EVALUATION_PREFIX}/objects/{sha}/{Path(key).name}"
        self._write_snapshot(snapshot, content)
        return {"uri": f"s3://{self.bucket}/{snapshot}", "path": key, "sha256": sha}


def local_documents(root: Path) -> list[Path]:
    return sorted(
        path
        for path in root.rglob("*")
        if path.is_file() and not path.is_symlink() and path.suffix.lower() in INGESTED_EXTENSIONS
    )


def corpus_digest(root: Path | None) -> dict[str, str]:
    if root is None:
        return {}
    return {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in local_documents(root)
    }
