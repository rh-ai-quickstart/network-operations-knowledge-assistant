"""Read and verify the exact immutable checkpoint used for comparison."""

import argparse
import hashlib
import json
import sys
from contextlib import closing
from pathlib import Path
from uuid import UUID

from botocore.exceptions import BotoCoreError, ClientError
from common.checkpoint_manifest import MANIFEST_NAME, read_manifest
from common.s4 import S4Settings, s4_client

from bootstrap.checkpoint_sync import (
    CHECKPOINT_DOWNLOAD_CONFIG,
    COMPLETE_MARKER,
    _list_keys_bounded,
    parse_s3_uri,
)
from bootstrap.model_sync import ModelSyncError

TRAIN_METADATA = "train_metadata.json"
READ_CHUNK_SIZE = 4 * 1024 * 1024


def verified_manifest(
    client, uri: str, expected_digest: str | None = None, *, complete: bool = True
):
    bucket, prefix = parse_s3_uri(uri)
    keys = _list_keys_bounded(client, bucket, prefix)
    marker = f"{prefix}/{COMPLETE_MARKER}"
    if complete and marker not in keys:
        raise ModelSyncError(f"checkpoint is incomplete: {uri}")
    payload = _get_bytes(client, bucket, f"{prefix}/{MANIFEST_NAME}")
    digest = hashlib.sha256(payload).hexdigest()
    if expected_digest is not None and digest != expected_digest:
        raise ModelSyncError(f"checkpoint manifest digest mismatch: {uri}")
    files = read_manifest(payload)
    expected = {f"{prefix}/{name}" for name in (*files, MANIFEST_NAME)}
    if complete:
        expected.add(marker)
    if keys != expected:
        raise ModelSyncError(f"checkpoint files do not match manifest: {uri}")
    return digest, files


def verify_objects(client, bucket: str, prefix: str, files: dict) -> None:
    for name, expected in files.items():
        if object_fingerprint(client, bucket, f"{prefix}/{name}") != expected:
            raise ModelSyncError(f"checkpoint object does not match manifest: {name}")


def object_fingerprint(client, bucket: str, key: str) -> tuple[int, str]:
    digest = hashlib.sha256()
    size = 0
    with closing(client.get_object(Bucket=bucket, Key=key)["Body"]) as source:
        while chunk := source.read(READ_CHUNK_SIZE):
            size += len(chunk)
            digest.update(chunk)
    return size, digest.hexdigest()


def _get_bytes(client, bucket: str, key: str) -> bytes:
    with closing(client.get_object(Bucket=bucket, Key=key)["Body"]) as source:
        return source.read()


def verified_training_metadata(client, uri: str, files: dict) -> dict:
    bucket, prefix = parse_s3_uri(uri)
    metadata = _get_bytes(client, bucket, f"{prefix}/{TRAIN_METADATA}")
    if files.get(TRAIN_METADATA) != (len(metadata), hashlib.sha256(metadata).hexdigest()):
        raise ModelSyncError("training metadata digest mismatch")
    return json.loads(metadata)


def write_candidate(
    client,
    uri: str,
    run_id: str,
    inputs_path: Path,
    output: Path,
    checkpoint_run_id: str | None = None,
) -> None:
    # The checkpoint prefix normally belongs to this run; with in-place
    # reuse it belongs to the declared origin run instead.
    owner = checkpoint_run_id or run_id
    if str(UUID(run_id)) != run_id or str(UUID(owner)) != owner:
        raise ModelSyncError("run ids must be lowercase, hyphenated UUIDs")
    if uri.rsplit("/", 1)[-1] != f"pipeline-{owner}":
        raise ModelSyncError("checkpoint prefix does not belong to the run")
    inputs = json.loads(inputs_path.read_bytes())
    if inputs["run_id"] != run_id:
        raise ModelSyncError("input manifest run mismatch")
    digest, files = verified_manifest(client, uri)
    training = verified_training_metadata(client, uri, files)
    for key in ("base_model", "base_revision"):
        if training[key] != inputs[key]:
            raise ModelSyncError(f"training {key} differs from the frozen evaluation input")
    candidate = {
        "schema_version": 1,
        "run_id": run_id,
        "raw_uri": uri,
        "manifest_sha256": digest,
        "base_model": training["base_model"],
        "base_revision": training["base_revision"],
        "training_dataset_uri": training["train_data_path"],
        "training_samples": training["samples"],
        "parent_checkpoint": training["resume_from_checkpoint"],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(candidate, sort_keys=True) + "\n", encoding="utf-8")


def fetch_verified(client, uri: str, digest: str, destination: Path) -> None:
    _, files = verified_manifest(client, uri, digest)
    bucket, prefix = parse_s3_uri(uri)
    for name, expected in files.items():
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        client.download_file(
            bucket, f"{prefix}/{name}", str(target), Config=CHECKPOINT_DOWNLOAD_CONFIG
        )
        with target.open("rb") as source:
            actual = target.stat().st_size, hashlib.file_digest(source, "sha256").hexdigest()
        if actual != expected:
            raise ModelSyncError(f"downloaded checkpoint does not match manifest: {name}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="eval-checkpoint")
    sub = parser.add_subparsers(dest="command", required=True)
    fetch = sub.add_parser("fetch")
    fetch.add_argument("--uri", required=True)
    fetch.add_argument("--manifest-sha256", required=True)
    fetch.add_argument("--destination", type=Path, required=True)
    candidate = sub.add_parser("candidate")
    candidate.add_argument("--uri", required=True)
    candidate.add_argument("--run-id", required=True)
    candidate.add_argument(
        "--checkpoint-run-id",
        default=None,
        help="origin run owning the checkpoint prefix (in-place reuse); defaults to --run-id",
    )
    candidate.add_argument("--inputs", type=Path, required=True)
    candidate.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        client = s4_client(S4Settings.from_env())
        if args.command == "fetch":
            fetch_verified(client, args.uri, args.manifest_sha256, args.destination)
        else:
            write_candidate(
                client, args.uri, args.run_id, args.inputs, args.output, args.checkpoint_run_id
            )
    except (BotoCoreError, ClientError, ModelSyncError, ValueError, KeyError, OSError) as error:
        print(f"eval checkpoint failed: {error}", file=sys.stderr)
        return 1
    return 0
