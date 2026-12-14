"""Copy a completed raw checkpoint into a new evaluation run."""

from uuid import UUID

from common.checkpoint_manifest import MANIFEST_NAME

from bootstrap.checkpoint_sync import COMPLETE_MARKER, _copy_checkpoint, _list_keys_bounded
from bootstrap.eval_checkpoint import (
    object_fingerprint,
    parse_s3_uri,
    verified_manifest,
    verified_training_metadata,
    verify_objects,
)
from bootstrap.model_sync import ModelSyncError


def _require_matching_training(client, uri, files, args) -> None:
    metadata = verified_training_metadata(client, uri, files)
    if (metadata["base_model"], metadata["base_revision"]) != (args.base_model, args.base_revision):
        raise ModelSyncError("reused checkpoint does not match the pinned training base")
    bucket, dataset_key = parse_s3_uri(metadata["train_data_path"])
    if bucket != args.bucket or object_fingerprint(
        client, bucket, dataset_key
    ) != object_fingerprint(client, args.bucket, args.train_data_s3_key):
        raise ModelSyncError("reused checkpoint was trained on a different dataset")


def reuse_checkpoint(client, args) -> str:
    origin = args.reuse_checkpoint_run_id
    if origin == args.run_id or any(str(UUID(value)) != value for value in (origin, args.run_id)):
        raise ModelSyncError("checkpoint reuse requires a distinct canonical source run ID")
    if not args.base_revision or args.resume_from_checkpoint:
        raise ModelSyncError("checkpoint reuse requires a pinned base and does not resume training")

    root = f"{args.checkpoint_s3_prefix}/{args.base_model.replace('/', '_')}"
    source = f"{root}/pipeline-{origin}"
    destination = f"{root}/pipeline-{args.run_id}"
    source_uri = f"s3://{args.bucket}/{source}"
    destination_uri = f"s3://{args.bucket}/{destination}"
    digest, files = verified_manifest(client, source_uri)
    _require_matching_training(client, source_uri, files, args)
    if args.reuse_in_place:
        # Evaluate the reused checkpoint where it already lives: no
        # 12.84 GiB copy per retry attempt, no S4 headroom spent. The
        # checkpoint-run binding for downstream verification is the
        # origin run, not this evaluation-only run.
        verify_objects(client, args.bucket, source, files)
        return source_uri
    marker = f"{destination}/{COMPLETE_MARKER}"
    complete = marker in _list_keys_bounded(client, args.bucket, destination)
    if not complete:
        keys = {f"{source}/{name}" for name in (*files, MANIFEST_NAME)}
        _copy_checkpoint(client, args.bucket, source, keys, args.bucket, destination)
    verified_manifest(client, destination_uri, digest, complete=complete)
    verify_objects(client, args.bucket, destination, files)
    if not complete:
        client.put_object(Bucket=args.bucket, Key=marker, Body=b"", IfNoneMatch="*")
    return destination_uri
