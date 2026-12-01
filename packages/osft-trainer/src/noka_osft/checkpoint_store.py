"""Raw (ungated) checkpoint upload to S4.

The trainer uploads its output under ``checkpoints/`` — deliberately a
DIFFERENT prefix from the promotion seam (``packages/bootstrap``
``checkpoint_sync``, which stages gated checkpoints under
``models/<base>/osft/<name>``). Nothing served reads this prefix
directly. The promotion flow that will consume it (download from here,
run the eval gate, re-stage to the serving prefix) is not implemented
yet — GAP-14; today ``sync_checkpoint`` takes a local checkpoint
directory plus a pre-computed gate report. When it exists it must keep
the prefixes separate: not because the raw ``_complete`` marker could
bypass the gate (``sync_checkpoint`` parses the gate report and refuses
a failed one before its own staging marker is even considered — the
marker only skips re-upload/MLflow registration), but because the two
flows would otherwise overwrite each other's artifacts.
"""

import logging
import os
from pathlib import Path

from noka_osft.s4 import S4Settings, s4_client

logger = logging.getLogger(__name__)

DEFAULT_CHECKPOINT_S3_PREFIX = "checkpoints"
CHECKPOINT_S3_PREFIX_ENV = "CHECKPOINT_S3_PREFIX"
COMPLETE_MARKER = "_complete"
# boto3's delete_objects accepts at most 1000 keys per call.
DELETE_OBJECTS_CHUNK = 1000


class CheckpointUploadError(Exception):
    """Checkpoint upload failed (missing dir, empty dir, or S4 error)."""


def checkpoint_s3_prefix(base_model: str, checkpoint_name: str) -> str:
    """S3 key prefix for a raw trained checkpoint (not the gated prefix)."""
    prefix = os.environ.get(CHECKPOINT_S3_PREFIX_ENV, DEFAULT_CHECKPOINT_S3_PREFIX)
    return f"{prefix}/{_sanitize(base_model)}/{checkpoint_name}"


def _sanitize(model_id: str) -> str:
    """Model id as a single path segment ("openai/gpt-oss-20b" -> "openai_gpt-oss-20b")."""
    return model_id.replace("/", "_")


def _existing_keys(client, bucket: str, prefix: str) -> set[str]:
    """Object keys under ``prefix`` (used for the marker checks).

    Follows ``list_objects_v2`` pagination: a single page holds at most
    1000 keys, and keys accumulate across runs under a shared base-model
    prefix — reading one page would make the marker checks (and the
    reused-name refusal) silently miss objects on later pages.
    """
    keys: set[str] = set()
    token: str | None = None
    while True:
        kwargs = {"ContinuationToken": token} if token else {}
        page = client.list_objects_v2(Bucket=bucket, Prefix=prefix, **kwargs)
        keys.update(entry["Key"] for entry in page.get("Contents", []))
        token = page.get("NextContinuationToken")
        if not page.get("IsTruncated") or not token:
            return keys


def _delete_keys(client, bucket: str, keys: set[str]) -> None:
    """Delete ``keys`` (chunked: delete_objects caps at 1000 per call)."""
    ordered = sorted(keys)
    for start in range(0, len(ordered), DELETE_OBJECTS_CHUNK):
        chunk = ordered[start : start + DELETE_OBJECTS_CHUNK]
        client.delete_objects(Bucket=bucket, Delete={"Objects": [{"Key": key} for key in chunk]})


def uploaded_checkpoint_uri(
    base_model: str,
    checkpoint_name: str,
    settings: S4Settings | None = None,
    client=None,
) -> str | None:
    """The s3:// URI of an already-completed upload, or None.

    Called BEFORE training starts: a reused checkpoint name would make
    ``upload_checkpoint`` a silent no-op (marker present), discarding
    hours of GPU time with the old artifact kept and a green exit code.
    The trainer refuses up front instead.
    """
    settings = settings or S4Settings.from_env()
    client = client or s4_client(settings)
    prefix = checkpoint_s3_prefix(base_model, checkpoint_name)
    if f"{prefix}/{COMPLETE_MARKER}" in _existing_keys(client, settings.bucket, prefix):
        return f"s3://{settings.bucket}/{prefix}"
    return None


def upload_checkpoint(
    checkpoint_dir: str | Path,
    base_model: str,
    checkpoint_name: str | None = None,
    settings: S4Settings | None = None,
    client=None,
) -> str:
    """Upload every checkpoint file to S4, marker last; return the s3:// URI.

    Idempotent at prefix granularity like the model-sync hook: when the
    completion marker is already present the upload is skipped. A partial
    upload has no marker and is re-uploaded; objects left under the
    prefix by a prior partial upload are DELETED first — object writes
    only overwrite keys present in both runs, so without the sweep a
    re-run with a different file set (different base model or sharding
    layout under the same name) would leave run-1-only objects under a
    now-``_complete`` prefix, and the prefix content would equal no
    single checkpoint.
    """
    settings = settings or S4Settings.from_env()
    client = client or s4_client(settings)
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_name = checkpoint_name or checkpoint_dir.name
    files = sorted(path for path in checkpoint_dir.rglob("*") if path.is_file())
    if not files:
        raise CheckpointUploadError(f"checkpoint directory is missing or empty: {checkpoint_dir}")

    prefix = checkpoint_s3_prefix(base_model, checkpoint_name)
    marker_key = f"{prefix}/{COMPLETE_MARKER}"
    if marker_key in _existing_keys(client, settings.bucket, prefix):
        logger.info("checkpoint already uploaded: s3://%s/%s", settings.bucket, prefix)
        return f"s3://{settings.bucket}/{prefix}"

    new_keys = {f"{prefix}/{path.relative_to(checkpoint_dir).as_posix()}" for path in files}
    stale_keys = _existing_keys(client, settings.bucket, prefix) - new_keys
    if stale_keys:
        logger.info(
            "deleting %d stale object(s) under %s before re-upload", len(stale_keys), prefix
        )
        _delete_keys(client, settings.bucket, stale_keys)

    for path in files:
        key = f"{prefix}/{path.relative_to(checkpoint_dir).as_posix()}"
        logger.info("uploading %s (%d bytes)", key, path.stat().st_size)
        client.upload_file(str(path), settings.bucket, key)
    client.put_object(Bucket=settings.bucket, Key=marker_key, Body=b"")
    return f"s3://{settings.bucket}/{prefix}"
