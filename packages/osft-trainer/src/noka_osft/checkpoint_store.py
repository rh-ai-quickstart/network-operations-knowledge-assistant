"""Raw (ungated) checkpoint upload to S4.

The trainer uploads its output under ``checkpoints/`` — deliberately a
DIFFERENT prefix from the promotion seam (``packages/bootstrap``
``checkpoint_sync``, which stages gated checkpoints under
``models/<base>/osft/<name>``). Nothing served ever reads this prefix
directly: the eval-gated promotion flow downloads from here, runs the
gate, and only then re-stages to the serving prefix. A raw upload must
never reuse the promotion prefix — its ``_complete`` marker would make
``sync_checkpoint`` skip the gate.
"""

import logging
import os
from pathlib import Path

from noka_osft.s4 import S4Settings, s4_client

logger = logging.getLogger(__name__)

DEFAULT_CHECKPOINT_S3_PREFIX = "checkpoints"
CHECKPOINT_S3_PREFIX_ENV = "CHECKPOINT_S3_PREFIX"
COMPLETE_MARKER = "_complete"


class CheckpointUploadError(Exception):
    """Checkpoint upload failed (missing dir, empty dir, or S4 error)."""


def checkpoint_s3_prefix(base_model: str, checkpoint_name: str) -> str:
    """S3 key prefix for a raw trained checkpoint (not the gated prefix)."""
    prefix = os.environ.get(CHECKPOINT_S3_PREFIX_ENV, DEFAULT_CHECKPOINT_S3_PREFIX)
    return f"{prefix}/{_sanitize(base_model)}/{checkpoint_name}"


def _sanitize(model_id: str) -> str:
    """Model id as a single path segment ("openai/gpt-oss-20b" -> "openai_gpt-oss-20b")."""
    return model_id.replace("/", "_")


def upload_checkpoint(
    checkpoint_dir: str | Path,
    base_model: str,
    checkpoint_name: str | None = None,
    settings: S4Settings | None = None,
    client=None,
) -> str:
    """Upload every checkpoint file to S4, marker last; return the s3:// URI.

    Idempotent at prefix granularity like the model-sync hook: when the
    completion marker is already present the upload is skipped (a partial
    upload has no marker and is re-uploaded — object writes overwrite).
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
    existing = {
        entry["Key"]
        for entry in client.list_objects_v2(Bucket=settings.bucket, Prefix=prefix).get(
            "Contents", []
        )
    }
    if marker_key in existing:
        logger.info("checkpoint already uploaded: s3://%s/%s", settings.bucket, prefix)
        return f"s3://{settings.bucket}/{prefix}"

    for path in files:
        key = f"{prefix}/{path.relative_to(checkpoint_dir).as_posix()}"
        logger.info("uploading %s (%d bytes)", key, path.stat().st_size)
        client.upload_file(str(path), settings.bucket, key)
    client.put_object(Bucket=settings.bucket, Key=marker_key, Body=b"")
    return f"s3://{settings.bucket}/{prefix}"
