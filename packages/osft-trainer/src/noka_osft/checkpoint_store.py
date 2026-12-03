"""Raw (ungated) checkpoint upload to and download from S4.

The trainer uploads its output under ``checkpoints/`` — deliberately a
DIFFERENT prefix from the promotion seam (``packages/bootstrap``
``checkpoint_sync``, which stages gated checkpoints under
``models/<base>/osft/<name>``). Nothing served reads this prefix
directly. The promotion flow that will consume it (download from here,
run the eval gate, re-stage to the serving prefix) is not implemented
yet — GAP-14; today ``sync_checkpoint`` takes a local checkpoint
directory plus a pre-computed gate report. What DOES read this prefix
(and the gated one) is ``download_checkpoint`` — the incremental-refresh
seam (GAP-05): the next training run resumes from a previously
uploaded/promoted checkpoint instead of the bare base model. When it exists it must keep
the prefixes separate: not because the raw ``_complete`` marker could
bypass the gate (``sync_checkpoint`` parses the gate report and refuses
a failed one before its own staging marker is even considered — the
marker only skips the re-upload; MLflow registration is still attempted
and is itself idempotent by source), but because the two flows would
otherwise overwrite each other's artifacts.
"""

import logging
import os
from dataclasses import dataclass
from pathlib import Path

from boto3.s3.transfer import TransferConfig
from botocore.exceptions import BotoCoreError, ClientError

from noka_osft.s4 import S4Settings, parse_s3_uri, s4_client

logger = logging.getLogger(__name__)

DEFAULT_CHECKPOINT_S3_PREFIX = "checkpoints"
CHECKPOINT_S3_PREFIX_ENV = "CHECKPOINT_S3_PREFIX"
COMPLETE_MARKER = "_complete"
# boto3's delete_objects accepts at most 1000 keys per call.
DELETE_OBJECTS_CHUNK = 1000
# Bound the number of parts S4 opens when finalizing a large upload.
CHECKPOINT_UPLOAD_CONFIG = TransferConfig(multipart_chunksize=128 * 1024 * 1024)
# IfNoneMatch failure codes: PreconditionFailed (412) = collided with an
# existing object, ConditionalRequestConflict (409) = in-flight operation.
CONDITIONAL_WRITE_CONFLICT_CODES = frozenset({"PreconditionFailed", "ConditionalRequestConflict"})
CONDITIONAL_WRITE_UNSUPPORTED_CODES = frozenset(
    {"NotImplemented", "NotImplementedException", "NotImplementedError"}
)
# Some S3-compatible servers answer non-XML error bodies, so botocore
# reports Code as the bare HTTP status ("412", "501") — honor both forms.
# 409 is included alongside 412: it is the status of
# ConditionalRequestConflict (the in-flight-operation collision), and the
# other S3 409s (OperationAborted) answer bucket-level operations a
# marker put never makes, so a bare 409 here is the concurrent-run
# scenario.
CONDITIONAL_WRITE_CONFLICT_STATUSES = frozenset({412, 409})
CONDITIONAL_WRITE_UNSUPPORTED_STATUSES = frozenset({501})


class CheckpointUploadError(Exception):
    """Checkpoint upload failed (missing/empty dir, refused delete, raced name)."""


class CheckpointDownloadError(Exception):
    """Checkpoint download failed (no completion marker / no files)."""


@dataclass(frozen=True)
class UploadResult:
    """Outcome of ``upload_checkpoint``.

    ``uploaded`` is False when the completion marker was already present
    and the upload was skipped: callers that just produced a FRESH
    checkpoint must treat that as an error — the fresh artifact would be
    discarded with the old one kept. The trainer's preflight refuses
    reused names before training starts, so a skip at upload time means
    a concurrent run landed the same name in between.
    """

    uri: str
    uploaded: bool


def checkpoint_s3_prefix(base_model: str, checkpoint_name: str) -> str:
    """S3 key prefix for a raw trained checkpoint (not the gated prefix).

    ``checkpoint_name`` becomes the LAST segment of the prefix, and the
    upload's stale-key sweep deletes everything under it. An empty name
    (the ``--output-dir .`` fallback) widens the boundary to every
    checkpoint of the base model; a ``/`` inside the name shifts it so
    the sweep no longer recognizes the prefix's own marker. Both would
    delete the wrong objects and still exit 0 — refuse here, at the
    single choke point the preflight, the upload, and the marker probe
    all go through.
    """
    if not checkpoint_name or checkpoint_name in {".", ".."} or set(checkpoint_name) & {"/", "\\"}:
        raise CheckpointUploadError(
            f"invalid checkpoint name {checkpoint_name!r}: the name becomes the S3 "
            "prefix segment checkpoints/<base>/<name> — an empty or path-like "
            "name would delete sibling checkpoints in the stale-key sweep; "
            "use a plain name (chart: osft.checkpointName / env: CHECKPOINT_NAME)"
        )
    prefix = os.environ.get(CHECKPOINT_S3_PREFIX_ENV, DEFAULT_CHECKPOINT_S3_PREFIX)
    return f"{prefix}/{_sanitize(base_model)}/{checkpoint_name}"


def _sanitize(model_id: str) -> str:
    """Model id as a single path segment ("openai/gpt-oss-20b" -> "openai_gpt-oss-20b")."""
    return model_id.replace("/", "_")


def _existing_keys(client, bucket: str, prefix: str) -> set[str]:
    """Object keys under ``prefix``/ (used for the marker checks).

    Follows ``list_objects_v2`` pagination: a single page holds at most
    1000 keys, and keys accumulate across runs under a shared base-model
    prefix — reading one page would make the marker checks (and the
    reused-name refusal) silently miss objects on later pages. S3
    prefixes are raw string matches, so the listing also returns SIBLING
    checkpoints (``model-1`` matches ``model-1-v2``, ``model-10``...):
    the slash-boundary filter keeps the stale sweep from deleting them
    and the marker checks from mistaking a sibling's marker for this
    prefix's.
    """
    boundary = prefix.rstrip("/") + "/"
    keys: set[str] = set()
    token: str | None = None
    while True:
        kwargs = {"ContinuationToken": token} if token else {}
        page = client.list_objects_v2(Bucket=bucket, Prefix=prefix, **kwargs)
        keys.update(
            entry["Key"] for entry in page.get("Contents", []) if entry["Key"].startswith(boundary)
        )
        token = page.get("NextContinuationToken")
        if not page.get("IsTruncated") or not token:
            return keys


def _delete_keys(client, bucket: str, keys: set[str]) -> None:
    """Delete ``keys`` (chunked: delete_objects caps at 1000 per call).

    boto3 returns HTTP 200 with a per-object ``Errors`` list when some
    deletes are refused (e.g. ``AccessDenied``): a silently-ignored
    denial would let ``_complete`` be written over mixed prefix content
    — exactly the corruption the sweep exists to prevent.
    """
    ordered = sorted(keys)
    for start in range(0, len(ordered), DELETE_OBJECTS_CHUNK):
        chunk = ordered[start : start + DELETE_OBJECTS_CHUNK]
        response = client.delete_objects(
            Bucket=bucket, Delete={"Objects": [{"Key": key} for key in chunk]}
        )
        errors = (response or {}).get("Errors") or []
        if errors:
            failed = ", ".join(
                f"{entry.get('Key', '?')} ({entry.get('Code', 'unknown')})" for entry in errors
            )
            raise CheckpointUploadError(f"S4 refused to delete stale object(s): {failed}")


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


def _conditional_put_conflict(error: ClientError) -> bool:
    """The conditional marker put lost the race (name taken, in-flight or not)."""
    response = error.response or {}
    code = (response.get("Error") or {}).get("Code", "")
    status = (response.get("ResponseMetadata") or {}).get("HTTPStatusCode")
    return code in CONDITIONAL_WRITE_CONFLICT_CODES or status in CONDITIONAL_WRITE_CONFLICT_STATUSES


def _conditional_put_unsupported(error: ClientError) -> bool:
    """The store announced it has no conditional writes."""
    response = error.response or {}
    code = (response.get("Error") or {}).get("Code", "")
    status = (response.get("ResponseMetadata") or {}).get("HTTPStatusCode")
    return (
        code in CONDITIONAL_WRITE_UNSUPPORTED_CODES
        or status in CONDITIONAL_WRITE_UNSUPPORTED_STATUSES
    )


def _probe_error_detail(error: Exception) -> str:
    """What the probe's failed PUT actually said, for the warning.

    A ``ClientError``'s class name carries zero information (it is
    always "ClientError"), so report the response's error code and HTTP
    status instead — the status is the meaningful signal on non-XML
    stores. botocore's transport errors (``BotoCoreError`` subclasses)
    have no response, but their class names (EndpointConnectionError,
    ReadTimeoutError, ...) are themselves the diagnosis.
    """
    if not isinstance(error, ClientError):
        return error.__class__.__name__
    response = error.response or {}
    code = (response.get("Error") or {}).get("Code", "")
    status = (response.get("ResponseMetadata") or {}).get("HTTPStatusCode")
    details = [f"code {code}"] if code else []
    if status:
        details.append(f"HTTP status {status}")
    return ", ".join(details) if details else "no error detail"


def _verify_conditional_write_enforced(client, bucket: str, marker_key: str) -> None:
    """Warn when the store silently ignores ``IfNoneMatch`` and answers 200.

    The marker put itself sees the enforced (PreconditionFailed /
    ConditionalRequestConflict) and the announced-unsupported
    (NotImplemented) behaviors, but not the third common S3-compatible
    one: ignoring unknown parameters and returning 200 OK. On such a
    store the conditional put succeeds even when the marker exists —
    the race undetected, no warning fired. Probe it by conditionally
    re-putting the marker this run just wrote: a compliant store must
    refuse its own just-written object, so a 200 means the header is
    ignored and the concurrent-run race this guard exists for would go
    undetected — warn loudly. Any other error leaves enforcement
    unconfirmed; the upload itself already succeeded, so warn rather
    than fail — including botocore's transport errors
    (``BotoCoreError``, not ``ClientError``), which must not fail the
    upload after its data already landed. The probe reuses the marker
    as its test key (same empty body), so it costs one extra PUT and
    no cleanup.
    """
    try:
        client.put_object(Bucket=bucket, Key=marker_key, Body=b"", IfNoneMatch="*")
    except (ClientError, BotoCoreError) as error:
        # Only a parsed HTTP response can carry a conflict; transport
        # errors simply leave enforcement unconfirmed.
        conflict = isinstance(error, ClientError) and _conditional_put_conflict(error)
        if not conflict:
            logger.warning(
                "could not confirm S4 enforces conditional writes (%s) — a concurrent "
                "same-name run may go undetected (bump checkpoint names per run, "
                "as the chart documents)",
                _probe_error_detail(error),
            )
        return
    logger.warning(
        "S4 ignored IfNoneMatch on the completion-marker re-put, or the marker "
        "was deleted between the write and the probe (operator cleanup, external "
        "tool) — either way conditional writes cannot be trusted here; a "
        "concurrent same-name run would not be detected (bump checkpoint names "
        "per run, as the chart documents)"
    )


def _write_completion_marker(client, bucket: str, marker_key: str, checkpoint_name: str) -> None:
    """Write ``_complete`` conditionally so a concurrent run cannot silently win.

    Two runs that both passed the preflight (neither saw a marker) can
    still race the upload: both sweep, both upload, both write the
    marker, both exit 0 — the earlier run's output is silently replaced.
    ``IfNoneMatch="*"`` (S3 conditional writes) makes the marker put fail
    with ``PreconditionFailed`` (or ``ConditionalRequestConflict`` when
    it collides with an in-flight operation) when another run already
    wrote it, so the loser fails loudly instead of exiting green. This
    narrows, not closes, the race: the loser's file uploads have already
    interleaved with (and overwritten) the winner's, so the surviving
    prefix may hold a mix — the immutable-TrainJob + bump-name workflow
    remains the real guard; this only makes the collision visible.

    Stores without conditional-write support answer ``NotImplemented``:
    degrade to the unconditional write (today's behavior) with a loud
    warning rather than failing every deploy on such a store. Stores
    that silently ignore ``IfNoneMatch`` are caught by the follow-up
    enforcement probe (``_verify_conditional_write_enforced``).
    """
    try:
        client.put_object(Bucket=bucket, Key=marker_key, Body=b"", IfNoneMatch="*")
    except ClientError as error:
        if _conditional_put_conflict(error):
            raise CheckpointUploadError(
                f"checkpoint name {checkpoint_name!r} was completed by a concurrent run "
                f"while this one uploaded ({marker_key} already exists) — refusing to "
                "exit green over a raced name; bump the name and re-run"
            ) from error
        if _conditional_put_unsupported(error):
            code = ((error.response or {}).get("Error") or {}).get("Code", "")
            logger.warning(
                "S4 does not support conditional writes (%s) — writing the completion "
                "marker unconditionally; a concurrent same-name run would not be "
                "detected (bump checkpoint names per run, as the chart documents)",
                code,
            )
            client.put_object(Bucket=bucket, Key=marker_key, Body=b"")
            return
        raise
    _verify_conditional_write_enforced(client, bucket, marker_key)


def upload_checkpoint(
    checkpoint_dir: str | Path,
    base_model: str,
    checkpoint_name: str | None = None,
    settings: S4Settings | None = None,
    client=None,
) -> UploadResult:
    """Upload every checkpoint file to S4, marker last; report the outcome.

    Idempotent at prefix granularity like the model-sync hook: when the
    completion marker is already present the upload is SKIPPED and
    ``uploaded`` is False (see ``UploadResult`` — for a fresh checkpoint
    that is an error, not success). A partial upload has no marker and
    is re-uploaded; objects left under the prefix by a prior partial
    upload are DELETED first — object writes only overwrite keys present
    in both runs, so without the sweep a re-run with a different file
    set (different base model or sharding layout under the same name)
    would leave run-1-only objects under a now-``_complete`` prefix, and
    the prefix content would equal no single checkpoint. The marker
    itself is written CONDITIONALLY (see ``_write_completion_marker``)
    so a concurrent same-name run cannot land silently.
    """
    settings = settings or S4Settings.from_env()
    client = client or s4_client(settings)
    checkpoint_dir = Path(checkpoint_dir)
    # Only None falls back to the dir name: an explicit "" must reach
    # checkpoint_s3_prefix and be refused there.
    if checkpoint_name is None:
        checkpoint_name = checkpoint_dir.name
    files = sorted(path for path in checkpoint_dir.rglob("*") if path.is_file())
    if not files:
        raise CheckpointUploadError(f"checkpoint directory is missing or empty: {checkpoint_dir}")

    prefix = checkpoint_s3_prefix(base_model, checkpoint_name)
    marker_key = f"{prefix}/{COMPLETE_MARKER}"
    if marker_key in _existing_keys(client, settings.bucket, prefix):
        logger.info("checkpoint already uploaded: s3://%s/%s", settings.bucket, prefix)
        return UploadResult(uri=f"s3://{settings.bucket}/{prefix}", uploaded=False)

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
        client.upload_file(str(path), settings.bucket, key, Config=CHECKPOINT_UPLOAD_CONFIG)
    _write_completion_marker(client, settings.bucket, marker_key, checkpoint_name)
    return UploadResult(uri=f"s3://{settings.bucket}/{prefix}", uploaded=True)


def download_checkpoint(
    checkpoint_uri: str,
    destination_dir: str | Path,
    settings: S4Settings | None = None,
    client=None,
) -> Path:
    """Materialize a previously-uploaded checkpoint into ``destination_dir``.

    The inverse of ``upload_checkpoint``, and the trainer's
    incremental-refresh seam (GAP-05): the next run starts from the
    previous checkpoint instead of the bare base model. Every object
    under the URI's prefix is downloaded to its relative path (nested
    dirs are created); the ``_complete`` marker is upload bookkeeping
    and is deliberately not written. Returns ``destination_dir``.

    A prefix without the marker holds a PARTIAL upload (or matches
    nothing — a typo'd URI): training on half a checkpoint would
    silently produce garbage weights with a green exit code, so it is
    refused. ``_existing_keys`` filters at slash boundaries, so a
    sibling checkpoint under a longer name never leaks in.
    """
    settings = settings or S4Settings.from_env()
    client = client or s4_client(settings)
    bucket, prefix = parse_s3_uri(checkpoint_uri)
    prefix = prefix.rstrip("/")
    marker_key = f"{prefix}/{COMPLETE_MARKER}"
    keys = _existing_keys(client, bucket, prefix)
    if marker_key not in keys:
        raise CheckpointDownloadError(
            f"no completed checkpoint at {checkpoint_uri} "
            f"({COMPLETE_MARKER} marker missing: partial upload or wrong URI)"
        )
    files = sorted(key for key in keys if key != marker_key)
    if not files:
        raise CheckpointDownloadError(f"checkpoint at {checkpoint_uri} has no files")
    destination = Path(destination_dir)
    for key in files:
        target = destination / key.removeprefix(prefix + "/")
        target.parent.mkdir(parents=True, exist_ok=True)
        logger.info("downloading %s", key)
        client.download_file(bucket, key, str(target))
    return destination
