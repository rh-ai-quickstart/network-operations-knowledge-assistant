"""Eval-gated OSFT checkpoint staging and lineage-tagged registry promotion.

This is the promotion seam the POC step-4/step-5 chain calls into (GAP-03):
a tuned checkpoint is only staged to S4 and registered in the platform
MLflow when its composite eval-gate report (``evals-gate --output``) has
passed, and every MLflow version it creates carries the lineage metadata
step-5 checks demand: base model, training algorithm, training data,
training samples, evaluation score.

It is also the incremental-training seam (GAP-05): re-training on new
corpus documents starts from the previous promoted checkpoint, not the
base model. ``resolve_training_base`` finds that checkpoint in S4 and
``CheckpointLineage.parent_checkpoint`` records the chain so every MLflow
version states which checkpoint it was trained from.

The checkpoint producer (in-cluster OSFT TrainJob, GAP-12) and the
in-cluster gate run (GAP-11/14) remain separate work; this module is the
library those deferred pieces will invoke.
"""

import logging
import os
import sys
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

from boto3.s3.transfer import TransferConfig
from common.mlflow import find_model_version, register_model_version
from common.s4 import S4Settings, ensure_bucket, s4_client
from common.telecom_gate import POLICY as TELECOM_POLICY
from common.telecom_gate import gate_status

from bootstrap.model_sync import COMPLETE_MARKER, ModelSyncError, upload_snapshot

logger = logging.getLogger(__name__)

DEFAULT_TRAINING_ALGORITHM = "osft"
# One streaming GET per file: ranged multipart GETs on large checkpoints
# can exhaust S4's file descriptors.
CHECKPOINT_DOWNLOAD_CONFIG = TransferConfig(multipart_threshold=sys.maxsize)
# S4's CopyObject path fails on multipart objects. Stream one upload part at a time.
CHECKPOINT_COPY_UPLOAD_CONFIG = TransferConfig(
    multipart_chunksize=128 * 1024 * 1024, use_threads=False, preferred_transfer_client="classic"
)


class CheckpointGateError(Exception):
    """Checkpoint promotion refused (gate report missing, failed, or malformed)."""


@dataclass(frozen=True)
class CheckpointLineage:
    """Lineage metadata recorded as MLflow version tags (POC step-5 5.1)."""

    base_model: str
    training_algorithm: str = DEFAULT_TRAINING_ALGORITHM
    training_data: str = ""
    training_samples: int = 0
    # S3 URL of the checkpoint this run resumed from; empty means the run
    # trained from the base model directly.
    parent_checkpoint: str = ""

    def to_tags(self, evaluation_score: float) -> dict[str, str]:
        """Lineage as string tags, with the gate's composite score attached."""
        return {
            "base_model": self.base_model,
            "training_algorithm": self.training_algorithm,
            "training_data": self.training_data,
            "training_samples": str(self.training_samples),
            "parent_checkpoint": self.parent_checkpoint,
            "evaluation_score": f"{evaluation_score:.4f}",
        }


@dataclass(frozen=True)
class TrainingBase:
    """Starting point of the next OSFT run (GAP-05 incremental refresh).

    ``source`` is the S3 URL of the previous promoted checkpoint when one
    exists, or the bare base-model id when the chain is empty — the value
    a training job passes wherever it takes its starting weights.
    """

    source: str
    incremental: bool


def checkpoint_s3_prefix(base_model: str, checkpoint_name: str) -> str:
    """S3 key prefix for an OSFT checkpoint of ``base_model``."""
    return f"models/{base_model}/osft/{checkpoint_name}"


def parse_gate_report(report: dict) -> float:
    """Return the composite score of a passed gate report.

    The report shape is the one ``evals-gate --output`` writes
    (``{"composite": float, "threshold": float, "passed": bool}`` — see
    ``evals.composite``). Anything else — including a failed gate — is a
    refused promotion, never a staged checkpoint.
    """
    if not isinstance(report, dict):
        raise CheckpointGateError(f"gate report must be a dict, got {type(report).__name__}")
    if report.get("policy") == TELECOM_POLICY:
        if (
            report.get("mode") != "enforce"
            or report.get("passed") is not True
            or report.get("status") != "pass"
        ):
            raise CheckpointGateError("Telecom QA gate did not pass")
        try:
            status = gate_status(report["scores"], "enforce")
        except (AttributeError, KeyError, TypeError, ValueError) as error:
            raise CheckpointGateError("Telecom QA gate scores are malformed") from error
        if status != "pass":
            raise CheckpointGateError("Telecom QA gate did not pass")
        return report["scores"]["rag"]["accuracy"]
    composite = report.get("composite")
    # bool is an int subclass; a bare true/false is not a composite score.
    if isinstance(composite, bool) or not isinstance(composite, int | float):
        raise CheckpointGateError(f"gate report has no composite score: {report!r}")
    if report.get("passed") is not True:
        raise CheckpointGateError(
            f"gate not passed (composite {composite} < threshold {report.get('threshold')})"
        )
    return float(composite)


def sync_checkpoint(
    checkpoint_dir: str | Path,
    lineage: CheckpointLineage,
    gate_report: dict,
    settings: S4Settings | None = None,
    client=None,
    checkpoint_name: str | None = None,
) -> dict[str, str]:
    """Stage an eval-gated OSFT checkpoint to S4 and register it with lineage.

    Refuses (``CheckpointGateError``) unless the gate report passed. Skips
    the upload when S4 already holds a complete copy (completion marker
    present), mirroring ``sync_model`` — but still attempts registration,
    so a retry after a failed registration (or a first run with MLflow
    env unset) does not silently leave the checkpoint unregistered.
    Returns ``{s3_url: checkpoint_dir}``.

    ``checkpoint_name`` defaults to
    the staged directory's name, so retrying the same promotion (same
    directory) is idempotent: the completion marker is found, the upload
    is skipped, and only registration is re-attempted. Stage each
    training run from its own directory (or pass an explicit per-run
    ``checkpoint_name``) so a new run is never mistaken for a re-staging
    of the previous one and silently skipped.
    """
    settings = settings or S4Settings.from_env()
    client = client or s4_client(settings)
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_name = checkpoint_name or checkpoint_dir.name
    evaluation_score = parse_gate_report(gate_report)

    if not checkpoint_dir.is_dir() or not any(checkpoint_dir.rglob("*")):
        raise ModelSyncError(f"checkpoint directory is missing or empty: {checkpoint_dir}")

    ensure_bucket(client, settings.bucket)
    prefix = checkpoint_s3_prefix(lineage.base_model, checkpoint_name)
    s3_url = f"s3://{settings.bucket}/{prefix}"

    if _staged(client, settings.bucket, prefix):
        logger.info("checkpoint already staged in S4; ensuring registry registration")
        _register_mlflow(lineage, s3_url, evaluation_score)
        return {s3_url: "(already staged)"}

    uploaded = upload_snapshot(client, settings.bucket, prefix, checkpoint_dir)
    logger.info("checkpoint staged: %d files at %s", len(uploaded), s3_url)
    _register_mlflow(lineage, s3_url, evaluation_score)
    return {s3_url: str(checkpoint_dir)}


def _list_objects(client, bucket: str, prefix: str) -> list[dict]:
    """Every object entry (``Key``, ``LastModified``, …) under ``prefix``.

    A single ``list_objects_v2`` call returns at most 1000 keys, and the
    ``models/{base_model}/osft/`` prefix holds every file of every
    promoted checkpoint — a truncated listing would silently drop the
    newest checkpoints, and with them the incremental-training base. A
    truncated response without a continuation token is an error, never a
    partial answer.
    """
    entries: list[dict] = []
    request: dict = {"Bucket": bucket, "Prefix": prefix}
    while True:
        page = client.list_objects_v2(**request)
        entries.extend(page.get("Contents", []))
        if not page.get("IsTruncated"):
            return entries
        token = page.get("NextContinuationToken")
        if not token:
            raise ModelSyncError(
                f"S4 listing of s3://{bucket}/{prefix} is truncated but sent no continuation token"
            )
        request["ContinuationToken"] = token


def _list_keys(client, bucket: str, prefix: str) -> list[str]:
    """Every object key under ``prefix``, following S3 pagination."""
    return [entry["Key"] for entry in _list_objects(client, bucket, prefix)]


def _staged(client, bucket: str, prefix: str) -> bool:
    """True when S4 already holds a complete copy of the checkpoint."""
    keys = _list_keys(client, bucket, prefix)
    return f"{prefix}/{COMPLETE_MARKER}" in set(keys)


def _register_mlflow(lineage: CheckpointLineage, source: str, evaluation_score: float) -> None:
    """Register the checkpoint in the platform MLflow (no-op when unset).

    Idempotent by source: when the registry already holds a version of
    this model pointing at ``source`` (a fully successful earlier run),
    the lookup skips re-registration instead of duplicating the version.
    """
    if not (os.environ.get("MLFLOW_TRACKING_URI") and os.environ.get("MLFLOW_WORKSPACE")):
        logger.info("MLflow registration skipped (MLFLOW_TRACKING_URI/MLFLOW_WORKSPACE unset)")
        return
    name = os.environ.get(
        "MLFLOW_CHECKPOINT_MODEL_NAME", f"{lineage.base_model.split('/')[-1]}-osft"
    )
    existing = find_model_version(name=name, source=source)
    if existing is not None:
        logger.info(
            "MLflow model %s version %s already registered at %s; skipping",
            name,
            existing.get("version"),
            source,
        )
        return
    tags = lineage.to_tags(evaluation_score)
    version = register_model_version(name=name, source=source, tags=tags)
    logger.info(
        "registered MLflow model %s version %s -> %s (lineage %s)", name, version, source, tags
    )


def promoted_checkpoints(
    base_model: str, settings: S4Settings | None = None, client=None
) -> list[str]:
    """Names of the promoted (complete) OSFT checkpoints of ``base_model``.

    Promoted means staged by ``sync_checkpoint``: the completion marker is
    present, so the checkpoint passed the eval gate. Names are returned
    oldest-first, ordered by each checkpoint's completion-marker
    ``LastModified`` timestamp — the promotion order, not the name:
    pipeline checkpoint names (``pipeline-<uuid>``) do not sort
    chronologically, so an alphabetical sort would promote an arbitrary
    checkpoint instead of the newest one. Names whose marker carries no
    timestamp sort last, alphabetically.
    """
    settings = settings or S4Settings.from_env()
    client = client or s4_client(settings)
    parent_prefix = checkpoint_s3_prefix(base_model, "")
    entries = _list_objects(client, settings.bucket, parent_prefix)
    key_set = {entry["Key"] for entry in entries}
    marker_timestamps = {entry["Key"]: entry.get("LastModified") for entry in entries}
    names = {key[len(parent_prefix) :].split("/")[0] for key in key_set}
    promoted = [
        (
            marker_timestamps.get(f"{parent_prefix}{name}/{COMPLETE_MARKER}"),
            name,
        )
        for name in names
        if f"{parent_prefix}{name}/{COMPLETE_MARKER}" in key_set
    ]
    # Tuples compare (has-timestamp, timestamp, name): None timestamps
    # never compare against datetimes (the leading bool differs), so a
    # listing without LastModified degrades to name order, not a crash.
    promoted.sort(key=lambda item: (item[0] is None, item[0], item[1]))
    return [name for _timestamp, name in promoted]


def latest_promoted_checkpoint(
    base_model: str, settings: S4Settings | None = None, client=None
) -> str | None:
    """Name of the newest promoted OSFT checkpoint, or None when the chain is empty."""
    checkpoints = promoted_checkpoints(base_model, settings=settings, client=client)
    return checkpoints[-1] if checkpoints else None


def resolve_training_base(
    base_model: str, settings: S4Settings | None = None, client=None
) -> TrainingBase:
    """Where the next OSFT run on new corpus documents starts from (GAP-05).

    Reuses the previous promoted checkpoint when the chain is non-empty
    (incremental refresh), and falls back to the bare base-model id for
    the first run. Pass ``TrainingBase.source`` wherever the training job
    takes its starting weights, and mirror it into
    ``CheckpointLineage.parent_checkpoint`` at promotion time.
    """
    settings = settings or S4Settings.from_env()
    client = client or s4_client(settings)
    latest = latest_promoted_checkpoint(base_model, settings=settings, client=client)
    if latest is None:
        return TrainingBase(source=base_model, incremental=False)
    return TrainingBase(
        source=f"s3://{settings.bucket}/{checkpoint_s3_prefix(base_model, latest)}",
        incremental=True,
    )


# ─── Raw-prefix promotion seam ──────────────────────────────────────────
#
# The in-cluster TrainJob uploads to the raw prefix
# checkpoints/<sanitized-base>/<name> — layout mirrored in
# noka_osft.checkpoint_store (both images need it, deliberately not
# imported). The pipeline consumes the prefix without a local checkpoint
# directory: the eval endpoint fetches it, promotion copies it to the
# gated prefix server-side.


def parse_s3_uri(uri: str) -> tuple[str, str]:
    """(bucket, key-prefix) of an s3:// URI, without the scheme."""
    if not uri.startswith("s3://"):
        raise ModelSyncError(f"not an s3:// URI: {uri}")
    bucket, _, prefix = uri.removeprefix("s3://").partition("/")
    if not bucket or not prefix:
        raise ModelSyncError(f"s3:// URI must name a bucket and a prefix: {uri}")
    return bucket, prefix.rstrip("/")


def raw_checkpoint_prefix(base_model: str, checkpoint_name: str) -> str:
    """Raw S4 key prefix a TrainJob uploads to (mirrors the trainer's layout).

    The base model is sanitized to a single path segment on the raw side
    (``openai/gpt-oss-20b`` -> ``openai_gpt-oss-20b``) but NOT on the
    gated side (``models/openai/gpt-oss-20b/osft/...``) — each prefix
    keeps the convention its writer established.
    """
    return f"checkpoints/{base_model.replace('/', '_')}/{checkpoint_name}"


def _list_keys_bounded(client, bucket: str, prefix: str) -> set[str]:
    """Keys strictly under ``prefix/`` (slash boundary), following pagination.

    S3 prefixes are raw string matches, so a listing of
    ``checkpoints/base/pipeline-1`` also returns ``pipeline-10``-style
    siblings; the boundary filter keeps marker checks and copies from
    leaking them in (same reasoning as noka_osft.checkpoint_store).
    """
    boundary = prefix.rstrip("/") + "/"
    keys: set[str] = set()
    request: dict = {"Bucket": bucket, "Prefix": prefix}
    while True:
        page = client.list_objects_v2(**request)
        keys.update(
            entry["Key"] for entry in page.get("Contents", []) if entry["Key"].startswith(boundary)
        )
        if not page.get("IsTruncated"):
            return keys
        request["ContinuationToken"] = page["NextContinuationToken"]


def fetch_checkpoint(
    checkpoint_uri: str,
    destination_dir: str | Path,
    settings: S4Settings | None = None,
    client=None,
) -> Path:
    """Materialize a raw-prefix checkpoint into ``destination_dir``.

    Serves the pipeline's eval endpoint (the InferenceService
    initContainer): the gate must score the checkpoint the TrainJob just
    produced, so the fetch refuses a prefix without the completion
    marker (partial upload) exactly like the trainer's own
    ``download_checkpoint``. The marker itself is upload bookkeeping and
    is not written. Returns ``destination_dir``.
    """
    settings = settings or S4Settings.from_env()
    client = client or s4_client(settings)
    bucket, prefix = parse_s3_uri(checkpoint_uri)
    keys = _list_keys_bounded(client, bucket, prefix)
    marker_key = f"{prefix}/{COMPLETE_MARKER}"
    if marker_key not in keys:
        raise ModelSyncError(
            f"no completed checkpoint at {checkpoint_uri} "
            f"({COMPLETE_MARKER} marker missing: partial upload or wrong URI)"
        )
    files = sorted(key for key in keys if key != marker_key)
    if not files:
        raise ModelSyncError(f"checkpoint at {checkpoint_uri} has no files")
    destination = Path(destination_dir)
    for key in files:
        target = destination / key.removeprefix(prefix + "/")
        target.parent.mkdir(parents=True, exist_ok=True)
        logger.info("downloading %s", key)
        client.download_file(bucket, key, str(target), Config=CHECKPOINT_DOWNLOAD_CONFIG)
    return destination


def sync_checkpoint_from_prefix(
    checkpoint_uri: str,
    lineage: CheckpointLineage,
    gate_report: dict,
    settings: S4Settings | None = None,
    client=None,
    checkpoint_name: str | None = None,
    manifest_sha256: str | None = None,
    register: bool = True,
) -> dict[str, str]:
    """Promote a raw-prefix checkpoint after its comparison gate passes.

    The GAP-14 seam the fine-tuning pipeline calls: the TrainJob's raw
    ``s3://bucket/checkpoints/<base>/<name>`` prefix is copied to the
    gated serving prefix (``models/<base>/osft/<name>``) and registered
    with lineage — only when the gate report passed, exactly like the
    local-directory ``sync_checkpoint``. No local staging: the pipeline's
    promote step never holds the ~13GB of weights. Skips the copy when
    the destination is already staged (retry-safe) but still attempts
    registration. Returns ``{s3_url: source_uri}``.
    """
    settings = settings or S4Settings.from_env()
    client = client or s4_client(settings)
    source_bucket, source_prefix = parse_s3_uri(checkpoint_uri)
    checkpoint_name = checkpoint_name or source_prefix.rstrip("/").split("/")[-1]
    evaluation_score = parse_gate_report(gate_report)

    source_keys = _list_keys_bounded(client, source_bucket, source_prefix)
    if f"{source_prefix}/{COMPLETE_MARKER}" not in source_keys:
        raise ModelSyncError(
            f"no completed checkpoint at {checkpoint_uri} "
            f"({COMPLETE_MARKER} marker missing: partial upload or wrong URI)"
        )

    ensure_bucket(client, settings.bucket)
    destination_prefix = checkpoint_s3_prefix(lineage.base_model, checkpoint_name)
    s3_url = f"s3://{settings.bucket}/{destination_prefix}"

    if manifest_sha256 is not None:
        from bootstrap.eval_checkpoint import verified_manifest, verify_objects

        _, files = verified_manifest(client, checkpoint_uri, manifest_sha256)
        verify_objects(client, source_bucket, source_prefix, files)

    if _staged(client, settings.bucket, destination_prefix):
        logger.info("checkpoint already staged in S4; ensuring registry registration")
        if manifest_sha256 is not None:
            verified_manifest(client, s3_url, manifest_sha256)
            verify_objects(client, settings.bucket, destination_prefix, files)
        if register:
            _register_mlflow(lineage, s3_url, evaluation_score)
        return {s3_url: "(already staged)"}

    _copy_checkpoint(
        client, source_bucket, source_prefix, source_keys, settings.bucket, destination_prefix
    )
    if manifest_sha256 is not None:
        verified_manifest(client, s3_url, manifest_sha256, complete=False)
        verify_objects(client, settings.bucket, destination_prefix, files)
    client.put_object(
        Bucket=settings.bucket, Key=f"{destination_prefix}/{COMPLETE_MARKER}", Body=b""
    )
    if register:
        _register_mlflow(lineage, s3_url, evaluation_score)
    return {s3_url: checkpoint_uri}


def _copy_checkpoint(
    client, source_bucket, source_prefix, source_keys, destination_bucket, destination_prefix
) -> None:
    copied = 0
    for key in sorted(source_keys):
        if key == f"{source_prefix}/{COMPLETE_MARKER}":
            continue
        destination_key = f"{destination_prefix}/{key.removeprefix(source_prefix + '/')}"
        logger.info("transferring checkpoint object %s", destination_key)
        with closing(client.get_object(Bucket=source_bucket, Key=key)["Body"]) as source:
            client.upload_fileobj(
                source, destination_bucket, destination_key, Config=CHECKPOINT_COPY_UPLOAD_CONFIG
            )
        copied += 1
    logger.info("checkpoint copied: %d objects to %s", copied, destination_prefix)
