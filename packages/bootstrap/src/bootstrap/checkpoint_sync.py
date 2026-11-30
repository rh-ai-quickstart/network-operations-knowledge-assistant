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
from dataclasses import dataclass
from pathlib import Path

from bootstrap.mlflow_registry import find_model_version, register_model_version
from bootstrap.model_sync import COMPLETE_MARKER, ModelSyncError, upload_snapshot
from bootstrap.s4 import S4Settings, ensure_bucket, s4_client

logger = logging.getLogger(__name__)

DEFAULT_TRAINING_ALGORITHM = "osft"


class CheckpointGateError(Exception):
    """Checkpoint promotion refused (gate report missing, failed, or malformed)."""


@dataclass(frozen=True)
class CheckpointLineage:
    """Lineage metadata recorded as MLflow version tags (POC step-5 5.1)."""

    base_model: str
    training_algorithm: str = DEFAULT_TRAINING_ALGORITHM
    training_data: str = ""
    training_samples: int = 0
    # S3 URL of the checkpoint this run resumed from (GAP-05 incremental
    # chain); empty means the run trained from the base model directly.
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
    composite = report.get("composite")
    # bool is an int subclass; a bare true/false is not a composite score.
    if isinstance(composite, bool) or not isinstance(composite, (int, float)):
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
    """
    settings = settings or S4Settings.from_env()
    client = client or s4_client(settings)
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_name = checkpoint_name or checkpoint_dir.name
    evaluation_score = parse_gate_report(gate_report)

    if not checkpoint_dir.is_dir() or not any(checkpoint_dir.rglob("*")):
        raise ModelSyncError(f"checkpoint directory is missing or empty: {checkpoint_dir}")

    prefix = checkpoint_s3_prefix(lineage.base_model, checkpoint_name)
    ensure_bucket(client, settings.bucket)
    s3_url = f"s3://{settings.bucket}/{prefix}"

    if _staged(client, settings.bucket, prefix):
        logger.info("checkpoint already staged in S4; ensuring registry registration")
        _register_mlflow(lineage, s3_url, evaluation_score)
        return {s3_url: "(already staged)"}

    uploaded = upload_snapshot(client, settings.bucket, prefix, checkpoint_dir)
    logger.info("checkpoint staged: %d files at %s", len(uploaded), s3_url)
    _register_mlflow(lineage, s3_url, evaluation_score)
    return {s3_url: str(checkpoint_dir)}


def _staged(client, bucket: str, prefix: str) -> bool:
    """True when S4 already holds a complete copy of the checkpoint."""
    listed = client.list_objects_v2(Bucket=bucket, Prefix=prefix).get("Contents", [])
    return f"{prefix}/{COMPLETE_MARKER}" in {entry["Key"] for entry in listed}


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
    oldest-first and must sort chronologically — timestamped names
    (e.g. ``osft-20261201-0234``) satisfy this by construction.
    """
    settings = settings or S4Settings.from_env()
    client = client or s4_client(settings)
    parent_prefix = checkpoint_s3_prefix(base_model, "")
    listed = client.list_objects_v2(Bucket=settings.bucket, Prefix=parent_prefix).get(
        "Contents", []
    )
    names = {entry["Key"][len(parent_prefix) :].split("/")[0] for entry in listed}
    return sorted(
        name
        for name in names
        if f"{parent_prefix}{name}/{COMPLETE_MARKER}" in {entry["Key"] for entry in listed}
    )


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
