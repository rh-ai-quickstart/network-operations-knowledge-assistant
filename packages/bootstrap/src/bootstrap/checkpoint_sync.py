"""Eval-gated OSFT checkpoint staging and lineage-tagged registry promotion.

This is the promotion seam the POC step-4/step-5 chain calls into (GAP-03):
a tuned checkpoint is only staged to S4 and registered in the platform
MLflow when its composite eval-gate report (``evals-gate --output``) has
passed, and every MLflow version it creates carries the lineage metadata
step-5 checks demand: base model, training algorithm, training data,
training samples, evaluation score.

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

    def to_tags(self, evaluation_score: float) -> dict[str, str]:
        """Lineage as string tags, with the gate's composite score attached."""
        return {
            "base_model": self.base_model,
            "training_algorithm": self.training_algorithm,
            "training_data": self.training_data,
            "training_samples": str(self.training_samples),
            "evaluation_score": f"{evaluation_score:.4f}",
        }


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
