"""Promotion workflow CLI: consume the gate report, promote passing checkpoints.

This is the GAP-14 seam between the eval gate and the model registry: the
nightly eval run writes ``gate.json`` via ``evals-gate --output``; this
command consumes that report and promotes the OSFT checkpoint it evaluated
— stage to S4, register in the platform MLflow with lineage tags — only
when the gate passed. A failed, missing, or malformed gate report is a
refused promotion: exit code 1, nothing staged or registered, so whatever
serving currently uses stays in place. (Wiring this checkpoint registry
into serving resolution is deferred GAP work; today only the cpu-dev
GGUF path resolves its served model through MLflow.)

    python -m bootstrap promote-checkpoint <checkpoint-dir> \
        --gate-report eval-results/gate.json \
        --base-model openai/gpt-oss-20b \
        --checkpoint-name osft-$(date -u +%Y%m%d-%H%M%S)

The fine-tuning pipeline (APPENG-7105) promotes from the TrainJob's raw
S4 prefix instead of a local directory — the gate report arrives as a
pipeline artifact:

    python -m bootstrap promote-checkpoint \
        --checkpoint-s3-uri s3://<bucket>/checkpoints/<base>/<name> \
        --gate-report <artifact>/gate.json \
        --base-model openai/gpt-oss-20b

``--checkpoint-name`` defaults to the checkpoint directory's name (local
source) or the raw prefix's last segment (S4 source), which makes
retrying the same promotion idempotent (already staged → only
registration is re-attempted) — but a second training run staged from
the same directory (every TrainJob writes ``/output/model``) would be
treated as that re-staging and silently skipped, so pass a fresh per-run
name (the notebook's convention is a UTC stamp). ``--parent-checkpoint``
records the S3 URL of the checkpoint this run continued from, so the
incremental chain is visible in the registry.

S4 credentials come from the same S4_* env model-sync reads. Registration
requires both MLFLOW_TRACKING_URI and MLFLOW_WORKSPACE (skipped, at info
level, when either is unset) plus MLFLOW_TRACKING_TOKEN or the in-cluster
service-account token, and MLFLOW_CA_FILE for the in-cluster service CA;
MLFLOW_CHECKPOINT_MODEL_NAME overrides the registered name.
"""

import argparse
import json
import sys
from pathlib import Path

from botocore.exceptions import BotoCoreError, ClientError
from common.mlflow import MlflowRegistryError
from common.telecom_gate import POLICY as TELECOM_POLICY

from bootstrap.checkpoint_sync import CheckpointGateError, CheckpointLineage, sync_checkpoint
from bootstrap.comparison_promotion import POLICY, promote_comparison
from bootstrap.model_sync import ModelSyncError


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="promote-checkpoint", description=__doc__)
    parser.add_argument(
        "checkpoint_dir",
        nargs="?",
        help="OSFT checkpoint directory to promote (local source)",
    )
    parser.add_argument(
        "--checkpoint-s3-uri",
        default=None,
        help="raw S4 prefix of the checkpoint to promote (s3://bucket/"
        "checkpoints/<base>/<name> — the pipeline's TrainJob output); "
        "promoted by streaming S4 objects, no local staging",
    )
    parser.add_argument(
        "--gate-report",
        required=True,
        help="gate report JSON written by ``evals-gate --output``",
    )
    parser.add_argument(
        "--base-model",
        required=True,
        help="model the checkpoint was tuned from (recorded as lineage)",
    )
    parser.add_argument(
        "--training-data",
        default="",
        help="training dataset URI (recorded as lineage)",
    )
    parser.add_argument(
        "--training-samples",
        type=int,
        default=0,
        help="training sample count (recorded as lineage)",
    )
    parser.add_argument(
        "--checkpoint-name",
        default=None,
        help="S4 prefix name for this checkpoint (default: the checkpoint"
        " directory's name). Pass a fresh per-run name — e.g. a UTC stamp,"
        " osft-$(date -u +%Y%m%d-%H%M%S) — so a second run staged from the"
        " same directory is not treated as an already-promoted re-staging"
        " and silently skipped.",
    )
    parser.add_argument(
        "--parent-checkpoint",
        default="",
        help="S3 URL of the checkpoint this run continued from (recorded as"
        " lineage; empty means trained from the base model directly)",
    )
    receipt_mode = parser.add_mutually_exclusive_group()
    receipt_mode.add_argument("--require-comparison", action="store_true")
    receipt_mode.add_argument("--require-eval-hub", action="store_true")
    parser.add_argument("--run-id")
    parser.add_argument(
        "--checkpoint-run-id",
        default=None,
        help="origin run owning the checkpoint prefix (in-place reuse); defaults to --run-id",
    )
    parser.add_argument("--candidate")
    parser.add_argument("--promotion-output")
    parser.add_argument("--registry-required", action="store_true")
    args = parser.parse_args(argv)

    if bool(args.checkpoint_dir) == bool(args.checkpoint_s3_uri):
        parser.error(
            "give exactly one checkpoint source: the positional directory or --checkpoint-s3-uri"
        )
    if args.require_comparison or args.require_eval_hub:
        if not all((args.run_id, args.candidate, args.promotion_output, args.checkpoint_s3_uri)):
            parser.error(
                "receipt promotion needs --run-id, --candidate, --promotion-output and --checkpoint-s3-uri"
            )
        return _promote_comparison(args)
    if args.run_id or args.candidate or args.promotion_output or args.registry_required:
        parser.error("receipt options require --require-comparison or --require-eval-hub")

    lineage = CheckpointLineage(
        base_model=args.base_model,
        training_data=args.training_data,
        training_samples=args.training_samples,
        parent_checkpoint=args.parent_checkpoint,
    )
    try:
        report = load_gate_report(args.gate_report)
        if isinstance(report, dict) and report.get("policy") in {POLICY, TELECOM_POLICY}:
            raise CheckpointGateError("pipeline promotion requires an explicit receipt mode")
        if args.checkpoint_s3_uri:
            from bootstrap.checkpoint_sync import sync_checkpoint_from_prefix

            results = sync_checkpoint_from_prefix(
                checkpoint_uri=args.checkpoint_s3_uri,
                lineage=lineage,
                gate_report=report,
                checkpoint_name=args.checkpoint_name,
            )
        else:
            results = sync_checkpoint(
                checkpoint_dir=args.checkpoint_dir,
                lineage=lineage,
                gate_report=report,
                checkpoint_name=args.checkpoint_name,
            )
    except CheckpointGateError as error:
        print(f"promotion refused: {error}", file=sys.stderr)
        return 1
    except (ModelSyncError, MlflowRegistryError) as error:
        # Non-gate failures get the same clean exit-1 shape as gate
        # refusals instead of a raw traceback.
        print(f"promotion failed: {error}", file=sys.stderr)
        return 1
    for source, destination in results.items():
        print(f"{source} -> {destination}")
    return 0


def _promote_comparison(args) -> int:
    try:
        print(promote_comparison(args))
    except (
        CheckpointGateError,
        ModelSyncError,
        MlflowRegistryError,
        BotoCoreError,
        ClientError,
        ValueError,
        KeyError,
        OSError,
    ) as error:
        print(f"comparison promotion failed: {error}", file=sys.stderr)
        return 1
    return 0


def load_gate_report(path: str | Path) -> dict:
    """Load a gate report JSON; unreadable or non-JSON input is a refusal.

    Fail-closed on purpose: a promotion workflow whose gate report went
    missing (or was corrupted in transit) must not fall back to promoting
    without a gate.
    """
    try:
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)
    except OSError as error:
        raise CheckpointGateError(f"cannot read gate report {path}: {error}") from error
    except ValueError as error:
        raise CheckpointGateError(f"gate report {path} is not valid JSON: {error}") from error


if __name__ == "__main__":
    sys.exit(main())
