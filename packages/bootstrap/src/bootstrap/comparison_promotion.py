"""Admit only the checkpoint named by a successful three-way gate."""

import hashlib
import json
import math
import os
from pathlib import Path
from uuid import UUID

from common.checkpoint_manifest import COMMIT_PATTERN, SHA256_PATTERN
from common.evaluation_policy import COMPOSITE_FLOORS, DEMO_RUBRIC, RUBRICS, STRICT_RUBRIC
from common.mlflow import MlflowRegistryError, find_model_version
from common.s4 import S4Settings, mirror_pipeline_receipt, s4_client
from common.telecom_gate import validate_admission

from bootstrap.checkpoint_sync import (
    CheckpointGateError,
    CheckpointLineage,
    parse_s3_uri,
    sync_checkpoint_from_prefix,
)
from bootstrap.eval_checkpoint import verified_manifest

POLICY = "noka-three-way-v1"
LEGS = {"base", "osft", "osft-rag"}
BASELINE_CHECKS = {
    "osft_vs_base.correctness",
    "osft_vs_base.refusal",
    "osft_vs_base.contrast",
    "osft-rag_vs_osft.correctness",
    "osft-rag_vs_osft.refusal",
    "osft-rag_vs_osft.contrast",
    "osft.telecom_qa",
    "osft.oranbench_qa",
}
ABSOLUTE_CHECKS = {
    "osft.correctness",
    "osft-rag.correctness",
    "osft-rag.refusal",
    "osft-rag.faithfulness",
    "composite",
}
REQUIRED_CHECKS = BASELINE_CHECKS | ABSOLUTE_CHECKS


def validate_comparison(
    report, candidate, run_id: str, uri: str, base_model: str, checkpoint_run_id: str | None = None
) -> str:
    # The checkpoint prefix normally belongs to this run; with in-place
    # reuse it belongs to the declared origin run instead.
    owner = checkpoint_run_id or run_id
    if str(UUID(run_id)) != run_id or str(UUID(owner)) != owner:
        raise CheckpointGateError("run ids must be lowercase, hyphenated UUIDs")
    if uri.rsplit("/", 1)[-1] != f"pipeline-{owner}":
        raise CheckpointGateError("checkpoint URI must belong to the exact run")
    bucket, prefix = parse_s3_uri(uri)
    if not bucket or prefix.rpartition("/")[0].rsplit("/", 1)[-1] != base_model.replace("/", "_"):
        raise CheckpointGateError("checkpoint URI must match the expected base model")
    if not isinstance(report, dict) or not isinstance(candidate, dict):
        raise CheckpointGateError("expected comparison and candidate JSON objects")
    identity = (run_id, uri)
    if (report.get("run_id"), report.get("candidate_uri")) != identity:
        raise CheckpointGateError("comparison report run or checkpoint mismatch")
    if (candidate.get("run_id"), candidate.get("raw_uri")) != identity:
        raise CheckpointGateError("candidate artifact run or checkpoint mismatch")
    if report.get("base_model") != base_model or candidate.get("base_model") != base_model:
        raise CheckpointGateError("comparison base model mismatch")
    revision = candidate.get("base_revision")
    if not isinstance(revision, str) or not COMMIT_PATTERN.fullmatch(revision):
        raise CheckpointGateError("comparison requires a pinned base revision")
    if report.get("base_revision") != revision:
        raise CheckpointGateError("comparison base revision mismatch")
    digest = candidate.get("manifest_sha256")
    if not isinstance(digest, str) or not SHA256_PATTERN.fullmatch(digest):
        raise CheckpointGateError("comparison requires a checkpoint manifest digest")
    if report.get("candidate_manifest_sha256") != digest:
        raise CheckpointGateError("comparison checkpoint manifest digest mismatch")
    _require_pass(report, candidate)
    return digest


def _require_pass(report: dict, candidate: dict) -> None:
    if report.get("schema_version") != 1 or candidate.get("schema_version") != 1:
        raise CheckpointGateError("unsupported comparison schema")
    if (report.get("policy"), report.get("status")) != (POLICY, "pass"):
        raise CheckpointGateError("comparison gate did not pass")
    if report.get("passed") is not True or report.get("errors") != []:
        raise CheckpointGateError("comparison gate has errors or a conflicting verdict")
    legs = report.get("legs")
    if not isinstance(legs, dict) or set(legs) != LEGS:
        raise CheckpointGateError("comparison missing leg scores")
    rubric = RUBRICS.get(os.getenv("EVAL_QUALITY_PROFILE", "strict"))
    if rubric is None or report.get("rubric_version", STRICT_RUBRIC) != rubric:
        raise CheckpointGateError("comparison gate rubric differs from the configured profile")
    _require_checks(report, rubric)
    composite = report.get("composite")
    if (
        type(composite) not in (int, float)
        or not math.isfinite(composite)
        or not COMPOSITE_FLOORS[rubric] <= composite <= 1
    ):
        raise CheckpointGateError("comparison report has invalid composite")
    inputs_digest = report.get("inputs_sha256")
    if not isinstance(inputs_digest, str) or not SHA256_PATTERN.fullmatch(inputs_digest):
        raise CheckpointGateError("comparison report has invalid input identity")


def _require_checks(report: dict, rubric: str) -> None:
    required = ABSOLUTE_CHECKS if rubric == DEMO_RUBRIC else REQUIRED_CHECKS
    checks = report.get("checks")
    if not isinstance(checks, list) or len(checks) != len(required):
        raise CheckpointGateError("comparison report has missing or failing checks")
    actual_checks = {
        check.get("name")
        for check in checks
        if isinstance(check, dict)
        and isinstance(check.get("name"), str)
        and check.get("pass") is True
    }
    if actual_checks != required:
        raise CheckpointGateError("comparison report has missing or failing checks")


def promote_comparison(args) -> str:
    gate_bytes = Path(args.gate_report).read_bytes()
    report = json.loads(gate_bytes)
    candidate = json.loads(Path(args.candidate).read_bytes())
    uri = args.checkpoint_s3_uri
    eval_hub = getattr(args, "require_eval_hub", False)
    if eval_hub:
        digest = validate_admission(report, candidate, args.run_id, uri, args.base_model)
        if not SHA256_PATTERN.fullmatch(digest) or str(UUID(args.run_id)) != args.run_id:
            raise CheckpointGateError("invalid candidate digest or evaluation run ID")
    else:
        digest = validate_comparison(
            report, candidate, args.run_id, uri, args.base_model, args.checkpoint_run_id
        )
    if args.registry_required and not all(
        os.environ.get(name) for name in ("MLFLOW_TRACKING_URI", "MLFLOW_WORKSPACE")
    ):
        raise MlflowRegistryError("required registry configuration is missing")
    lineage = CheckpointLineage(
        base_model=args.base_model,
        training_data=candidate["training_dataset_uri"],
        training_samples=candidate["training_samples"],
        parent_checkpoint=candidate["parent_checkpoint"],
    )
    settings = S4Settings.from_env()
    client = s4_client(settings)
    staged = sync_checkpoint_from_prefix(
        uri,
        lineage,
        report,
        settings=settings,
        client=client,
        manifest_sha256=digest,
        checkpoint_name=f"pipeline-{args.run_id}" if eval_hub else None,
        register=args.registry_required,
    )
    destination = next(iter(staged))
    verified_manifest(client, destination, digest)
    version = _registry_version(args.base_model, destination) if args.registry_required else None
    payload = _write_receipt(
        args, candidate, digest, destination, hashlib.sha256(gate_bytes).hexdigest(), version
    )
    mirror_pipeline_receipt(
        args.run_id, "promotion.json", payload, client=client, settings=settings
    )
    return destination


def _registry_version(base_model: str, destination: str) -> str:
    name = os.environ.get("MLFLOW_CHECKPOINT_MODEL_NAME", f"{base_model.split('/')[-1]}-osft")
    version = find_model_version(name=name, source=destination)
    if not version or not version.get("version"):
        raise MlflowRegistryError("required registry version could not be verified")
    return str(version["version"])


def _write_receipt(
    args, candidate: dict, digest: str, destination: str, gate_digest: str, version: str | None
) -> bytes:
    output = Path(args.promotion_output)
    output.parent.mkdir(parents=True, exist_ok=True)
    receipt = {
        "schema_version": 1,
        "run_id": args.run_id,
        "base_model": args.base_model,
        "base_revision": candidate["base_revision"],
        "gate_sha256": gate_digest,
        "candidate_manifest_sha256": digest,
        "promoted_checkpoint_uri": destination,
        "registry": {"required": args.registry_required, "version": version},
    }
    pending = output.with_suffix(output.suffix + ".tmp")
    payload = (json.dumps(receipt, sort_keys=True) + "\n").encode("utf-8")
    pending.write_bytes(payload)
    pending.replace(output)
    return payload
