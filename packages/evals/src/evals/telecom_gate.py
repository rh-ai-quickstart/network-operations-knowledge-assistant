"""Publish the report-only evaluation or enforced Telecom QA gate receipt."""

import argparse
import json
from pathlib import Path

from common.s4 import mirror_pipeline_receipt
from common.telecom_gate import (
    DEFAULT_DEMO_MIN_CORRECT,
    POLICY,
    correct_count,
    gate_status,
    validate_demo_min_correct,
)


def make_receipt(
    candidate: dict,
    evidence: list[dict],
    mode: str,
    demo_min_correct: int = DEFAULT_DEMO_MIN_CORRECT,
) -> dict:
    scores = {}
    for result in evidence:
        phase = result["phase"]
        if phase in scores:
            raise ValueError(f"Duplicate evidence for {phase}")
        if phase != "base" and (
            result["run_id"] != candidate["run_id"]
            or result["candidate_manifest_sha256"] != candidate["manifest_sha256"]
        ):
            raise ValueError(f"Checkpoint identity mismatch for {phase}")
        scores[phase] = {
            key: result[key] for key in ("job_id", "accuracy", "correct_count", "sample_count")
        }
    status = gate_status(scores, mode)
    report = {
        **{
            key: candidate[key]
            for key in (
                "run_id",
                "raw_uri",
                "manifest_sha256",
                "base_model",
                "base_revision",
            )
        },
        "schema_version": 1,
        "policy": POLICY,
        "mode": mode,
        "status": status,
        "passed": status == "pass",
        "scores": scores,
    }
    if mode == "report":
        minimum = validate_demo_min_correct(demo_min_correct)
        report.update(
            demo_min_correct=minimum,
            demo_target_met=correct_count(scores["candidate"]) >= minimum,
        )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, action="append", default=[])
    parser.add_argument("--evidence-json", action="append", default=[])
    parser.add_argument("--mode", choices=("report", "enforce"), required=True)
    parser.add_argument("--demo-min-correct", type=int, default=DEFAULT_DEMO_MIN_CORRECT)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    candidate = json.loads(args.candidate.read_bytes())
    evidence = [json.loads(path.read_bytes()) for path in args.evidence]
    evidence.extend(json.loads(score) for score in args.evidence_json if score)
    report = make_receipt(candidate, evidence, args.mode, args.demo_min_correct)
    payload = (json.dumps(report, sort_keys=True) + "\n").encode()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(payload)
    mirror_pipeline_receipt(report["run_id"], "gate.json", payload)
    print(payload.decode().strip())
    return int(report["status"] == "reject")


if __name__ == "__main__":
    raise SystemExit(main())
