"""Exercise the TelecomQA promotion gate through its CLI."""

import json
import subprocess
import sys
from uuid import UUID

import pytest

RUN_ID = str(UUID(int=42))
CHECKPOINT_DIGEST = "a" * 64
BASE_MODEL = "example/platform-model"
BASE_REVISION = "1" * 40
SAMPLE_COUNT = 5
RAG_FLOOR = 4


def write_json(path, document):
    path.write_text(json.dumps(document), encoding="utf-8")


def evidence_for(phase, correct_count):
    evidence = {
        "phase": phase,
        "job_id": f"{phase}-evaluation",
        "correct_count": correct_count,
        "accuracy": correct_count / SAMPLE_COUNT,
        "sample_count": SAMPLE_COUNT,
    }
    if phase in {"candidate", "rag"}:
        evidence.update(run_id=RUN_ID, candidate_manifest_sha256=CHECKPOINT_DIGEST)
    return evidence


def run_gate(directory, mode, *evidence, demo_min_correct=None):
    candidate_path = directory / "candidate.json"
    receipt_path = directory / "receipt.json"
    write_json(
        candidate_path,
        {
            "run_id": RUN_ID,
            "raw_uri": f"s3://models/checkpoints/example_platform-model/pipeline-{RUN_ID}",
            "manifest_sha256": CHECKPOINT_DIGEST,
            "base_model": BASE_MODEL,
            "base_revision": BASE_REVISION,
        },
    )
    command = [
        sys.executable,
        "-m",
        "evals.telecom_gate",
        "--candidate",
        str(candidate_path),
        "--mode",
        mode,
        "--output",
        str(receipt_path),
    ]
    if demo_min_correct is not None:
        command.extend(["--demo-min-correct", str(demo_min_correct)])
    for index, evidence_document in enumerate(evidence):
        evidence_path = directory / f"evidence-{index}.json"
        write_json(evidence_path, evidence_document)
        command.extend(["--evidence", str(evidence_path)])
    invocation = subprocess.run(command, capture_output=True, text=True, check=False)
    return invocation, receipt_path


@pytest.mark.parametrize(
    ("candidate_correct", "rag_correct", "base_correct", "exit_code", "status"),
    [
        pytest.param(RAG_FLOOR, RAG_FLOOR, RAG_FLOOR, 0, "pass", id="rag-floor-and-base-tie"),
        pytest.param(RAG_FLOOR, RAG_FLOOR - 1, RAG_FLOOR - 1, 1, "reject", id="below-rag-floor"),
        pytest.param(RAG_FLOOR + 1, RAG_FLOOR, RAG_FLOOR + 1, 1, "reject", id="rag-below-base"),
        pytest.param(RAG_FLOOR - 1, RAG_FLOOR, RAG_FLOOR, 1, "reject", id="candidate-below-base"),
    ],
)
def test_enforce_scores(tmp_path, candidate_correct, rag_correct, base_correct, exit_code, status):
    invocation, receipt_path = run_gate(
        tmp_path,
        "enforce",
        evidence_for("candidate", candidate_correct),
        evidence_for("rag", rag_correct),
        evidence_for("base", base_correct),
    )

    assert invocation.returncode == exit_code, invocation.stderr
    assert json.loads(receipt_path.read_text(encoding="utf-8"))["status"] == status


@pytest.mark.parametrize(
    ("minimum", "expected_minimum", "target_met"),
    [(None, 2, True), (3, 3, False), (0, 0, True)],
)
def test_report_targets_are_advisory(tmp_path, minimum, expected_minimum, target_met):
    invocation, receipt_path = run_gate(
        tmp_path, "report", evidence_for("candidate", 2), demo_min_correct=minimum
    )

    assert invocation.returncode == 0, invocation.stderr
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert receipt["status"] == "report"
    assert receipt["passed"] is False
    assert receipt["demo_min_correct"] == expected_minimum
    assert receipt["demo_target_met"] is target_met


def test_report_rejects_target_above_sample_count(tmp_path):
    invocation, _ = run_gate(
        tmp_path, "report", evidence_for("candidate", 2), demo_min_correct=SAMPLE_COUNT + 1
    )

    assert invocation.returncode != 0


def test_enforce_requires_base_evidence(tmp_path):
    invocation, _ = run_gate(
        tmp_path,
        "enforce",
        evidence_for("candidate", RAG_FLOOR),
        evidence_for("rag", RAG_FLOOR),
    )

    assert invocation.returncode != 0


@pytest.mark.parametrize(
    "contradiction",
    [
        pytest.param({"run_id": str(UUID(int=43))}, id="different-run"),
        pytest.param({"candidate_manifest_sha256": "b" * 64}, id="different-checkpoint"),
        pytest.param({"accuracy": (RAG_FLOOR + 1) / SAMPLE_COUNT}, id="inconsistent-accuracy"),
        pytest.param({"job_id": "candidate-evaluation"}, id="reused-job"),
        pytest.param(
            {"sample_count": 50, "correct_count": 40, "accuracy": 0.8},
            id="old-fifty-question-score",
        ),
    ],
)
def test_enforce_rejects_contradictory_evidence(tmp_path, contradiction):
    rag_evidence = evidence_for("rag", RAG_FLOOR)
    rag_evidence.update(contradiction)

    invocation, _ = run_gate(
        tmp_path,
        "enforce",
        evidence_for("candidate", RAG_FLOOR),
        rag_evidence,
        evidence_for("base", RAG_FLOOR),
    )

    assert invocation.returncode != 0
