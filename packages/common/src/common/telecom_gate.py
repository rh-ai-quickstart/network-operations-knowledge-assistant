"""Receipt contract shared by the Eval Hub gate and checkpoint promotion."""

BENCHMARK_ID = "telecom-qa"
PROVIDER_NAME = "NOKA Telecom QA"
METRICS = ("accuracy", "correct_count", "sample_count")
SAMPLE_COUNT = 5
DEFAULT_DEMO_MIN_CORRECT = 2
# Four correct answers is the smallest five-question score that meets 70%.
PASS_CORRECT_COUNT = 4
POLICY = "noka-telecom-qa-v2"
GATE_PHASES = {"base", "candidate", "rag"}
REPORT_PHASES = {"candidate"}
# The provider runtime executes the bundled adapter from the noka-evals image.
PROVIDER_ENTRYPOINT = ("/app/.venv/bin/python", "-m", "evals.telecom_adapter")


def provider_definition(image: str) -> dict:
    """Eval Hub provider payload for the digest-pinned noka-evals image.

    Single source of truth: the in-cluster gate jobs and the deploying
    operator's registration call must agree on the provider identity.
    """
    return {
        "name": PROVIDER_NAME,
        "description": (
            f"NOKA accuracy on a seeded random sample of {SAMPLE_COUNT} GSMA TeleQnA questions"
        ),
        "runtime": {
            "k8s": {
                "image": image,
                "entrypoint": list(PROVIDER_ENTRYPOINT),
                "cpu_request": "100m",
                "memory_request": "256Mi",
                "cpu_limit": "1",
                "memory_limit": "512Mi",
            }
        },
        "benchmarks": [
            {
                "id": BENCHMARK_ID,
                "name": PROVIDER_NAME,
                "category": "general",
                "metrics": list(METRICS),
                "primary_score": {"metric": "accuracy", "lower_is_better": False},
            }
        ],
    }


def validate_demo_min_correct(minimum: int) -> int:
    if type(minimum) is not int or not 0 <= minimum <= SAMPLE_COUNT:
        raise ValueError(
            f"Demo minimum correct answers must be an integer from 0 to {SAMPLE_COUNT}"
        )
    return minimum


def correct_count(score: dict) -> int:
    count = score["correct_count"]
    if type(count) not in (float, int) or not 0 <= count <= SAMPLE_COUNT or count != int(count):
        raise ValueError("Invalid correct answer count")
    accuracy = score["accuracy"]
    if (
        score["sample_count"] != SAMPLE_COUNT
        or type(accuracy) not in (float, int)
        or accuracy != count / SAMPLE_COUNT
    ):
        raise ValueError("Telecom QA score disagrees with the sample counts")
    if not isinstance(score.get("job_id"), str) or not score["job_id"]:
        raise ValueError("Missing Eval Hub job ID")
    return int(count)


def gate_status(scores: dict, mode: str) -> str:
    phases = {"report": REPORT_PHASES, "enforce": GATE_PHASES}[mode]
    if set(scores) != phases:
        raise ValueError("Telecom QA evidence does not match the gate mode")
    if len({score["job_id"] for score in scores.values()}) != len(scores):
        raise ValueError("Each benchmark phase requires a distinct Eval Hub job")
    counts = {phase: correct_count(score) for phase, score in scores.items()}
    if mode == "report":
        return "report"
    if counts["candidate"] >= counts["base"] and counts["rag"] >= max(
        counts["base"], PASS_CORRECT_COUNT
    ):
        return "pass"
    return "reject"


def validate_admission(
    report: dict, candidate: dict, run_id: str, uri: str, base_model: str
) -> str:
    if report["policy"] != POLICY or report["mode"] != "enforce":
        raise ValueError("Promotion requires an enforced Telecom QA receipt")
    if report["status"] != "pass" or report["passed"] is not True:
        raise ValueError("Telecom QA gate did not pass")
    if candidate["run_id"] != run_id or candidate["raw_uri"] != uri:
        raise ValueError("Candidate does not belong to the requested evaluation")
    if candidate["base_model"] != base_model:
        raise ValueError("Candidate base model mismatch")
    if any(
        report[field] != candidate[field]
        for field in (
            "run_id",
            "raw_uri",
            "base_model",
            "base_revision",
            "manifest_sha256",
        )
    ):
        raise ValueError("Gate receipt does not match the candidate")
    if gate_status(report["scores"], "enforce") != "pass":
        raise ValueError("Telecom QA scores do not pass the promotion gate")
    return candidate["manifest_sha256"]
