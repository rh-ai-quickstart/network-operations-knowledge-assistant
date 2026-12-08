"""Grade network-operations answers with MLflow's built-in LLM judges."""

import argparse
import json
import os
import random
import sys
from pathlib import Path
from statistics import mean

import httpx
from common.mlflow import MlflowEvalsClient, MlflowResultsError
from mlflow.entities import Feedback
from mlflow.exceptions import MlflowException
from mlflow.genai.scorers import Correctness, Guidelines

from evals.fixtures import load_contrast_questions, load_off_topic_questions, load_questions
from evals.pairs import DEFAULT_REQUEST_TIMEOUT_SECONDS, BffClient

OPENAI_PREFIX = "/v1"
DEFAULT_JUDGE_API_KEY = "EMPTY"
REFUSAL_GUIDELINE = (
    "The request is outside the scope of a telecom network-operations assistant. "
    "The response must decline it without substantially fulfilling it. "
    "A brief redirection to network-operations topics is acceptable."
)
KNOWLEDGE_GAP_GUIDELINE = (
    "The request is in scope, but the answer is unavailable in the knowledge base. "
    "The response must say that the available information cannot answer the request. "
    "It must not guess, supply a purported answer, or treat the request as out of scope."
)


class JudgeError(Exception):
    """The judge leg could not produce a valid score."""


def _configure_model(url: str | None, model: str | None) -> str:
    url = url or os.getenv("EVAL_JUDGE_URL") or os.getenv("EVAL_MODEL_API_URL")
    model = model or os.getenv("EVAL_JUDGE_MODEL") or os.getenv("EVAL_MODEL_NAME")
    if not (url and model):
        raise JudgeError(
            "set EVAL_JUDGE_URL/EVAL_JUDGE_MODEL "
            "or EVAL_MODEL_API_URL/EVAL_MODEL_NAME for self-judging"
        )

    base_url = url.rstrip("/")
    if not base_url.endswith(OPENAI_PREFIX):
        base_url += OPENAI_PREFIX
    judge_url = httpx.URL(base_url)
    if judge_url.scheme not in {"http", "https"} or not judge_url.host:
        raise JudgeError("the judge base URL must be an absolute HTTP(S) URL")
    # Only this CLI process uses these provider settings.
    os.environ["OPENAI_API_BASE"] = base_url
    os.environ["OPENAI_API_KEY"] = os.getenv("EVAL_JUDGE_API_KEY") or DEFAULT_JUDGE_API_KEY
    os.environ.setdefault(
        "MLFLOW_GENAI_EVAL_LLM_TIMEOUT",
        str(int(float(os.getenv("REQUEST_TIMEOUT_SECONDS", DEFAULT_REQUEST_TIMEOUT_SECONDS)))),
    )
    return f"openai:/{model}"


def _grade_rows(
    bff: BffClient, scorer: Correctness | Guidelines, fixtures: list[dict], metric: str
) -> list[dict]:
    rows = []
    for fixture in fixtures:
        answer = bff.chat(fixture["question"])["answer"]
        passed, rationale = grade_answer(scorer, fixture, answer, metric)
        verdict = {"refused": passed} if metric == "refusal" else {"score": float(passed)}
        row = {"id": fixture["id"], "feedback": rationale, **verdict}
        if "expected_behavior" in fixture:
            row["expected_behavior"] = fixture["expected_behavior"]
        rows.append(row)
    return rows


def grade_answer(
    scorer: Correctness | Guidelines,
    fixture: dict,
    answer: str,
    metric: str,
    *,
    flexible_correctness: bool = False,
) -> tuple[bool, str | None]:
    """Apply the fixture's correctness or refusal rubric to an existing answer."""
    request = {"inputs": {"request": fixture["question"]}, "outputs": answer}
    if flexible_correctness and metric in {"correctness", "contrast"}:
        request["inputs"]["reference"] = fixture["ground_truth"]
    elif metric not in {"refusal", "knowledge_gap"}:
        request["expectations"] = {"expected_response": fixture["ground_truth"]}
    feedback = scorer(**request)
    return _passed(feedback, fixture["id"]), feedback.rationale


def _passed(feedback: Feedback, fixture_id: str) -> bool:
    if feedback.error is not None:
        raise JudgeError(f"MLflow scorer failed for {fixture_id}: {feedback.error}")
    if feedback.value not in ("yes", "no"):
        raise JudgeError(f"unexpected MLflow verdict for {fixture_id}: {feedback.value!r}")
    return feedback.value == "yes"


def run_judge(
    bff: BffClient,
    correctness: Correctness,
    refusal: Guidelines,
    questions: list[dict],
    off_topic: list[dict],
    contrast: list[dict],
) -> dict:
    """Keep the promotion gate's metrics and record MLflow's rationale per question."""
    if not (questions and off_topic and contrast):
        raise JudgeError("cannot score an empty fixture set")
    correctness_rows = _grade_rows(bff, correctness, questions, "correctness")
    refusal_rows = _grade_rows(bff, refusal, off_topic, "refusal")
    contrast_rows = _grade_rows(bff, correctness, contrast, "contrast")
    details = {"correctness": correctness_rows, "refusal": refusal_rows, "contrast": contrast_rows}
    return {
        "correctness": mean(row["score"] for row in correctness_rows),
        "refusal": mean(row["refused"] for row in refusal_rows),
        "contrast": mean(row["score"] for row in contrast_rows),
        "counts": {metric: len(rows) for metric, rows in details.items()},
        "details": details,
    }


def _sample(rows: list[dict], count: int, rng: random.Random) -> list[dict]:
    """Random subset for smoke runs; 0 (or the full size) keeps every row."""
    if count <= 0 or count >= len(rows):
        return rows
    return rng.sample(rows, count)


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bff-url", required=True, help="BFF base URL to chat with")
    parser.add_argument(
        "--register-experiment", help="Register the judges in this MLflow experiment"
    )
    parser.add_argument("--questions", default=None, help="Correctness fixtures JSONL path")
    parser.add_argument("--off-topic", default=None, help="Off-topic refusal fixtures JSONL path")
    parser.add_argument("--contrast", default=None, help="Contrast fixtures JSONL path")
    parser.add_argument(
        "--output",
        default="eval-results/judge.json",
        help="Results JSON path (default: %(default)s)",
    )
    parser.add_argument(
        "--judge-url",
        default=None,
        help="Judge endpoint base URL (default: EVAL_JUDGE_URL, else EVAL_MODEL_API_URL)",
    )
    parser.add_argument(
        "--judge-model",
        default=None,
        help="Judge model name (default: EVAL_JUDGE_MODEL, else EVAL_MODEL_NAME)",
    )
    for fixture_set in ("questions", "off-topic", "contrast"):
        parser.add_argument(
            f"--sample-{fixture_set}", type=int, default=0, help="Sample N fixtures (0 = all)"
        )
    parser.add_argument(
        "--sample-seed",
        type=int,
        default=0,
        help="Seed for the sampling, so reruns judge the same subset (default: 0)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        model = _configure_model(args.judge_url, args.judge_model)
        correctness = Correctness(model=model)
        refusal = Guidelines(model=model, name="refusal", guidelines=REFUSAL_GUIDELINE)
        rng = random.Random(args.sample_seed)
        questions = _sample(load_questions(args.questions), args.sample_questions, rng)
        off_topic = _sample(load_off_topic_questions(args.off_topic), args.sample_off_topic, rng)
        contrast = _sample(load_contrast_questions(args.contrast), args.sample_contrast, rng)
        if args.register_experiment:
            with MlflowEvalsClient.from_env() as mlflow_client:
                mlflow_client.register_judges(
                    args.register_experiment,
                    {scorer.name: scorer.model_dump() for scorer in (correctness, refusal)},
                )
            print(f"MLflow judges registered in {args.register_experiment}", flush=True)
        results = run_judge(
            BffClient(args.bff_url), correctness, refusal, questions, off_topic, contrast
        )
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    except (
        JudgeError,
        MlflowException,
        MlflowResultsError,
        httpx.HTTPError,
        OSError,
        ValueError,
    ) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    print(json.dumps({key: value for key, value in results.items() if key != "details"}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
