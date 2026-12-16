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
from mlflow.genai.judges import is_grounded
from mlflow.genai.scorers import Correctness, Guidelines

from evals.fixtures import load_contrast_questions, load_off_topic_questions, load_questions
from evals.pairs import DEFAULT_REQUEST_TIMEOUT_SECONDS, BffClient

OPENAI_PREFIX = "/v1"
DEFAULT_JUDGE_API_KEY = "EMPTY"
REFERENCE_SOURCE = "fixture ground truth"
# How many chunks a fresh /api/retrieve contributes to the evidence pack.
EVIDENCE_TOP_K = 10
COVERAGE_GUIDELINE_TEMPLATE = (
    "The response must cover every one of these required facts: {facts}. "
    "A fact counts as covered when the response states it or something plainly "
    "equivalent; paraphrase is fine. Do not fail the response for omitting "
    "content beyond these facts, and do not fail it for extra detail."
)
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
    if not base_url.endswith(OPENAI_PREFIX) and not base_url.endswith("/openai"):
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


def _reference_evidence(fixture: dict) -> dict:
    return {"source": REFERENCE_SOURCE, "state": "reference", "quote": fixture["ground_truth"]}


def coverage_guidelines(fixture: dict) -> str:
    """A per-fixture guideline listing the must_mention facts as the coverage bar."""
    facts = ", ".join(f'"{fact}"' for fact in fixture["must_mention"])
    return COVERAGE_GUIDELINE_TEMPLATE.format(facts=facts)


def evidence_pack(
    fixture: dict, citations: list[dict], contexts: list[str] | None = None
) -> list[dict]:
    """Evidence for the groundedness leg: citation cards, retrieved chunks, ground truth.

    The BFF returns one card per source runbook — ``quote`` is its best chunk,
    ``consulted`` marks retrieved-but-unreferenced "may also relate" sources.
    The card quotes alone are too thin: answers legitimately draw on chunks
    beyond each document's best quote, and the chat flow retrieves multi-hop,
    so a fresh retrieve for the same question plus the fixture's ground truth
    complete the evidence.
    """
    sources = [
        {
            "source": citation.get("filename") or citation.get("file_id") or "unknown",
            "state": "may-relate" if citation.get("consulted") else "cited",
            "quote": citation.get("quote"),
        }
        for citation in citations
    ]
    sources += [
        {"source": f"retrieved chunk {index}", "state": "retrieved", "quote": context}
        for index, context in enumerate(contexts or [])
    ]
    sources.append(_reference_evidence(fixture))
    return [source for source in sources if source["quote"]]


def _is_serving_failure(response: dict) -> bool:
    """Return True when the BFF reported degraded deps or returned no answer."""
    deps = response.get("deps")
    if isinstance(deps, dict) and deps.get("status") not in (None, "ok"):
        return True
    return not (response.get("answer") or "").strip()


def _grade_rows(
    bff: BffClient,
    scorer: Correctness | Guidelines,
    fixtures: list[dict],
    metric: str,
    *,
    knowledge_gap: Guidelines | None = None,
) -> list[dict]:
    rows = []
    gap_scorer = knowledge_gap
    for index, fixture in enumerate(fixtures, start=1):
        response = bff.chat(fixture["question"])
        serving_failure = _is_serving_failure(response)
        if serving_failure:
            passed = False
            rationale = "serving failure (degraded or empty BFF response)"
        elif fixture.get("unanswerable") and metric == "correctness":
            if gap_scorer is None:
                gap_scorer = Guidelines(
                    model=scorer.model, name="knowledge_gap", guidelines=KNOWLEDGE_GAP_GUIDELINE
                )
            passed, rationale = grade_answer(
                gap_scorer, fixture, response["answer"], "knowledge_gap"
            )
        else:
            evidence = None
            if metric in {"correctness", "contrast"}:
                contexts = bff.retrieve(fixture["question"], top_k=EVIDENCE_TOP_K)
                evidence = evidence_pack(fixture, response.get("citations") or [], contexts)
            passed, rationale = grade_answer(
                scorer, fixture, response["answer"], metric, evidence=evidence
            )
        # One progress line per graded fixture: the in-cluster Job's logs (and
        # any local run's console) then show results as they land instead of
        # only when the final JSON is written.
        verdict = "serving_failure" if serving_failure else ("pass" if passed else "fail")
        print(f"[judge] {metric} {fixture['id']}: {verdict} ({index}/{len(fixtures)})", flush=True)
        verdict_value = {"refused": passed} if metric == "refusal" else {"score": float(passed)}
        row = {"id": fixture["id"], "feedback": rationale, **verdict_value}
        if serving_failure:
            row["serving_failure"] = True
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
    evidence: list[dict] | None = None,
) -> tuple[bool, str | None]:
    """Apply the fixture's rubric to an existing answer.

    Correctness and contrast grade two legs: the answer must cover every
    ``must_mention`` fact (a per-fixture Guidelines rubric — the builtin
    Correctness prompt misreads bare fact fragments as an answer to grade
    against the whole question), and — when ``evidence`` is supplied — every
    claim in the answer must be grounded in the retrieved material or the
    fixture's ground truth. Grading against the full ground-truth prose is
    gone: it failed terse answers that omit explanatory clauses while every
    required fact was present.
    """
    request = {"inputs": {"request": fixture["question"]}, "outputs": answer}
    strict = metric in {"correctness", "contrast"} and not flexible_correctness
    if strict:
        coverage = Guidelines(
            model=scorer.model, name="coverage", guidelines=coverage_guidelines(fixture)
        )
        feedback = coverage(**request)
    else:
        if flexible_correctness and metric in {"correctness", "contrast"}:
            request["inputs"]["reference"] = fixture["ground_truth"]
        feedback = scorer(**request)
    passed = _passed(feedback, fixture["id"])
    rationale = feedback.rationale
    if strict and evidence is not None:
        grounding = is_grounded(
            request=fixture["question"],
            response=answer,
            context=evidence,
            model=scorer.model,
        )
        grounded = _passed(grounding, fixture["id"])
        passed = passed and grounded
        rationale = f"coverage: {rationale} | grounding: {grounding.rationale}"
    return passed, rationale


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
    *,
    knowledge_gap: Guidelines | None = None,
) -> dict:
    """Keep the promotion gate's metrics and record MLflow's rationale per question."""
    if not (questions and off_topic and contrast):
        raise JudgeError("cannot score an empty fixture set")
    correctness_rows = _grade_rows(
        bff, correctness, questions, "correctness", knowledge_gap=knowledge_gap
    )
    refusal_rows = _grade_rows(bff, refusal, off_topic, "refusal")
    contrast_rows = _grade_rows(bff, correctness, contrast, "contrast")
    details = {"correctness": correctness_rows, "refusal": refusal_rows, "contrast": contrast_rows}
    all_rows = [*correctness_rows, *refusal_rows, *contrast_rows]
    completed_all = [row for row in all_rows if not row.get("serving_failure")]
    availability = len(completed_all) / len(all_rows)
    completed_correctness = [row for row in correctness_rows if not row.get("serving_failure")]
    answer_quality = (
        mean(row["score"] for row in completed_correctness) if completed_correctness else 0.0
    )
    return {
        "correctness": mean(row["score"] for row in correctness_rows),
        "availability": availability,
        "answer_quality": answer_quality,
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
        knowledge_gap = Guidelines(
            model=model, name="knowledge_gap", guidelines=KNOWLEDGE_GAP_GUIDELINE
        )
        rng = random.Random(args.sample_seed)
        questions = _sample(load_questions(args.questions), args.sample_questions, rng)
        off_topic = _sample(load_off_topic_questions(args.off_topic), args.sample_off_topic, rng)
        contrast = _sample(load_contrast_questions(args.contrast), args.sample_contrast, rng)
        if args.register_experiment:
            with MlflowEvalsClient.from_env() as mlflow_client:
                mlflow_client.register_judges(
                    args.register_experiment,
                    {
                        scorer.name: scorer.model_dump()
                        for scorer in (correctness, refusal, knowledge_gap)
                    },
                )
            print(f"MLflow judges registered in {args.register_experiment}", flush=True)
        results = run_judge(
            BffClient(args.bff_url),
            correctness,
            refusal,
            questions,
            off_topic,
            contrast,
            knowledge_gap=knowledge_gap,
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
