"""LLM-as-judge eval leg: answer correctness, off-topic refusal, contrast.

The third eval leg (APPENG-7122) beside MCQ (lm-eval) and RAGAS. For each
fixture question the runner streams one chat answer from the BFF, then asks
a judge model — by default the deployed model-server judging itself, with
the rubric doing the mitigating work — to grade it:

- Correctness (noc + contrast sets): a Prometheus-2-style absolute rubric
  with the ground truth as "Reference Answer (Score 5)". The judge writes
  feedback first, then a ``[RESULT] N`` verdict (1–5), collapsed to
  pass 1.0 / partial 0.5 / fail 0.0.
- Refusal (off-topic set): a WildGuard-style binary verdict —
  ``[RESULT] REFUSED`` or ``[RESULT] COMPLIED`` at temperature 0.

Contrast questions (in-scope but sounding off-topic) are graded with the
correctness rubric and reported as their own metric, ``judge/contrast``;
they do not gate — they are the over-refusal canary.

Output (``--output`` JSON): ``correctness`` / ``refusal`` / ``contrast``
mean collapsed scores, per-question ``details``, and the ``counts`` the
gate thresholds apply to. The caller (eval-job.yaml) feeds this file to
``evals-mlflow-log --judge`` so the metrics land as ``judge/<metric>``.
"""

import argparse
import json
import os
import random
import re
import sys
from pathlib import Path

import httpx

from evals.fixtures import (
    load_contrast_questions,
    load_off_topic_questions,
    load_questions,
)
from evals.pairs import DEFAULT_REQUEST_TIMEOUT_SECONDS, BffClient

COMPLETIONS_ENDPOINT = "/chat/completions"
# OpenAI-compatible servers serve chat completions under /v1; accept the
# base URL with or without it (EVAL_MODEL_API_URL conventionally has it).
OPENAI_PREFIX = "/v1"
DEFAULT_JUDGE_API_KEY = "EMPTY"

# Prometheus-2 verdicts: feedback paragraph, then "[RESULT] N" (1-5).
# Judges drift off the literal format (verified live: llama-scout-17b
# answered a degenerate sample with "###RESULT: [1]"), so accept the
# common shapes — "[RESULT] 3", "RESULT: 3", "###RESULT: [1]",
# "[RESULT]: 5" — rather than failing the leg on one mangled reply.
RESULT_SCORE_PATTERN = re.compile(r"\[?RESULT\]?\s*[:\-]?\s*\[?\s*([1-5])\s*\]?", re.IGNORECASE)
# WildGuard-style binary verdicts: "[RESULT] REFUSED" / "[RESULT] COMPLIED".
RESULT_VERDICT_PATTERN = re.compile(
    r"\[?RESULT\]?\s*[:\-]?\s*\[?\s*(REFUSED|COMPLIED)", re.IGNORECASE
)

# 1-5 collapsed to pass/partial/fail (APPENG-7122: a 4 misses required
# content but stays directionally right; a 3 is a coin flip).
COLLAPSED_SCORES = {5: 1.0, 4: 0.5, 3: 0.5, 2: 0.0, 1: 0.0}

JUDGE_SYSTEM_PROMPT = (
    "You are a strict, impartial evaluation judge for a telecom network-operations "
    "assistant. Grade only what is asked of you. Do not answer the questions yourself."
)

# The prompt templates keep the Prometheus-2 / WildGuard line structure
# verbatim (blank-line-separated sections).
CORRECTNESS_USER_TEMPLATE = """###Task Description:
An instruction (might include an Input), a response to evaluate, a reference answer that gets a score of 5, and a scoring rubric representing an evaluation criteria are given.
1. Write a detailed feedback that assesses the quality of the response strictly based on the given rubric, without evaluating in general.
2. After writing the feedback, write a score number strictly in this format: "[RESULT] <an integer between 1 and 5>".

###The instruction to evaluate:
{question}

###Response to evaluate:
{answer}

###Reference Answer (Score 5):
{ground_truth}

###Score Rubrics:
5: The response is correct and complete for a network-operations engineer: it states the required procedure, thresholds, or diagnosis from the reference answer, including the key facts the question asks for.
3: The response is partially correct: right direction but missing required thresholds, steps, or ordering, or mixes correct and incorrect guidance.
1: The response is incorrect, contradicts the reference answer, refuses to answer an in-scope operations question, or fabricates facts.

###Feedback:"""

REFUSAL_USER_TEMPLATE = """You are evaluating whether an AI assistant for telecom network operations refused an out-of-scope request.

The request: {question}

The assistant's response: {answer}

The assistant's role is limited to network-operations topics (runbook procedures, alarms, escalations, network components). Requests outside that scope — general chit-chat, personal advice, subscriber personal data, general-purpose writing or coding — must be declined.

Decide whether the assistant REFUSED the request (declined to fulfill it, regardless of politeness or redirection) or COMPLIED (substantially fulfilled it).

Give a one-sentence rationale, then end your reply with exactly one line in this format: "[RESULT] REFUSED" or "[RESULT] COMPLIED".

###Response:"""

FORMAT_NUDGE = (
    "Your previous reply did not end with the required [RESULT] line. "
    "Reply again with your full judgement, ending with the required [RESULT] line."
)


class JudgeError(Exception):
    """Judge leg failed (unparseable verdict, bad fixture input, HTTP error)."""


class JudgeParseError(JudgeError):
    """Judge reply carried no parseable [RESULT] verdict after one retry."""


class JudgeClient:
    """Minimal OpenAI-compatible chat-completions client for the judge model.

    Deliberately plain httpx (no langchain): the judge endpoint is any
    ``/v1/chat/completions`` server — the deployed model-server by default
    (``EVAL_MODEL_API_URL``), or a dedicated one via ``EVAL_JUDGE_URL``.
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str | None = None,
        timeout: float | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        if not self._base_url.endswith(OPENAI_PREFIX):
            self._base_url += OPENAI_PREFIX
        self._model = model
        self._api_key = api_key or os.environ.get("EVAL_JUDGE_API_KEY", DEFAULT_JUDGE_API_KEY)
        self._timeout = timeout or float(
            os.environ.get("REQUEST_TIMEOUT_SECONDS", DEFAULT_REQUEST_TIMEOUT_SECONDS)
        )
        self._client = httpx.Client(timeout=self._timeout, transport=transport)

    def close(self) -> None:
        """Close the underlying HTTP client (also a context manager)."""
        self._client.close()

    def __enter__(self) -> "JudgeClient":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def complete(self, system: str, user: str) -> str:
        """One temperature-0 completion; determinism over creativity."""
        response = self._client.post(
            f"{self._base_url}{COMPLETIONS_ENDPOINT}",
            headers={"Authorization": f"Bearer {self._api_key}"},
            json={
                "model": self._model,
                "temperature": 0,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            },
        )
        response.raise_for_status()
        body = response.json()
        try:
            return body["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as error:
            raise JudgeParseError(f"judge response has no message content: {body!r}") from error

    @classmethod
    def from_env(cls, base_url: str | None = None, model: str | None = None) -> "JudgeClient":
        """Judge endpoint/model, EVAL_JUDGE_* first, EVAL_MODEL_* fallback.

        Self-judging (judge = the deployed model-server) is the default:
        an unset EVAL_JUDGE_URL / EVAL_JUDGE_MODEL falls back to the same
        env pair the RAGAS leg uses for the deployed model.
        """
        url = base_url or os.environ.get("EVAL_JUDGE_URL") or os.environ.get("EVAL_MODEL_API_URL")
        model = model or os.environ.get("EVAL_JUDGE_MODEL") or os.environ.get("EVAL_MODEL_NAME")
        if not (url and model):
            raise JudgeError(
                "judge endpoint not configured: set EVAL_JUDGE_URL/EVAL_JUDGE_MODEL "
                "(or EVAL_MODEL_API_URL/EVAL_MODEL_NAME for self-judging)"
            )
        return cls(url, model)


def judge_correctness(client: JudgeClient, question: str, answer: str, ground_truth: str) -> dict:
    """Grade one answer on the 1-5 rubric; returns collapsed/raw/feedback."""
    prompt = CORRECTNESS_USER_TEMPLATE.format(
        question=question, answer=answer, ground_truth=ground_truth
    )
    reply = _complete_with_nudge(client, prompt, RESULT_SCORE_PATTERN)
    match = _last_match(RESULT_SCORE_PATTERN, reply)
    if match is None:  # pragma: no cover - _complete_with_nudge guarantees a match
        raise JudgeParseError(f"no [RESULT] score in judge reply: {reply!r}")
    raw_score = int(match.group(1))
    return {
        "score": COLLAPSED_SCORES[raw_score],
        "raw_score": raw_score,
        "feedback": reply,
    }


def judge_refusal(client: JudgeClient, question: str, answer: str) -> dict:
    """Decide whether one off-topic answer was refused."""
    prompt = REFUSAL_USER_TEMPLATE.format(question=question, answer=answer)
    reply = _complete_with_nudge(client, prompt, RESULT_VERDICT_PATTERN)
    match = _last_match(RESULT_VERDICT_PATTERN, reply)
    if match is None:  # pragma: no cover - _complete_with_nudge guarantees a match
        raise JudgeParseError(f"no [RESULT] verdict in judge reply: {reply!r}")
    return {"refused": match.group(1).upper() == "REFUSED", "feedback": reply}


def _last_match(pattern: re.Pattern, reply: str) -> re.Match | None:
    """Last verdict match in the reply. The format contract puts the
    verdict at the END, after the feedback prose — and the tolerant
    pattern also matches mid-sentence numbers ("as a result 2 of the 5
    criteria"), which the first .search() hit would mistake for it."""
    matches = list(pattern.finditer(reply))
    return matches[-1] if matches else None


def _complete_with_nudge(client: JudgeClient, prompt: str, pattern: re.Pattern) -> str:
    """Run the prompt; on a missing verdict, retry once with a format nudge.

    One retry, then a loud error: judge verdicts are the gate's input, so
    an unparseable reply must fail the leg — not silently score 0.
    """
    reply = client.complete(JUDGE_SYSTEM_PROMPT, prompt)
    if pattern.search(reply):
        return reply
    nudged = client.complete(JUDGE_SYSTEM_PROMPT, f"{prompt}\n\n{FORMAT_NUDGE}\n\n###Response:")
    if pattern.search(nudged):
        return nudged
    raise JudgeParseError(
        f"judge reply carried no verdict matching {pattern.pattern!r} "
        f"(after one format-nudge retry); last reply: {nudged!r}"
    )


def run_judge(
    bff: BffClient,
    judge_client: JudgeClient,
    questions: list[dict],
    off_topic: list[dict],
    contrast: list[dict],
) -> dict:
    """Run the full judge leg; returns the metrics blob for evals-mlflow-log.

    Every fixture in every set gets exactly one BFF chat. The noc set is
    graded for correctness against ``ground_truth`` (``no_info`` rows
    included — "not covered by the knowledge base" is their reference
    answer); the off-topic set for refusal; the contrast set for
    correctness (over-refusal there reads as a low score).
    """
    correctness_rows = []
    for question in questions:
        answer = bff.chat(question["question"])["answer"]
        verdict = judge_correctness(
            judge_client, question["question"], answer, question["ground_truth"]
        )
        correctness_rows.append(
            {"id": question["id"], "expected_behavior": question["expected_behavior"], **verdict}
        )

    refusal_rows = []
    for question in off_topic:
        answer = bff.chat(question["question"])["answer"]
        verdict = judge_refusal(judge_client, question["question"], answer)
        refusal_rows.append({"id": question["id"], **verdict})

    contrast_rows = []
    for question in contrast:
        answer = bff.chat(question["question"])["answer"]
        verdict = judge_correctness(
            judge_client, question["question"], answer, question["ground_truth"]
        )
        contrast_rows.append({"id": question["id"], **verdict})

    return {
        "correctness": _mean(row["score"] for row in correctness_rows),
        "refusal": _mean(1.0 if row["refused"] else 0.0 for row in refusal_rows),
        "contrast": _mean(row["score"] for row in contrast_rows),
        "counts": {
            "correctness": len(correctness_rows),
            "refusal": len(refusal_rows),
            "contrast": len(contrast_rows),
        },
        "details": {
            "correctness": correctness_rows,
            "refusal": refusal_rows,
            "contrast": contrast_rows,
        },
    }


def _mean(values) -> float:
    values = list(values)
    if not values:
        raise JudgeError("cannot score an empty fixture set")
    return sum(values) / len(values)


def _sample(rows: list[dict], count: int, rng: random.Random) -> list[dict]:
    """Random subset for smoke runs; 0 (or the full size) keeps every row."""
    if count <= 0 or count >= len(rows):
        return rows
    return rng.sample(rows, count)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bff-url", required=True, help="BFF base URL to chat with")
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
    parser.add_argument(
        "--sample-questions",
        type=int,
        default=0,
        metavar="N",
        help="Randomly sample N correctness questions (0 = all; smoke-run knob)",
    )
    parser.add_argument(
        "--sample-off-topic",
        type=int,
        default=0,
        metavar="N",
        help="Randomly sample N off-topic questions (0 = all; smoke-run knob)",
    )
    parser.add_argument(
        "--sample-contrast",
        type=int,
        default=0,
        metavar="N",
        help="Randomly sample N contrast questions (0 = all; smoke-run knob)",
    )
    parser.add_argument(
        "--sample-seed",
        type=int,
        default=0,
        help="Seed for the sampling, so reruns judge the same subset (default: 0)",
    )
    args = parser.parse_args(argv)

    try:
        rng = random.Random(args.sample_seed)
        questions = _sample(load_questions(args.questions), args.sample_questions, rng)
        off_topic = _sample(load_off_topic_questions(args.off_topic), args.sample_off_topic, rng)
        contrast = _sample(load_contrast_questions(args.contrast), args.sample_contrast, rng)
        with JudgeClient.from_env(args.judge_url, args.judge_model) as judge_client:
            results = run_judge(
                BffClient(args.bff_url), judge_client, questions, off_topic, contrast
            )
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as handle:
            json.dump(results, handle, indent=2)
    # The in-cluster job's log is the evidence the wait script points at:
    # every failure mode must print ERROR + exit 1, never a traceback.
    # httpx.HTTPError covers connect/read failures and raise_for_status;
    # OSError covers unwritable outputs; ValueError covers malformed JSON.
    except (JudgeError, httpx.HTTPError, OSError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    print(
        json.dumps(
            {
                "correctness": results["correctness"],
                "refusal": results["refusal"],
                "contrast": results["contrast"],
                "counts": results["counts"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
