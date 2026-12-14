"""Eval Hub adapter for a fixed TeleQnA sample across direct and RAG endpoints."""

import hashlib
import json
import random
import re
import string
import time

import httpx
from common.telecom_gate import BENCHMARK_ID, SAMPLE_COUNT
from evalhub.adapter import (
    DefaultCallbacks,
    EvaluationResult,
    FrameworkAdapter,
    JobPhase,
    JobResults,
    JobStatus,
    JobStatusUpdate,
)

from evals.collect import _direct_chat, _rag_chat

DATASET_REVISION = "1c0f2eac3ad0baa29704b147a95fea283b2906c7"
DATASET_SHA256 = "3bbb71301dd7a2228a8f42d4ca48c100fd57cbbb80b2e22749d5efe86ae31b5a"
DATASET_URL = (
    f"https://huggingface.co/datasets/GSMA/ot-lite/resolve/{DATASET_REVISION}/test_teleqna.json"
)
# Every leg and cached base score must use the same draw.
SAMPLE_SEED = "noka-telecom-qa-five-v1"
ANSWER_PATTERN = re.compile(r"\s*([A-Z])(?:[.)])?\s*")
RAG_ANSWER_PATTERN = re.compile(
    r"\s*(?:(?:[Tt]he )?[Aa]nswer(?: is\s+|:\s*))?([A-Z])(?=[.)](?:\s|$)|[ \t]*(?:\n|$))"
)
DIRECT_PROMPT = "Answer the multiple-choice question. Reply with the letter of one option only."
REQUEST_TIMEOUT_SECONDS = 300
CONNECT_TIMEOUT_SECONDS = 10


def load_questions(client: httpx.Client) -> list[dict]:
    response = client.get(DATASET_URL, follow_redirects=True)
    response.raise_for_status()
    if hashlib.sha256(response.content).hexdigest() != DATASET_SHA256:
        raise ValueError("TeleQnA dataset digest mismatch")
    questions = json.loads(response.content)
    if len(questions) < SAMPLE_COUNT:
        raise ValueError(f"TeleQnA must supply {SAMPLE_COUNT} questions")
    return random.Random(SAMPLE_SEED).sample(questions, SAMPLE_COUNT)


def question_prompt(question: dict) -> str:
    choices = [
        f"{letter}. {choice}"
        for letter, choice in zip(
            string.ascii_uppercase[: len(question["choices"])], question["choices"], strict=True
        )
    ]
    return "\n".join([DIRECT_PROMPT, question["question"], *choices])


def score_questions(client, questions, endpoint, model_name, transport) -> int:
    correct = 0
    for number, question in enumerate(questions, start=1):
        prompt = question_prompt(question)
        if transport == "rag":
            reply = _rag_chat(client, {"bff_url": endpoint}, prompt, str(number))
            answer = RAG_ANSWER_PATTERN.match(reply["answer"])
        else:
            endpoints = {"model_url": endpoint, "model_name": model_name}
            reply = _direct_chat(client, endpoints, DIRECT_PROMPT, prompt, str(number))
            answer = ANSWER_PATTERN.fullmatch(reply["answer"])
        if answer and answer[1] == string.ascii_uppercase[question["answer"]]:
            correct += 1
    return correct


class TelecomAdapter(FrameworkAdapter):
    def run_benchmark_job(self, config, callbacks):
        started = time.monotonic()
        transport = config.parameters.get("transport", "direct")
        if config.benchmark_id != BENCHMARK_ID or transport not in {"direct", "rag"}:
            raise ValueError("Unsupported benchmark or model transport")
        if config.parameters.get("num_samples") != SAMPLE_COUNT:
            raise ValueError(f"{BENCHMARK_ID} requires exactly {SAMPLE_COUNT} samples")
        callbacks.report_status(
            JobStatusUpdate(status=JobStatus.RUNNING, phase=JobPhase.INITIALIZING)
        )
        timeout = httpx.Timeout(REQUEST_TIMEOUT_SECONDS, connect=CONNECT_TIMEOUT_SECONDS)
        with httpx.Client(timeout=timeout) as client:
            questions = load_questions(client)
            callbacks.report_status(
                JobStatusUpdate(status=JobStatus.RUNNING, phase=JobPhase.RUNNING_EVALUATION)
            )
            correct = score_questions(
                client, questions, config.model.url.rstrip("/"), config.model.name, transport
            )
        results = build_results(config, correct, time.monotonic() - started)
        results.mlflow_run_id = callbacks.mlflow.save(results, config)
        return results


def build_results(config, correct: int, duration_seconds: float) -> JobResults:
    return JobResults(
        id=config.id,
        benchmark_id=config.benchmark_id,
        benchmark_index=config.benchmark_index,
        model_name=config.model.name,
        results=[
            EvaluationResult(metric_name="accuracy", metric_value=correct / SAMPLE_COUNT),
            EvaluationResult(metric_name="correct_count", metric_value=correct),
            EvaluationResult(metric_name="sample_count", metric_value=SAMPLE_COUNT),
        ],
        num_examples_evaluated=SAMPLE_COUNT,
        duration_seconds=duration_seconds,
    )


def main() -> None:
    adapter = TelecomAdapter()
    callbacks = DefaultCallbacks.from_adapter(adapter)
    callbacks.report_results(adapter.run_benchmark_job(adapter.job_spec, callbacks))


if __name__ == "__main__":
    main()
