"""Collect the same fixture responses from one comparison leg."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from uuid import uuid4

import httpx

from evals.pairs import DEFAULT_REQUEST_TIMEOUT_SECONDS
from evals.pipeline_inputs import (
    DEFAULT_EVAL_DIR,
    GIT_REVISION,
    HTTP_RETRIES,
    MCQ_SAMPLE_COUNT,
    MCQ_TASKS,
    SCHEMA_VERSION,
    read_object,
    sanitized_error_message,
    service_url,
    sha256_file,
    verified_fixtures,
    write_json,
)

LEG_PHASES = {"base": "base", "osft": "candidate", "osft-rag": "rag"}
EVAL_REQUEST_HEADER = "X-NOKA-Eval-Request-ID"
EVENT_EVAL_EVIDENCE = "eval_evidence"
SSE_DATA_PREFIX = "data: "
DEFAULT_DIRECT_ANSWER_TOKENS = 8192
DIRECT_ANSWER_TOKENS_ENV = "EVAL_DIRECT_ANSWER_TOKENS"
LM_EVAL_STDERR_TAIL_LINES = 50
RAG_REQUEST_ATTEMPTS = 3


class RagResponseUnavailable(ValueError):
    """The BFF could not finish a valid RAG response."""


def _direct_answer_token_cap() -> int:
    raw = os.environ.get(DIRECT_ANSWER_TOKENS_ENV, "").strip()
    if not raw:
        return DEFAULT_DIRECT_ANSWER_TOKENS
    try:
        cap = int(raw)
    except ValueError as error:
        raise ValueError(f"{DIRECT_ANSWER_TOKENS_ENV} must be an integer, got {raw!r}") from error
    if cap < 1:
        raise ValueError(f"{DIRECT_ANSWER_TOKENS_ENV} must be positive")
    return cap


def _direct_chat(client: httpx.Client, endpoints: dict, prompt: str, question: str) -> dict:
    response = client.post(
        f"{endpoints['model_url']}/v1/chat/completions",
        json={
            "model": endpoints["model_name"],
            "messages": [
                {"role": "system", "content": prompt},
                {"role": "user", "content": question},
            ],
            "temperature": 0,
            "max_tokens": _direct_answer_token_cap(),
        },
    )
    response.raise_for_status()
    completion = response.json()
    [choice] = completion["choices"]
    if completion["model"] != endpoints["model_name"]:
        raise ValueError("direct model identity mismatch")
    answer = choice["message"]["content"]
    finish_reason = choice["finish_reason"]
    if finish_reason == "length":
        # gpt-oss reasoning traces can exhaust the cap mid-answer; grade the
        # truncated text instead of failing the whole collection leg.
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError("direct answer hit the token cap without producing text")
        print("Direct answer hit the token cap; grading the truncated text", file=sys.stderr)
    elif finish_reason != "stop":
        raise ValueError(f"direct answer finished unexpectedly: {finish_reason!r}")
    return {
        "request_id": completion["id"],
        "status": "ok",
        "answer": answer,
        "retrieved_contexts": None,
    }


def _rag_chat(client: httpx.Client, endpoints: dict, question: str, fixture_id: str) -> dict:
    for attempt in range(1, RAG_REQUEST_ATTEMPTS):
        try:
            return _rag_request(client, endpoints, question)
        except (RagResponseUnavailable, httpx.TransportError) as error:
            reason = (
                str(error) if isinstance(error, RagResponseUnavailable) else type(error).__name__
            )
            print(
                f"RAG fixture {fixture_id} retry after attempt {attempt}: {reason}", file=sys.stderr
            )
    return _rag_request(client, endpoints, question)


def _rag_request(client: httpx.Client, endpoints: dict, question: str) -> dict:
    request_id = str(uuid4())
    with client.stream(
        "POST",
        f"{endpoints['bff_url']}/api/chat",
        json={"message": question},
        headers={EVAL_REQUEST_HEADER: request_id},
    ) as response:
        if response.status_code >= 500:
            raise RagResponseUnavailable(f"BFF returned HTTP {response.status_code}")
        response.raise_for_status()
        answer = _parse_rag_events(response.iter_lines(), request_id)
        if not answer["answer"].strip():
            raise RagResponseUnavailable("BFF returned an empty evaluation reply")
        return answer


def _parse_rag_events(lines, request_id: str) -> dict:
    fragments, contexts, terminal = [], None, None
    for line in lines:
        if not line.startswith(SSE_DATA_PREFIX):
            continue
        event = json.loads(line.removeprefix(SSE_DATA_PREFIX))
        if terminal is not None:
            raise ValueError("BFF sent events after completion")
        if event["type"] == "delta":
            fragments.append(event["text"])
        elif event["type"] == EVENT_EVAL_EVIDENCE:
            if contexts is not None or event["request_id"] != request_id:
                raise ValueError("BFF retrieval evidence identity mismatch")
            contexts = event["retrieved_contexts"]
            if not isinstance(contexts, list) or not all(
                isinstance(context, str) and context.strip() for context in contexts
            ):
                raise ValueError("BFF retrieval evidence is invalid")
        elif event["type"] == "done":
            terminal = event
    status, contexts = _validate_rag_terminal(terminal, contexts, request_id)
    return {
        "request_id": request_id,
        "status": status,
        "answer": "".join(fragments),
        "retrieved_contexts": contexts,
    }


def _validate_rag_terminal(terminal: dict | None, contexts: list | None, request_id: str) -> tuple:
    if terminal is None:
        raise RagResponseUnavailable("BFF did not complete the evaluation request")
    if terminal.get("request_id") != request_id:
        raise ValueError("BFF evaluation completion identity mismatch")
    if terminal.get("deps") != {"status": "ok"}:
        raise RagResponseUnavailable("BFF evaluation dependencies degraded")
    status = terminal.get("eval_status")
    if status == "error":
        raise RagResponseUnavailable("BFF reported a failed generation")
    if status == "policy_refusal" and contexts is None:
        return status, []
    if status == "ok" and contexts is not None:
        return status, contexts
    raise ValueError("BFF did not provide evaluation evidence")


def _collect_answers(inputs: dict, endpoints: dict, fixtures: dict, destination: Path) -> None:
    timeout = float(os.environ.get("REQUEST_TIMEOUT_SECONDS", DEFAULT_REQUEST_TIMEOUT_SECONDS))
    direct_prompt = inputs.get("direct_system_prompt", inputs["system_prompt"])
    with (
        httpx.Client(
            timeout=timeout, transport=httpx.HTTPTransport(retries=HTTP_RETRIES)
        ) as client,
        destination.open("w", encoding="utf-8") as output,
    ):
        for fixture_set, rows in fixtures.items():
            for fixture in rows:
                question = fixture["question"]
                answer = (
                    _rag_chat(client, endpoints, question, fixture["id"])
                    if endpoints["phase"] == "rag"
                    else _direct_chat(client, endpoints, direct_prompt, question)
                )
                if not all(
                    isinstance(answer[field], str) and answer[field].strip()
                    for field in ("answer", "request_id")
                ):
                    raise ValueError("evaluation returned an empty answer or request ID")
                row = {"id": fixture["id"], "fixture_set": fixture_set, **answer}
                output.write(json.dumps(row, ensure_ascii=False) + "\n")


def _run_mcq(inputs: dict, endpoints: dict, destination: Path) -> None:
    mcq = inputs["mcq"]
    revision = mcq["revision"]
    if not GIT_REVISION.fullmatch(revision) or mcq["sample_counts"] != dict.fromkeys(
        MCQ_TASKS, MCQ_SAMPLE_COUNT
    ):
        raise ValueError("MCQ dataset revision or frozen sample counts are invalid")
    with tempfile.TemporaryDirectory(prefix="noka-lm-eval-") as scratch:
        scratch_path = Path(scratch)
        for task in MCQ_TASKS:
            yaml_file = DEFAULT_EVAL_DIR / "tasks" / f"{task}.yaml"
            pinned_task = yaml_file.read_text(encoding="utf-8")
            (scratch_path / yaml_file.name).write_text(
                f"{pinned_task.rstrip()}\ndataset_kwargs:\n  revision: '{revision}'\n",
                encoding="utf-8",
            )
        result = subprocess.run(
            ["bash", str(DEFAULT_EVAL_DIR / "run_lm_eval.sh")],
            env=dict(
                os.environ,
                BASE_URL=endpoints["model_url"],
                MODEL_NAME=endpoints["model_name"],
                OUTPUT_DIR=str(scratch_path / "results"),
                LM_EVAL_TASKS_DIR=scratch,
            ),
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            # Keep the benchmark output out of the happy-path logs, but a
            # failed run must be debuggable from the pod logs alone.
            tail = result.stderr.strip().splitlines()[-LM_EVAL_STDERR_TAIL_LINES:]
            print(f"run_lm_eval.sh exited with code {result.returncode}", file=sys.stderr)
            if tail:
                print(
                    f"stderr tail (last {LM_EVAL_STDERR_TAIL_LINES} lines):\n" + "\n".join(tail),
                    file=sys.stderr,
                )
            raise RuntimeError("MCQ benchmark run failed")
        shutil.copyfile(scratch_path / "results" / "results.json", destination)


def _verify_endpoints(inputs: dict, endpoints: dict, leg: str) -> None:
    if (
        inputs["schema_version"] != SCHEMA_VERSION
        or endpoints["schema_version"] != SCHEMA_VERSION
        or endpoints["run_id"] != inputs["run_id"]
        or endpoints["phase"] != LEG_PHASES[leg]
        or endpoints["model_name"] != inputs["base_model"]
    ):
        raise ValueError("endpoint artifact does not match the run and leg")
    endpoints["model_url"] = service_url(endpoints["model_url"])
    if leg == "osft-rag":
        endpoints["bff_url"] = service_url(endpoints["bff_url"])


def _collect(args: argparse.Namespace) -> None:
    inputs, endpoints = read_object(args.inputs), read_object(args.endpoints)
    _verify_endpoints(inputs, endpoints, args.leg)
    fixtures = verified_fixtures(inputs, args.fixtures_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if any(args.output_dir.iterdir()):
        raise ValueError("collection output directory must be empty")
    _collect_answers(inputs, endpoints, fixtures, args.output_dir / "responses.jsonl")
    if args.leg != "osft-rag":
        _run_mcq(inputs, endpoints, args.output_dir / "results.json")
    metadata = {
        "schema_version": SCHEMA_VERSION,
        "run_id": inputs["run_id"],
        "leg": args.leg,
        "inputs_sha256": sha256_file(args.inputs),
        "predictor": {"url": endpoints["model_url"], "model": endpoints["model_name"]},
        "candidate_manifest_sha256": (
            None if args.leg == "base" else endpoints["candidate_manifest_sha256"]
        ),
        "files": {path.name: sha256_file(path) for path in args.output_dir.iterdir()},
    }
    write_json(args.output_dir / "leg.json", metadata)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--leg", required=True, choices=LEG_PHASES)
    parser.add_argument("--inputs", required=True, type=Path)
    parser.add_argument("--endpoints", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--fixtures-dir", type=Path, default=DEFAULT_EVAL_DIR / "fixtures")
    args = parser.parse_args(argv)
    try:
        _collect(args)
    except Exception as error:
        print(
            f"Collection failed for {args.leg} ({type(error).__name__}): "
            f"{sanitized_error_message(error)}",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
