"""Collect the same fixture responses from one comparison leg."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from contextlib import closing
from pathlib import Path
from uuid import uuid4

import httpx
from common.s4 import S4Settings, s4_client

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
DEFAULT_DIRECT_ANSWER_TOKENS = 16384
DIRECT_ANSWER_TOKENS_ENV = "EVAL_DIRECT_ANSWER_TOKENS"
REASONING_EFFORT_ENV = "EVAL_DIRECT_ANSWER_REASONING_EFFORT"
DEFAULT_REASONING_EFFORT = "low"
REASONING_EFFORT_CHOICES = ("", "low", "medium", "high")
LM_EVAL_STDERR_TAIL_LINES = 50
RAG_REQUEST_ATTEMPTS = 3
DIRECT_REQUEST_ATTEMPTS = 3
# A request that loops deterministically at temperature 0 (repeat draws all
# exhaust the reasoning budget, ct-002 on 2026-12-11) needs fresh entropy to
# terminate: the last ladder draw samples once with a fixed seed.
DIRECT_SAMPLING_TEMPERATURE = 0.7
DIRECT_SAMPLING_SEED = 202612110


class RagResponseUnavailable(ValueError):
    """The BFF could not finish a valid RAG response."""


class DirectAnswerUnavailable(ValueError):
    """The model spent the whole token budget without producing final text."""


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


def _reasoning_effort() -> str:
    raw = os.environ.get(REASONING_EFFORT_ENV, DEFAULT_REASONING_EFFORT).strip().lower()
    if raw not in REASONING_EFFORT_CHOICES:
        raise ValueError(
            f"{REASONING_EFFORT_ENV} must be one of {', '.join(REASONING_EFFORT_CHOICES)}, got {raw!r}"
        )
    return raw


def _reasoning_effort_payload() -> dict:
    # Empty value defers to the model's own default reasoning effort.
    effort = _reasoning_effort()
    return {"reasoning_effort": effort} if effort else {}


def _direct_request(
    client: httpx.Client, endpoints: dict, prompt: str, question: str, *, sampling: bool = False
) -> dict:
    body = {
        "model": endpoints["model_name"],
        "messages": [
            {"role": "system", "content": prompt},
            {"role": "user", "content": question},
        ],
        "temperature": 0,
        "max_tokens": _direct_answer_token_cap(),
        # gpt-oss reasoning traces can exhaust the cap mid-answer; low
        # effort bounds analysis tokens (attempt 5 failure, 2026-12-10).
        **_reasoning_effort_payload(),
    }
    if sampling:
        body["temperature"] = DIRECT_SAMPLING_TEMPERATURE
        body["seed"] = DIRECT_SAMPLING_SEED
    response = client.post(
        f"{endpoints['model_url']}/v1/chat/completions",
        json=body,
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
            raise DirectAnswerUnavailable("direct answer hit the token cap without producing text")
        print("Direct answer hit the token cap; grading the truncated text", file=sys.stderr)
    elif finish_reason != "stop":
        raise ValueError(f"direct answer finished unexpectedly: {finish_reason!r}")
    return {
        "request_id": completion["id"],
        "status": "ok",
        "answer": answer,
        "retrieved_contexts": None,
    }


def _direct_chat(
    client: httpx.Client, endpoints: dict, prompt: str, question: str, fixture_id: str
) -> dict:
    # A completion that exhausts the budget on reasoning without final text
    # is usually a batching-dependent loop, not a fixture property: the same
    # checkpoint passed this leg in earlier runs and hit the wall in another
    # (2026-12-11). Ladder per fixture, mirroring _rag_chat: deterministic
    # re-rolls first, then one sampled draw — but only to break a stable
    # model loop: a TransportError (network blip) stays deterministic.
    unavailable = False
    for attempt in range(1, DIRECT_REQUEST_ATTEMPTS):
        try:
            return _direct_request(client, endpoints, prompt, question)
        except DirectAnswerUnavailable as error:
            unavailable = True
            reason = str(error)
        except httpx.TransportError as error:
            reason = type(error).__name__
        print(
            f"Direct fixture {fixture_id} retry after attempt {attempt}: {reason}",
            file=sys.stderr,
        )
    try:
        return _direct_request(client, endpoints, prompt, question, sampling=unavailable)
    except DirectAnswerUnavailable as error:
        raise DirectAnswerUnavailable(f"direct fixture {fixture_id}: {error}") from error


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
    if status == "policy_refusal":
        # Refusals may or may not carry retrieved evidence (the model can
        # refuse before searching); either shape is a valid scored outcome.
        return status, contexts or []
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
                    else _direct_chat(client, endpoints, direct_prompt, question, fixture["id"])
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
    if args.reuse_prior:
        _reuse_collection(args)
        return
    if not args.endpoints:
        raise ValueError("collection requires --endpoints unless --reuse-prior is set")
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


# KFP stores step artifacts at `<artifact-root>/<run-id>/<component>/<execution>/`;
# collect steps compile to component names with the `eval-collect` prefix.
REUSE_COMPONENT_PREFIX = "eval-collect"
REUSE_RESPONSES_DIR = "responses"


def _download_object(client, settings, key: str) -> bytes:
    with closing(client.get_object(Bucket=settings.bucket, Key=key)["Body"]) as body:
        return body.read()


def _prior_collections(client, settings, artifact_root: str, prior_run_id: str) -> dict:
    """Map leg name -> [(leg.json metadata, {filename: S3 key})] for every
    stored collection execution of the prior run.

    leg.json names its leg, so the finder needs no hard-coded mapping from
    step to component name — it survives future component renames."""
    prefix = f"{artifact_root}/{prior_run_id}/"
    executions: dict[str, dict[str, str]] = {}
    paginator = client.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=settings.bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            remainder = obj["Key"][len(prefix) :]
            container, _, rest = remainder.partition("/")
            if not container.startswith(REUSE_COMPONENT_PREFIX):
                continue
            execution, _, filename = rest.partition(f"/{REUSE_RESPONSES_DIR}/")
            if not filename:
                continue
            executions.setdefault(f"{container}/{execution}", {})[filename] = obj["Key"]
    collections: dict[str, list[tuple[dict, dict[str, str]]]] = {}
    for files in executions.values():
        if "leg.json" not in files:
            continue
        metadata = json.loads(_download_object(client, settings, files["leg.json"]))
        collections.setdefault(metadata.get("leg"), []).append((metadata, files))
    return collections


def _reuse_collection(args: argparse.Namespace) -> None:
    """Copy one leg's collection from the pinned prior run's KFP artifacts.

    Score/gate-only retry path: the answers and MCQ results were already
    paid for (GPU serving) in the prior run; re-collecting would re-serve
    both models to reproduce identical artifacts. The copied leg.json keeps
    the prior run's identity — score/gate exempt exactly the run-scoped
    identity fields when the frozen manifest pins that run id; every
    content digest is still verified, by name here and again in score."""
    settings = S4Settings.from_env()
    if not settings.configured():
        raise ValueError("S4 client env is not configured")
    _copy_prior_collection(args, s4_client(settings), settings)


def _copy_prior_collection(args: argparse.Namespace, client, settings) -> None:
    inputs = read_object(args.inputs)
    if inputs.get("collection_reuse_run_id") != args.reuse_prior:
        raise ValueError("--reuse-prior disagrees with the frozen inputs manifest")
    if not args.artifact_root:
        raise ValueError("--artifact-root is required with --reuse-prior")
    matches = _prior_collections(client, settings, args.artifact_root, args.reuse_prior).get(
        args.leg, []
    )
    if len(matches) != 1:
        raise ValueError(
            f"expected exactly one prior {args.leg} collection under "
            f"{args.artifact_root}/{args.reuse_prior}, found {len(matches)}"
        )
    metadata, files = matches[0]
    if metadata["run_id"] != args.reuse_prior:
        raise ValueError("prior collection belongs to a different run")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if any(args.output_dir.iterdir()):
        raise ValueError("collection output directory must be empty")
    for filename, expected_digest in metadata["files"].items():
        destination = args.output_dir / filename
        destination.write_bytes(_download_object(client, settings, files[filename]))
        if sha256_file(destination) != expected_digest:
            raise ValueError(f"prior {filename} does not match its recorded digest")
    write_json(args.output_dir / "leg.json", metadata)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--leg", required=True, choices=LEG_PHASES)
    parser.add_argument("--inputs", required=True, type=Path)
    parser.add_argument(
        "--endpoints",
        type=Path,
        help="Eval endpoints artifact (required unless --reuse-prior is set)",
    )
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument(
        "--reuse-prior",
        default="",
        help="Prior run id whose stored collections this step copies instead of collecting",
    )
    parser.add_argument(
        "--artifact-root",
        default="",
        help="S3 artifact root (`<artifactBasePath>/<pipelineName>`) for --reuse-prior",
    )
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
