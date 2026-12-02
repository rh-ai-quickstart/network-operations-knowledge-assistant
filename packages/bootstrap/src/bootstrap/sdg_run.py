"""Run the SDG knowledge-tuning flows in-cluster against a vLLM teacher.

Ports ``notebooks/sdg/knowledge_tuning.ipynb`` into a Job-runnable command:
reads the FT dataset the seed job wrote (``sdg/ft_dataset.jsonl``), runs the
four SDG Hub ``knowledge_infusion`` flows against the teacher model's
OpenAI-compatible endpoint, and uploads the concatenated output to S4 as
``sdg/sdg_output.jsonl`` — the same object the notebook produced by hand, so
the OSFT fine-tuning step needs no manual notebook run (nothing else
in-cluster reads it; the artifacts fetch deliberately does not download it,
see ``artifacts.py``).

The teacher endpoint is probed for health first (a freshly deployed vLLM
server downloads its weights before serving), so this is safe to run as a
post-install/upgrade hook right after the teacher Deployment is rendered.
``sdg_hub``, ``datasets``, and ``openai`` are imported lazily
inside the default collaborators — they are the ``sdg`` optional dependency
group, not core bootstrap requirements, and unit tests inject doubles.

sdg_hub 0.9.x API notes (the version the lockfile pins):
- bundled flows are directories (``flows/<flow name>/flow.yaml`` inside the
  sdg_hub package) and ``Flow.from_yaml`` resolves relative paths against
  the process cwd only (the Job's cwd is /app), so flow paths are resolved
  against the installed package;
- the flow LLM blocks call LiteLLM directly — there is no ``set_client``;
  the model is configured per flow via ``flow.set_model_config(model=...,
  api_base=...)`` with a ``hosted_vllm/<served-model-name>`` string;
- three of the four flows require in-context-learning example columns the
  FT dataset does not carry, so the runner broadcasts one static example
  over the seed rows (the same pattern as upstream's knowledge-tuning
  tutorial, examples/knowledge_tuning/enhanced_summary_knowledge_tuning).
"""

import json
import logging
import math
import os
import time
from pathlib import Path

from bootstrap.docling_parse import FT_DATASET_S3_KEY
from bootstrap.s4 import S4Settings, s4_client

logger = logging.getLogger(__name__)

# The four knowledge-infusion flows the notebook runs over the FT dataset;
# concatenated they form the mixed summary + Q&A training set. sdg_hub
# 0.9.x ships each as <flows root>/<name>/flow.yaml (see _flow_yaml_path).
FLOW_NAMES = (
    "knowledge_infusion/enhanced_multi_summary_qa/extractive_summary",
    "knowledge_infusion/enhanced_multi_summary_qa/detailed_summary",
    "knowledge_infusion/enhanced_multi_summary_qa/key_facts",
    "knowledge_infusion/enhanced_multi_summary_qa/doc_direct_qa",
)
# Output object: the notebook's manual upload target, consumed by the OSFT
# TrainJob only (deliberately absent from artifacts.py DEFAULT_ARTIFACTS —
# nothing in-cluster other than the TrainJob reads it).
SDG_OUTPUT_S3_KEY = "sdg/sdg_output.jsonl"
# Teacher endpoint: the sdg-teacher Service the chart renders for the
# teacher (chart value sdg.teacherUrl).
DEFAULT_TEACHER_API_BASE = "http://sdg-teacher:80/v1"
TEACHER_API_BASE_ENV = "VLLM_API_BASE"
# Teacher model: must equal the teacher vLLM's --served-model-name (the
# chart renders both from the sdg.teacherModel value; the runner verifies
# it against the endpoint's served ids right after the health probe).
TEACHER_MODEL_ENV = "TEACHER_MODEL"
DEFAULT_TEACHER_MODEL = "openai/gpt-oss-120b"
# LiteLLM provider prefix that routes the flows' LLM blocks to an
# OpenAI-compatible api_base (sdg_hub docs use the same format).
LITELLM_HOSTED_VLLM_PREFIX = "hosted_vllm/"
# Per-request LiteLLM timeout. LiteLLM's default is 120s, which a busy
# teacher blows through easily: vLLM runs ~256 requests concurrently and
# queues the rest, and requests deep in the queue legitimately wait
# minutes while the GPU works through them — the default makes sdg_hub
# fail blocks (6 retries, all timed out) against a perfectly healthy
# teacher. The teacher's own step timeout is 4h; 10min per request is
# far below that and above any realistic queue wait.
LITELLM_TIMEOUT_ENV = "SDG_LITELLM_TIMEOUT"
DEFAULT_LITELLM_TIMEOUT = 600
MAX_COMPLETIONS_PER_PROMPT_ENV = "SDG_MAX_COMPLETIONS_PER_PROMPT"
# Completion-token floor for LLM blocks (see _raise_reasoning_budget):
# reasoning teachers need headroom for the hidden reasoning channel.
MIN_LLM_COMPLETION_TOKENS = 2048
# In-context-learning example broadcast over every seed row for the three
# flows that require icl_* columns (all but key_facts): icl_document is a
# representative excerpt from this corpus's domain (NOC runbooks) and the
# queries are questions answerable from it.
ICL_EXAMPLE = {
    "icl_document": (
        "## Triggers\n\n"
        "- `AMF_REG_RATE`: registration requests above 2000/second "
        "cluster-wide (normal peak: 400/second)\n"
        "- AMF CPU above 80% with growing N1 message queue depth\n"
        "- Rising `REG_REJECT` with cause codes 22 (congestion)"
    ),
    "icl_query_1": "What registration request rate indicates an AMF registration storm?",
    "icl_query_2": "Which AMF queue indicator accompanies high CPU during a registration storm?",
    "icl_query_3": "What reject cause code do retrying UEs carry during a registration storm?",
}
# Generated columns every knowledge-infusion flow outputs (see the flows'
# output_columns) and the OSFT trainer consumes: a row whose question or
# response is blank means the teacher's completion failed response parsing
# (sdg_hub 0.9.3's LLMResponseExtractorBlock downgrades a None response to
# "" with only a warning), which would silently poison the training set.
REQUIRED_GENERATED_COLUMNS = ("question", "response")
# Conservative per-flow floor on generated rows, as a fraction of the seed
# row count. The flows' output can legitimately be smaller than the seed
# set — sdg_hub 0.9.3's TagParserBlock drops unparseable teacher
# completions and three of the four knowledge-infusion flows (all but
# key_facts, which ends at TagParser) end with a ColumnValueFilterBlock
# faithfulness filter — so a strict >= would be
# wrong. But a flow that kept almost nothing means the teacher's
# completions were mostly garbage, and the zero-row/blank-column guards
# do not catch a shrunken-but-valid remainder (it would quietly train
# the OSFT step on a sliver of the corpus). Below this fraction of the
# seed rows the run fails instead.
MIN_FLOW_OUTPUT_RATIO = 0.25
# How long to wait for the teacher to pass /models before giving up
# (the chart plumbs the same budget via SDG_WAIT_SECONDS).
DEFAULT_WAIT_TIMEOUT_SECONDS = 3600
POLL_INTERVAL_SECONDS = 10


class SdgError(Exception):
    """SDG run failed (missing seed dataset, unhealthy or wrong teacher,
    empty/degenerate/thin output)."""


def run_sdg(
    settings: S4Settings | None = None,
    client=None,
    teacher=None,
    run_flows=None,
) -> dict[str, int]:
    """Generate sdg_output.jsonl from the FT dataset; returns per-flow row counts.

    ``teacher`` is an OpenAI-compatible client (``models.list()`` is the
    health probe, and its response is checked against TEACHER_MODEL; its
    ``base_url`` is the endpoint the flows' LLM blocks generate against);
    ``run_flows(seed_rows, teacher)`` maps flow name to its generated rows.
    Both default to the sdg_hub/openai implementations.
    """
    settings = settings or S4Settings.from_env()
    client = client or s4_client(settings)
    teacher = teacher or _teacher_client()
    run_flows = run_flows or _run_flows

    seed_rows = _read_seed_rows(client, settings.bucket)
    _wait_for_teacher(teacher)
    generated = run_flows(seed_rows, teacher)

    counts = {flow_name: len(flow_rows) for flow_name, flow_rows in generated.items()}
    seed_count = len(seed_rows)
    for flow_name, count in counts.items():
        # Surface the seed → output ratio per flow: the shrinkage signal
        # the guards below act on.
        logger.info(
            "%s: %d of %d seed rows kept (%.0f%%)",
            flow_name,
            count,
            seed_count,
            100.0 * count / seed_count,
        )
    empty_flows = [flow_name for flow_name, count in counts.items() if count == 0]
    if empty_flows:
        # A single empty flow would silently truncate the training set
        # (the remaining flows' rows would overwrite the previous output),
        # so any zero-row flow fails the run.
        raise SdgError(
            f"refusing to overwrite s3://{settings.bucket}/{SDG_OUTPUT_S3_KEY} "
            f"with a partial SDG output (zero rows from: {', '.join(empty_flows)})"
        )
    minimum_rows = max(1, math.floor(seed_count * MIN_FLOW_OUTPUT_RATIO))
    thin_flows = [
        f"{flow_name} ({count} of {seed_count} seed rows)"
        for flow_name, count in counts.items()
        if count < minimum_rows
    ]
    if thin_flows:
        # Mostly-dropped rows mean mostly-garbage teacher completions
        # (see MIN_FLOW_OUTPUT_RATIO) — fail instead of training on a
        # sliver of the corpus.
        raise SdgError(
            f"refusing to overwrite s3://{settings.bucket}/{SDG_OUTPUT_S3_KEY} "
            f"with a partial SDG output (flows below the "
            f"{MIN_FLOW_OUTPUT_RATIO:.0%} seed-row floor: {', '.join(thin_flows)}; "
            f"the teacher's completions were mostly unparseable or "
            f"faithfulness-filtered)"
        )
    degenerate_flows = []
    for flow_name, flow_rows in generated.items():
        degenerate_rows = _degenerate_row_count(flow_rows)
        if degenerate_rows:
            degenerate_flows.append(f"{flow_name} ({degenerate_rows} of {len(flow_rows)} rows)")
    if degenerate_flows:
        # Rows with blank question/response look like healthy counts but
        # train on empty strings (see REQUIRED_GENERATED_COLUMNS).
        raise SdgError(
            f"refusing to overwrite s3://{settings.bucket}/{SDG_OUTPUT_S3_KEY} "
            f"with degenerate SDG output (blank {'/'.join(REQUIRED_GENERATED_COLUMNS)} "
            f"in: {', '.join(degenerate_flows)})"
        )
    rows = [row for flow_rows in generated.values() for row in flow_rows]
    body = "".join(json.dumps(row) + "\n" for row in rows).encode("utf-8")
    client.put_object(Bucket=settings.bucket, Key=SDG_OUTPUT_S3_KEY, Body=body)
    logger.info(
        "wrote %d SDG rows (%d flows) to s3://%s/%s",
        len(rows),
        len(generated),
        settings.bucket,
        SDG_OUTPUT_S3_KEY,
    )
    return counts


def _read_seed_rows(client, bucket: str) -> list[dict]:
    """The FT dataset rows the seed job wrote (single source of truth)."""
    try:
        body = client.get_object(Bucket=bucket, Key=FT_DATASET_S3_KEY)["Body"].read()
    except client.exceptions.ClientError as error:
        # The seed-corpus hint only fits a dataset that is genuinely
        # missing; AccessDenied/5xx mean the object exists but this
        # fetch failed, and the hint would send the user in the wrong
        # direction. Duck-typed on .response (test doubles may not
        # carry it) the same way _is_permanent_probe_error is.
        error_code = getattr(error, "response", {}).get("Error", {}).get("Code")
        hint = " (run 'python -m bootstrap seed-corpus' first)" if error_code == "NoSuchKey" else ""
        raise SdgError(
            f"cannot read the FT dataset s3://{bucket}/{FT_DATASET_S3_KEY}{hint}"
        ) from error
    rows = []
    for line_number, line in enumerate(body.decode().splitlines(), start=1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as error:
            raise SdgError(
                f"malformed JSON in s3://{bucket}/{FT_DATASET_S3_KEY} "
                f"at line {line_number}: {error.msg}"
            ) from error
    if not rows:
        raise SdgError(f"FT dataset s3://{bucket}/{FT_DATASET_S3_KEY} is empty")
    logger.info("loaded %d FT dataset rows", len(rows))
    return rows


def _degenerate_row_count(flow_rows: list[dict]) -> int:
    """Rows whose generated columns are missing or blank (see REQUIRED_GENERATED_COLUMNS)."""
    return sum(
        1
        for row in flow_rows
        if any(not _has_content(row, column) for column in REQUIRED_GENERATED_COLUMNS)
    )


def _has_content(row: dict, column: str) -> bool:
    value = row.get(column)
    return isinstance(value, str) and bool(value.strip())


def _is_permanent_probe_error(error: Exception) -> bool:
    """A probe failure that retrying cannot fix: an HTTP 4xx answer from the
    endpoint (wrong URL/path, auth failure, malformed request) means the
    teacher is misconfigured — retrying only burns the whole teacher-wait
    budget (SDG_WAIT_SECONDS, 60 minutes by default) inside the Job's 4-hour
    deadline. Connection failures and 5xx/429 are the not-ready-yet signals
    a vLLM server still loading its weights emits, and those are retried.
    Works duck-typed on ``status_code`` so test doubles need no openai
    dependency."""
    status_code = getattr(error, "status_code", None)
    if not isinstance(status_code, int):
        return False
    return 400 <= status_code < 500 and status_code != 429


def _check_served_model(served_models) -> None:
    """Fail fast when the configured teacher model is not among the served
    ids: the health probe alone passes (any served model answers /models),
    and the mismatch would otherwise surface hours later as a raw LiteLLM
    traceback deep inside generation."""
    teacher_model = os.environ.get(TEACHER_MODEL_ENV, DEFAULT_TEACHER_MODEL)
    served_ids = [
        model.get("id") if isinstance(model, dict) else model.id for model in served_models
    ]
    if teacher_model not in served_ids:
        raise SdgError(
            f"teacher endpoint is healthy but does not serve "
            f"{teacher_model!r} (served: {', '.join(map(str, served_ids)) or 'none'}); "
            f"check {TEACHER_MODEL_ENV} / the chart's sdg.teacherModel"
        )


def _wait_for_teacher(teacher, timeout_seconds: int | None = None) -> None:
    """Block until the teacher's /models responds (vLLM ready to serve) and
    confirms it serves the configured teacher model."""
    timeout_seconds = timeout_seconds or int(
        os.environ.get("SDG_WAIT_SECONDS", DEFAULT_WAIT_TIMEOUT_SECONDS)
    )
    deadline = time.monotonic() + timeout_seconds
    while True:
        try:
            served_models = teacher.models.list()
        except Exception as error:  # noqa: BLE001 - any probe error means not ready
            if _is_permanent_probe_error(error):
                raise SdgError(
                    f"teacher endpoint rejected the probe (permanent, not retried; "
                    f"check {TEACHER_API_BASE_ENV}/{TEACHER_MODEL_ENV}): {error}"
                ) from error
            if time.monotonic() > deadline:
                raise SdgError(
                    f"teacher not ready after {timeout_seconds}s "
                    f"({os.environ.get(TEACHER_API_BASE_ENV, DEFAULT_TEACHER_API_BASE)}): {error}"
                ) from error
            logger.info("waiting for teacher model ... (%s)", error)
            time.sleep(POLL_INTERVAL_SECONDS)
            continue
        # The endpoint is up — make sure it serves the model we generate
        # against (a mismatch is permanent, so no retry).
        _check_served_model(served_models)
        return


def _teacher_client():
    """OpenAI-compatible client for the in-cluster vLLM teacher Service."""
    from openai import OpenAI

    return OpenAI(
        base_url=os.environ.get(TEACHER_API_BASE_ENV, DEFAULT_TEACHER_API_BASE),
        api_key="EMPTY",
    )


def _flow_yaml_path(flow_name: str) -> str:
    """Absolute path of a bundled sdg_hub flow's flow.yaml."""
    import sdg_hub

    return str(Path(sdg_hub.__file__).parent / "flows" / flow_name / "flow.yaml")


def _litellm_model_string() -> str:
    """Model string for the flows' LLM blocks: LiteLLM routes
    ``hosted_vllm/<name>`` to an OpenAI-compatible api_base, and ``<name>``
    must equal the teacher vLLM's --served-model-name (the chart passes it
    as TEACHER_MODEL from the sdg.teacherModel value)."""
    return LITELLM_HOSTED_VLLM_PREFIX + os.environ.get(TEACHER_MODEL_ENV, DEFAULT_TEACHER_MODEL)


def _configure_completion_budget(flow, max_completions: int) -> None:
    """Floor every LLM block's max_tokens for reasoning teachers.

    sdg_hub's flows are tuned for non-reasoning teachers: the short-answer
    blocks (question lists) request as few as 256 completion tokens. A
    gpt-oss teacher spends the completion budget on its hidden reasoning
    channel first — at 256 the model hits finish_reason=length with
    content=None, the [QUESTION]-tag parser finds no tags, and the next
    block dies with EmptyDatasetError. Measured need for those blocks on
    gpt-oss-20b: ~900 tokens, so 2048 is the floor.
    """
    for block in flow.blocks:
        max_tokens = getattr(block, "max_tokens", None)
        if max_tokens is not None and max_tokens < MIN_LLM_COMPLETION_TOKENS:
            block.max_tokens = MIN_LLM_COMPLETION_TOKENS
        if max_completions and getattr(block, "n", 0) > max_completions:
            block.n = max_completions


def _run_flows(seed_rows: list[dict], teacher) -> dict[str, list[dict]]:
    """Run every knowledge-infusion flow over the seed rows via SDG Hub."""
    from datasets import Dataset
    from sdg_hub import Flow

    model = _litellm_model_string()
    api_base = str(teacher.base_url)
    max_completions = int(os.environ.get(MAX_COMPLETIONS_PER_PROMPT_ENV, "0"))
    if max_completions < 0:
        raise SdgError(f"{MAX_COMPLETIONS_PER_PROMPT_ENV} must be zero or a positive integer")
    seed_dataset = Dataset.from_list([{**row, **ICL_EXAMPLE} for row in seed_rows])
    generated: dict[str, list[dict]] = {}
    for flow_name in FLOW_NAMES:
        flow = Flow.from_yaml(_flow_yaml_path(flow_name))
        _configure_completion_budget(flow, max_completions)
        flow.set_model_config(
            model=model,
            api_base=api_base,
            api_key="EMPTY",
            timeout=int(os.environ.get(LITELLM_TIMEOUT_ENV, DEFAULT_LITELLM_TIMEOUT)),
        )
        result = flow.generate(seed_dataset)
        generated[flow_name] = result.to_list()
        logger.info("%s: %d rows", flow_name, len(generated[flow_name]))
    return generated
