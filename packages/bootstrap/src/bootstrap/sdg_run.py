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
predictor downloads its weights before serving), so this is safe to run as a
post-install/upgrade hook right after the teacher InferenceService is
rendered. ``sdg_hub``, ``datasets``, and ``openai`` are imported lazily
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
# Teacher endpoint: the Service the llm-service subchart renders for the
# teacher model (chart values sdg.teacherUrl / llm-service.models key).
DEFAULT_TEACHER_API_BASE = "http://gpt-oss-120b-vllm:80/v1"
TEACHER_API_BASE_ENV = "VLLM_API_BASE"
# Teacher model: must equal the teacher vLLM's --served-model-name (the
# subchart renders it from the llm-service.models.<key>.id value).
TEACHER_MODEL_ENV = "TEACHER_MODEL"
DEFAULT_TEACHER_MODEL = "openai/gpt-oss-120b"
# LiteLLM provider prefix that routes the flows' LLM blocks to an
# OpenAI-compatible api_base (sdg_hub docs use the same format).
LITELLM_HOSTED_VLLM_PREFIX = "hosted_vllm/"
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
# How long to wait for the teacher to pass /models before giving up.
DEFAULT_WAIT_TIMEOUT_SECONDS = 1800
POLL_INTERVAL_SECONDS = 10


class SdgError(Exception):
    """SDG run failed (missing seed dataset, unhealthy teacher, empty/degenerate output)."""


def run_sdg(
    settings: S4Settings | None = None,
    client=None,
    teacher=None,
    run_flows=None,
) -> dict[str, int]:
    """Generate sdg_output.jsonl from the FT dataset; returns per-flow row counts.

    ``teacher`` is an OpenAI-compatible client (``models.list()`` is the
    health probe; its ``base_url`` is the endpoint the flows' LLM blocks
    generate against); ``run_flows(seed_rows, teacher)`` maps flow name to
    its generated rows. Both default to the sdg_hub/openai implementations.
    """
    settings = settings or S4Settings.from_env()
    client = client or s4_client(settings)
    teacher = teacher or _teacher_client()
    run_flows = run_flows or _run_flows

    seed_rows = _read_seed_rows(client, settings.bucket)
    _wait_for_teacher(teacher)
    generated = run_flows(seed_rows, teacher)

    counts = {flow_name: len(flow_rows) for flow_name, flow_rows in generated.items()}
    empty_flows = [flow_name for flow_name, count in counts.items() if count == 0]
    if empty_flows:
        # A single empty flow would silently truncate the training set
        # (the remaining flows' rows would overwrite the previous output),
        # so any zero-row flow fails the run.
        raise SdgError(
            f"refusing to overwrite s3://{settings.bucket}/{SDG_OUTPUT_S3_KEY} "
            f"with a partial SDG output (zero rows from: {', '.join(empty_flows)})"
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
        raise SdgError(
            f"cannot read the FT dataset s3://{bucket}/{FT_DATASET_S3_KEY} "
            "(run 'python -m bootstrap seed-corpus' first)"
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
    teacher is misconfigured — retrying only burns the Job's whole
    30-minute budget. Connection failures and 5xx/429 are the not-ready-yet
    signals a vLLM predictor still loading its weights emits, and those are
    retried. Works duck-typed on ``status_code`` so test doubles need no
    openai dependency."""
    status_code = getattr(error, "status_code", None)
    if not isinstance(status_code, int):
        return False
    return 400 <= status_code < 500 and status_code != 429


def _wait_for_teacher(teacher, timeout_seconds: int | None = None) -> None:
    """Block until the teacher's /models responds (vLLM ready to serve)."""
    timeout_seconds = timeout_seconds or int(
        os.environ.get("SDG_WAIT_SECONDS", DEFAULT_WAIT_TIMEOUT_SECONDS)
    )
    deadline = time.monotonic() + timeout_seconds
    while True:
        try:
            teacher.models.list()
            return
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


def _run_flows(seed_rows: list[dict], teacher) -> dict[str, list[dict]]:
    """Run every knowledge-infusion flow over the seed rows via SDG Hub."""
    from datasets import Dataset
    from sdg_hub import Flow

    model = _litellm_model_string()
    api_base = str(teacher.base_url)
    seed_dataset = Dataset.from_list([{**row, **ICL_EXAMPLE} for row in seed_rows])
    generated: dict[str, list[dict]] = {}
    for flow_name in FLOW_NAMES:
        flow = Flow.from_yaml(_flow_yaml_path(flow_name))
        flow.set_model_config(model=model, api_base=api_base, api_key="EMPTY")
        result = flow.generate(seed_dataset)
        generated[flow_name] = result.to_list()
        logger.info("%s: %d rows", flow_name, len(generated[flow_name]))
    return generated
