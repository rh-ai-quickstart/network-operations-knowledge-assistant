"""Run the SDG knowledge-tuning flows in-cluster against a vLLM teacher.

Ports ``notebooks/sdg/knowledge_tuning.ipynb`` into a Job-runnable command:
reads the FT dataset the seed job wrote (``sdg/ft_dataset.jsonl``), runs the
four SDG Hub ``knowledge_infusion`` flows against the teacher model's
OpenAI-compatible endpoint, and uploads the concatenated output to S4 as
``sdg/sdg_output.jsonl`` — the same object the notebook produced by hand, so
the OSFT fine-tuning step and the eval fixtures need no manual notebook run.

The teacher endpoint is probed for health first (a freshly deployed vLLM
predictor downloads its weights before serving), so this is safe to run as a
post-install/upgrade hook right after the teacher InferenceService is
rendered. ``sdg_hub``, ``datasets``, and ``openai`` are imported lazily
inside the default collaborators — they are the ``sdg`` optional dependency
group, not core bootstrap requirements, and unit tests inject doubles.
"""

import json
import logging
import os
import time

from bootstrap.docling_parse import FT_DATASET_S3_KEY
from bootstrap.s4 import S4Settings, s4_client

logger = logging.getLogger(__name__)

# The four knowledge-infusion flows the notebook runs over the FT dataset;
# concatenated they form the mixed summary + Q&A training set.
FLOW_NAMES = (
    "knowledge_infusion/enhanced_multi_summary_qa/extractive_summary.yaml",
    "knowledge_infusion/enhanced_multi_summary_qa/detailed_summary.yaml",
    "knowledge_infusion/enhanced_multi_summary_qa/key_facts.yaml",
    "knowledge_infusion/enhanced_multi_summary_qa/doc_direct_qa.yaml",
)
# Output object: the notebook's manual upload target, consumed by the OSFT
# notebook and the eval fixtures (also in artifacts.py DEFAULT_ARTIFACTS).
SDG_OUTPUT_S3_KEY = "sdg/sdg_output.jsonl"
# Teacher endpoint: the Service the llm-service subchart renders for the
# teacher model (chart values sdg.teacher.url / llm-service.models key).
DEFAULT_TEACHER_API_BASE = "http://gpt-oss-120b-vllm:80/v1"
TEACHER_API_BASE_ENV = "VLLM_API_BASE"
TEACHER_MODEL_ENV = "TEACHER_MODEL"
# How long to wait for the teacher to pass /models before giving up.
DEFAULT_WAIT_TIMEOUT_SECONDS = 1800
POLL_INTERVAL_SECONDS = 10


class SdgError(Exception):
    """SDG run failed (missing seed dataset, unhealthy teacher, empty output)."""


def run_sdg(
    settings: S4Settings | None = None,
    client=None,
    teacher=None,
    run_flows=None,
) -> dict[str, int]:
    """Generate sdg_output.jsonl from the FT dataset; returns per-flow row counts.

    ``teacher`` is an OpenAI-compatible client (``models.list()`` as the
    health probe); ``run_flows(seed_rows, teacher)`` maps flow name to its
    generated rows. Both default to the sdg_hub/openai implementations.
    """
    settings = settings or S4Settings.from_env()
    client = client or s4_client(settings)
    teacher = teacher or _teacher_client()
    run_flows = run_flows or _run_flows

    seed_rows = _read_seed_rows(client, settings.bucket)
    _wait_for_teacher(teacher)
    generated = run_flows(seed_rows, teacher)

    rows = [row for flow_rows in generated.values() for row in flow_rows]
    if not rows:
        raise SdgError(
            f"refusing to overwrite s3://{settings.bucket}/{SDG_OUTPUT_S3_KEY} "
            "with an empty SDG output (all flows generated zero rows)"
        )
    body = "".join(json.dumps(row) + "\n" for row in rows).encode("utf-8")
    client.put_object(Bucket=settings.bucket, Key=SDG_OUTPUT_S3_KEY, Body=body)
    logger.info(
        "wrote %d SDG rows (%d flows) to s3://%s/%s",
        len(rows),
        len(generated),
        settings.bucket,
        SDG_OUTPUT_S3_KEY,
    )
    return {flow_name: len(flow_rows) for flow_name, flow_rows in generated.items()}


def _read_seed_rows(client, bucket: str) -> list[dict]:
    """The FT dataset rows the seed job wrote (single source of truth)."""
    try:
        body = client.get_object(Bucket=bucket, Key=FT_DATASET_S3_KEY)["Body"].read()
    except client.exceptions.ClientError as error:
        raise SdgError(
            f"cannot read the FT dataset s3://{bucket}/{FT_DATASET_S3_KEY} "
            "(run 'python -m bootstrap seed-corpus' first)"
        ) from error
    rows = [json.loads(line) for line in body.decode().splitlines() if line.strip()]
    if not rows:
        raise SdgError(f"FT dataset s3://{bucket}/{FT_DATASET_S3_KEY} is empty")
    logger.info("loaded %d FT dataset rows", len(rows))
    return rows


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
            if time.monotonic() > deadline:
                raise SdgError(
                    f"teacher not ready after {timeout_seconds}s "
                    f"({os.environ.get(TEACHER_API_BASE_ENV, DEFAULT_TEACHER_API_BASE)}): {error}"
                ) from error
            logger.info("waiting for teacher model ...")
            time.sleep(POLL_INTERVAL_SECONDS)


def _teacher_client():
    """OpenAI-compatible client for the in-cluster vLLM teacher Service."""
    from openai import OpenAI

    return OpenAI(
        base_url=os.environ.get(TEACHER_API_BASE_ENV, DEFAULT_TEACHER_API_BASE),
        api_key="EMPTY",
    )


def _run_flows(seed_rows: list[dict], teacher) -> dict[str, list[dict]]:
    """Run every knowledge-infusion flow over the seed rows via SDG Hub."""
    from datasets import Dataset
    from sdg_hub import Flow

    seed_dataset = Dataset.from_list(seed_rows)
    generated: dict[str, list[dict]] = {}
    for flow_name in FLOW_NAMES:
        flow = Flow.from_yaml(flow_name)
        flow.set_client(teacher)
        result = flow.generate(seed_dataset)
        generated[flow_name] = result.to_list()
        logger.info("%s: %d rows", flow_name, len(generated[flow_name]))
    return generated
