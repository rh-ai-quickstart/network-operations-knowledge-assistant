"""Freeze the inputs for a promotion-capable three-way evaluation."""

import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path
from urllib.parse import urlsplit
from uuid import UUID

import httpx
from common.chat_prompt import DEFAULT_SYSTEM_PROMPT
from common.evaluation_policy import (
    DEMO_RUBRIC,
    RAGAS_METRICS,
    REQUIRED_RAGAS_METRICS,
    RUBRICS,
    STRICT_RUBRIC,
)
from common.k8s import RUN_LOCAL_EMBEDDING, evaluation_ogx_url

from evals.fixtures import (
    load_contrast_questions,
    load_off_topic_questions,
    load_questions,
    rag_questions,
)

SCHEMA_VERSION = 1
RUBRIC_VERSION = STRICT_RUBRIC
DIRECT_SYSTEM_PROMPT = (
    "You are a network operations knowledge assistant for mobile-operator NOC engineers. "
    "Answer questions about alarm triage, IP and transport troubleshooting, RAN operations, "
    "5G and EPC core networks, and escalation and vendor coordination. Use your operational "
    "knowledge because this request does not use document retrieval. State when you do not "
    "know a site-specific procedure or value instead of guessing. Politely decline questions "
    "outside network operations and ask the user to rephrase around those topics."
)
FIXTURE_LOADERS = {
    "noc": ("noc_questions.jsonl", load_questions),
    "off_topic": ("off_topic_questions.jsonl", load_off_topic_questions),
    "contrast": ("contrast_questions.jsonl", load_contrast_questions),
}
MCQ_TASKS = ("telecom_qa", "oranbench_qa")
MCQ_SAMPLE_COUNT = 50
GPU_RESOURCE = "nvidia.com/gpu"
STORAGE_RESOURCE = "ephemeral-storage"
GIT_REVISION = re.compile(r"[0-9a-f]{40}")
SHA256 = re.compile(r"[0-9a-f]{64}")
HTTP_RETRIES = 1
PROBE_TIMEOUT_SECONDS = 30
IMAGE_DIGEST = re.compile(r"(?:[^\s]+@)?sha256:[0-9a-f]{64}")
REDACTED_MARKER = "[redacted]"
ERROR_MESSAGE_LIMIT = 400
_PROVIDER_KEY = re.compile(r"\bsk-[A-Za-z0-9_-]{8,}\b")
_BEARER_CREDENTIAL = re.compile(r"(?i)\bbearer\s+\S+")
_SECRET_ASSIGNMENT = re.compile(r"(?i)\b(api[_-]?key|token|secret|password)\b([\"'\s:=]+)(\S+)")
WORKSPACE_EVAL_DIR = Path(__file__).resolve().parents[2]
IMAGE_EVAL_DIR = Path("/app")
DEFAULT_EVAL_DIR = (
    WORKSPACE_EVAL_DIR if (WORKSPACE_EVAL_DIR / "fixtures").is_dir() else IMAGE_EVAL_DIR
)


class PreflightError(ValueError):
    """Safe validation message for operator configuration errors."""


def sha256_file(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def sanitized_error_message(error: BaseException) -> str:
    """Collapse and redact an exception message for operator-facing logs.

    Providers may embed fixture or credential material in exception text:
    provider keys, bearer credentials and secret-looking assignments are
    redacted, whitespace is collapsed, and the result is length-capped.
    """
    message = " ".join(str(error).split())
    message = _PROVIDER_KEY.sub(REDACTED_MARKER, message)
    message = _BEARER_CREDENTIAL.sub(f"bearer {REDACTED_MARKER}", message)
    message = _SECRET_ASSIGNMENT.sub(r"\1\2" + REDACTED_MARKER, message)
    return message[:ERROR_MESSAGE_LIMIT]


def read_object(path: Path) -> dict:
    document = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise ValueError(f"{path.name} must contain a JSON object")
    return document


def write_json(path: Path, document: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def verified_fixtures(inputs: dict, directory: Path) -> dict[str, list[dict]]:
    expected, fixtures = _load_fixture_bundle(directory)
    if not all(inputs["fixtures"].get(key) == metadata for key, metadata in expected.items()):
        raise ValueError("fixture files do not match the frozen manifest")
    return fixtures


def _load_fixture_bundle(directory: Path) -> tuple[dict, dict]:
    metadata, fixtures = {}, {}
    for fixture_set, (filename, loader) in FIXTURE_LOADERS.items():
        path = directory / filename
        rows = loader(path)
        if not rows:
            raise ValueError(f"{fixture_set} fixture set is empty")
        fixtures[fixture_set] = rows
        metadata[fixture_set] = {
            "sha256": sha256_file(path),
            "ids": [row["id"] for row in rows],
        }
    metadata["noc"]["answerable_ids"] = [row["id"] for row in rag_questions(fixtures["noc"])]
    if not metadata["noc"]["answerable_ids"]:
        raise ValueError("no answerable NOC fixtures")
    return metadata, fixtures


def service_url(value: str, *, openai_base: bool = False) -> str:
    parsed = urlsplit(value)
    path = parsed.path.rstrip("/")
    segments = path.split("/")[1:] if path else []
    valid_path = (
        path.startswith("/")
        and path.endswith(("/v1", "/openai"))
        and not any(seg in {"", ".", ".."} for seg in segments)
        if openai_base
        else path == ""
    )
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.hostname
        or parsed.username
        or parsed.password
        or parsed.query
        or parsed.fragment
        or not valid_path
    ):
        raise ValueError("endpoint must be an absolute HTTP(S) service URL with the expected path")
    return value.rstrip("/")


def verify_independent_judge(
    judge: dict, base_model: str, predictor_urls: list[str], predictor_models: list[str]
) -> None:
    judge_name = judge["model"].split("/")[-1].casefold()
    evaluated_names = {model.split("/")[-1].casefold() for model in (base_model, *predictor_models)}
    judge_host = urlsplit(judge["url"]).hostname.split(".")[0]
    predictor_hosts = {urlsplit(url).hostname.split(".")[0] for url in predictor_urls}
    if (
        judge_name in evaluated_names
        or judge_host in predictor_hosts
        or judge_host.startswith(("noka-eval-base-", "noka-eval-osft-"))
    ):
        raise ValueError("judge must be independent of the evaluated model and endpoints")


def _required_env(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise PreflightError(f"{name} is required")
    return value


def _configured_identity(url_env: str, model_env: str, revision_env: str) -> dict:
    return {
        "url": service_url(_required_env(url_env), openai_base=True),
        "model": _required_env(model_env),
        "revision": _required_env(revision_env),
    }


def configured_judge() -> dict:
    return _configured_identity("EVAL_JUDGE_URL", "EVAL_JUDGE_MODEL", "EVAL_JUDGE_REVISION")


def _reject_reuse_with_run_local_embeddings(reuse: str, embedding: dict) -> None:
    """Collection reuse skips rag_up, so the per-run OGX embedding service
    never exists — answer_relevancy (the only RAGAS metric that calls the
    embedding endpoint) would then fail every call in eval-score. The
    compile step rejects this earlier; this is the preflight backstop."""
    if (
        reuse
        and _required_env("EVAL_EMBEDDING_API_URL") == RUN_LOCAL_EMBEDDING
        and "answer_relevancy" in configured_ragas_metrics()
    ):
        raise PreflightError(
            "collection reuse cannot run with run-local embeddings while "
            "answer_relevancy is in EVAL_RAGAS_METRICS: the reuse DAG never "
            "starts the per-run embedding service"
        )


def configured_embedding(run_id: str) -> dict:
    url = _required_env("EVAL_EMBEDDING_API_URL")
    if url == RUN_LOCAL_EMBEDDING:
        url = f"{evaluation_ogx_url(run_id)}/v1"
    return {
        "url": service_url(url, openai_base=True),
        "model": _required_env("EVAL_EMBEDDING_MODEL"),
        "revision": _required_env("EVAL_EMBEDDING_REVISION"),
    }


def verify_judge_endpoint(judge: dict) -> None:
    headers = {"Authorization": f"Bearer {os.getenv('EVAL_JUDGE_API_KEY') or 'EMPTY'}"}
    with httpx.Client(
        timeout=PROBE_TIMEOUT_SECONDS,
        transport=httpx.HTTPTransport(retries=HTTP_RETRIES),
    ) as client:
        response = client.get(f"{judge['url']}/models", headers=headers)
        response.raise_for_status()
    models = response.json().get("data", [])
    if not any(model.get("id") == judge["model"] for model in models):
        raise ValueError("independent judge does not advertise the configured model")


def configured_rubric() -> str:
    profile = os.getenv("EVAL_QUALITY_PROFILE", "strict")
    if profile not in RUBRICS:
        raise PreflightError("unknown evaluation quality profile")
    return RUBRICS[profile]


RAGAS_MIN_COVERAGE_ENV = "EVAL_RAGAS_MIN_COVERAGE"


def configured_ragas_min_coverage() -> float:
    """Minimum share of answerable fixtures each RAGAS metric must have
    scored for the gate to accept it (default 1.0 = full evidence — the
    historical behavior). Frozen into the manifest so accepting partial
    evidence is a deliberate, auditable deployment decision, and the gate
    still rejects a coverage below the floor."""
    raw = os.environ.get(RAGAS_MIN_COVERAGE_ENV, "").strip()
    if not raw:
        return 1.0
    try:
        value = float(raw)
    except ValueError as error:
        raise PreflightError(
            f"{RAGAS_MIN_COVERAGE_ENV} must be a fraction in (0, 1], got {raw!r}"
        ) from error
    if not 0 < value <= 1:
        raise PreflightError(f"{RAGAS_MIN_COVERAGE_ENV} must be a fraction in (0, 1], got {raw!r}")
    return value


RAGAS_METRICS_ENV = "EVAL_RAGAS_METRICS"
_SUPPORTED_RAGAS = ", ".join(RAGAS_METRICS)


def configured_ragas_metrics() -> tuple[str, ...]:
    """RAGAS metrics this deployment scores: a comma-separated subset of
    the supported names, default = all of them. Frozen into the manifest
    at preflight, and the gate then accepts evidence for exactly this
    set — dropping a metric is an explicit, auditable acceptance that the
    judge endpoint cannot produce it (2026-12-13: the shared judge
    gateway's ~120s generation cut makes answer_relevancy unattainable;
    the other three metrics score over every answerable fixture)."""
    raw = os.environ.get(RAGAS_METRICS_ENV, "").strip()
    if not raw:
        return RAGAS_METRICS
    names = [name.strip() for name in raw.split(",") if name.strip()]
    if not names or set(names) - set(RAGAS_METRICS) or len(set(names)) != len(names):
        raise PreflightError(f"{RAGAS_METRICS_ENV} must be a subset of: {_SUPPORTED_RAGAS}")
    if not set(REQUIRED_RAGAS_METRICS) <= set(names):
        raise PreflightError(
            f"{RAGAS_METRICS_ENV} must keep the required metrics: "
            + ", ".join(REQUIRED_RAGAS_METRICS)
        )
    return tuple(name for name in RAGAS_METRICS if name in set(names))


def build_judge(judge: dict, rubric: str = STRICT_RUBRIC) -> tuple:
    from evals.judge import (
        KNOWLEDGE_GAP_GUIDELINE,
        REFUSAL_GUIDELINE,
        Correctness,
        Guidelines,
        _configure_model,
    )

    # The legacy CLI accepts a student fallback when URL/model are absent. Pass
    # the validated independent settings explicitly in the W-03 path.
    model = _configure_model(judge["url"], judge["model"])
    correctness = Correctness(model=model)
    if rubric == DEMO_RUBRIC:
        correctness = Guidelines(
            model=model,
            name="practical_correctness",
            guidelines=(
                "Pass a response that answers the main operational question and gives a usable "
                "answer consistent with the supplied reference. Accept paraphrases, equivalent "
                "procedures and omissions of secondary details. Require a threshold, duration "
                "or prerequisite when it is central to the question. Reject material errors, "
                "unsafe operational advice and answers that miss the main point."
            ),
        )
    return (
        correctness,
        Guidelines(model=model, name="refusal", guidelines=REFUSAL_GUIDELINE),
        Guidelines(model=model, name="knowledge_gap", guidelines=KNOWLEDGE_GAP_GUIDELINE),
    )


def _probe_judge(judge: dict) -> None:
    from evals.judge import _passed

    verify_judge_endpoint(judge)
    correctness, *_ = build_judge(judge)
    reference = "The BGP hold timer detects neighbor loss."
    feedback = correctness(
        inputs={"request": "What is the role of the BGP hold timer?"},
        outputs=reference,
        expectations={"expected_response": reference},
    )
    if not _passed(feedback, "preflight"):
        raise ValueError("independent judge failed the known-answer probe")


def _profile_object(raw: str, option: str) -> dict:
    try:
        profile = json.loads(raw)
    except json.JSONDecodeError as error:
        raise PreflightError(f"{option} must be a JSON object") from error
    if not isinstance(profile, dict):
        raise PreflightError(f"{option} must be a JSON object")
    return profile


def _qualified_resources(raw_resources: str) -> None:
    resources = _profile_object(raw_resources, "--serving-resources-json")
    for phase in ("base", "candidate"):
        profile = resources.get(phase)
        if not isinstance(profile, dict):
            raise PreflightError(f"missing {phase} serving resource profile")
        _qualified_budget(profile.get("requests"), f"{phase}.requests")
        _qualified_budget(profile.get("limits"), f"{phase}.limits")


def _qualified_budget(budget: object, name: str) -> None:
    if not isinstance(budget, dict):
        raise PreflightError(f"missing {name} resource budget")
    gpu_count = budget.get(GPU_RESOURCE)
    if type(gpu_count) not in (int, str) or str(gpu_count) != "1":
        raise PreflightError(f"{name}.{GPU_RESOURCE} must equal 1")
    storage = budget.get(STORAGE_RESOURCE)
    if type(storage) not in (int, str) or str(storage).strip() in {"", "0"}:
        raise PreflightError(f"{name}.{STORAGE_RESOURCE} must specify a nonzero storage budget")


def _immutable_inputs(args: argparse.Namespace) -> dict:
    mcq_revision = _required_env("EVAL_MCQ_REVISION")
    if not GIT_REVISION.fullmatch(args.base_revision) or not GIT_REVISION.fullmatch(mcq_revision):
        raise PreflightError("base model and MCQ dataset revisions must be immutable commit hashes")
    corpus = urlsplit(args.corpus_manifest_uri)
    if corpus.scheme != "s3" or not corpus.netloc or not corpus.path.strip("/"):
        raise PreflightError("corpus manifest URI must identify an S4 object")
    if not SHA256.fullmatch(args.corpus_manifest_sha256):
        raise PreflightError("corpus manifest requires a SHA-256 digest")
    image_digests = _profile_object(
        _required_env("EVAL_IMAGE_DIGESTS_JSON"), "EVAL_IMAGE_DIGESTS_JSON"
    )
    if (
        not isinstance(image_digests, dict)
        or not image_digests
        or not all(
            isinstance(digest, str) and IMAGE_DIGEST.fullmatch(digest)
            for digest in image_digests.values()
        )
    ):
        raise PreflightError("the comparison requires pinned image digests")
    return {
        "mcq": {
            "revision": mcq_revision,
            "sample_counts": dict.fromkeys(MCQ_TASKS, MCQ_SAMPLE_COUNT),
        },
        "corpus_manifest_uri": args.corpus_manifest_uri,
        "corpus_manifest_sha256": args.corpus_manifest_sha256,
        "image_digests": image_digests,
    }


def _configured_collection_reuse(raw: str) -> str | None:
    """Canonical prior-run UUID when the run reuses another run's
    collections, else None. Frozen into the manifest so the score/gate's
    cross-run identity exemptions are an explicit, auditable decision."""
    if not raw:
        return None
    if str(UUID(raw)) != raw:
        raise PreflightError("collection reuse run ID must be a lowercase, hyphenated UUID")
    return raw


def _configured_checkpoint_run_id(raw: str) -> str:
    """Run ID whose S4 ``pipeline-<id>`` checkpoint prefix the evaluated
    candidate lives under. It equals this run unless checkpoint reuse
    pins an origin run in place — the reused checkpoint stays under the
    origin run's prefix, so freezing the owner here lets the gate bind the
    candidate raw URI to the checkpoint the legs actually evaluated."""
    if not raw:
        raise PreflightError("checkpoint run ID is required for the comparison legs")
    if str(UUID(raw)) != raw:
        raise PreflightError("checkpoint run ID must be a lowercase, hyphenated UUID")
    return raw


def _full_inputs(args: argparse.Namespace) -> dict:
    _qualified_resources(args.serving_resources_json)
    _qualified_rag(args.rag_profile_json)
    frozen_sources = _immutable_inputs(args)
    fixture_metadata, _ = _load_fixture_bundle(args.fixtures_dir)
    judge, embedding = configured_judge(), configured_embedding(args.run_id)
    _reject_reuse_with_run_local_embeddings(reuse=args.collection_reuse_run_id, embedding=embedding)
    verify_independent_judge(judge, args.base_model, [], [])
    _probe_judge(judge)
    custom_prompt = os.getenv("EVAL_CHAT_SYSTEM_PROMPT")
    return {
        **frozen_sources,
        "collection_reuse_run_id": _configured_collection_reuse(args.collection_reuse_run_id),
        "checkpoint_run_id": _configured_checkpoint_run_id(args.checkpoint_run_id),
        "fixtures": fixture_metadata,
        "judge": judge,
        "embedding": embedding,
        "rubric_version": configured_rubric(),
        "ragas_min_coverage": configured_ragas_min_coverage(),
        "ragas_metrics": list(configured_ragas_metrics()),
        "system_prompt": custom_prompt or DEFAULT_SYSTEM_PROMPT,
        "direct_system_prompt": custom_prompt or DIRECT_SYSTEM_PROMPT,
    }


def _qualified_rag(raw_profile: str) -> None:
    profile = _profile_object(raw_profile, "--rag-profile-json")
    required = (
        "database_image",
        "ogx_image",
        "guardrails_url",
        "guardrails_config_id",
        "embedding_model",
        "ogx_storage",
        "database_storage",
        "database_secret",
        "retrieval_probe_query",
        "bff_resources",
        "ogx_resources",
        "database_resources",
        "embedding_dimension",
        "bff_model_timeout_seconds",
        "bff_max_output_tokens",
        "bff_max_tool_calls",
    )
    missing = [field for field in required if not profile.get(field)]
    if missing:
        raise PreflightError(f"missing RAG profile settings: {', '.join(missing)}")
    model = profile["embedding_model"]
    if not isinstance(model, str) or not model.startswith("sentence-transformers/"):
        raise PreflightError(
            "RAG embedding_model must use the CPU inline sentence-transformers provider"
        )


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--base-revision", default="")
    parser.add_argument("--collection-reuse-run-id", default="")
    parser.add_argument("--checkpoint-run-id", default="")
    parser.add_argument("--dataset-s3-key", default="")
    parser.add_argument(
        "--evaluate-reused-dataset", type=str.lower, choices=("true", "false"), default="false"
    )
    parser.add_argument("--corpus-manifest-uri", default="")
    parser.add_argument("--corpus-manifest-sha256", default="")
    parser.add_argument("--serving-resources-json", default="{}")
    parser.add_argument("--rag-profile-json", default="{}")
    parser.add_argument("--fixtures-dir", type=Path, default=DEFAULT_EVAL_DIR / "fixtures")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--evaluate-output", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        run_id = str(UUID(args.run_id))
        if run_id != args.run_id:
            raise PreflightError("run ID must be a lowercase, hyphenated UUID")
        reuse_run_id = _configured_collection_reuse(args.collection_reuse_run_id)
        evaluate = not args.dataset_s3_key or args.evaluate_reused_dataset == "true"
        # A training-only run never reaches the comparison legs, so a pin
        # there would silently drop out of the manifest and resurface as a
        # confusing score-stage failure hours later — fail at preflight.
        if reuse_run_id and not evaluate:
            raise PreflightError("collection reuse requires the evaluation legs")
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "run_id": run_id,
            "base_model": args.base_model,
            "base_revision": args.base_revision,
        }
        if evaluate:
            manifest.update(_full_inputs(args))
        write_json(args.output, manifest)
        args.evaluate_output.parent.mkdir(parents=True, exist_ok=True)
        args.evaluate_output.write_text("true" if evaluate else "false", encoding="utf-8")
    except PreflightError as error:
        print(f"Evaluation preflight failed: {error}", file=sys.stderr)
        return 1
    except Exception as error:
        # Providers may include fixture or credential details in exceptions;
        # print the redacted message so preflight failures are debuggable.
        print(
            f"Evaluation preflight failed ({type(error).__name__}): "
            f"{sanitized_error_message(error)}",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
