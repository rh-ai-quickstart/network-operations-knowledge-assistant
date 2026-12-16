"""Compile the fine-tuning pipeline into the chart's checked-in manifest.

``make pipelines-compile`` (or ``python -m noka_pipeline.compile``) reads
chart/values.yaml — the single source of truth — plus any overlay values
files (same composition order ``make deploy`` uses, e.g. values-gpu.yaml
for GPU tolerations), builds a PipelineConfig, and compiles the pipeline
into chart/files/pipeline-manifest.yaml: a Pipeline + PipelineVersion CR
pair (``pipelines.kubeflow.org/v2beta1``) that chart/templates/pipeline.yaml
renders verbatim, gated on pipelines.enabled. DSPO picks the version up
from its Kubernetes-native pipeline store (DSPA ``apiServer.pipelineStore:
kubernetes``), and runs are triggered against it by
``python -m noka_pipeline.trigger`` / ``make pipeline-run``.

Images are baked by reference (registry/tag from values) — the repo's
same-tag re-push convention (``make build-and-deploy`` re-pushes
``global.imageTag``) means a regenerated manifest is only needed when the
pipeline SHAPE changes, not when images are rebuilt. The namespace is
NOT baked: the manifest carries ``NAMESPACE_PLACEHOLDER`` wherever the
deploy namespace belongs (CR ``metadata.namespace``, MLflow workspace),
and ``chart/templates/pipeline.yaml`` substitutes the Helm release
namespace at render time — one manifest serves every namespace. A custom
registry deployment regenerates with its values:
``pipelines-compile HELM_SET=--set global.imageRegistry=...`` style flags
are not needed — pass the same ``-f``/``--set`` inputs as the deploy.

The committed manifest tracks the DEFAULT chart values (values.yaml
alone): ``make pipelines-compile SERVING_DEVICE=gpu`` layers
values-gpu.yaml and bakes a GPU-flavored manifest (GPU tolerations,
32k args) that is a local deploy artifact for a GPU pipeline deploy —
committing it fails the compile-and-diff test in tests/test_compile.py
on purpose, since the repo carries one canonical manifest and it must
match the default serving shape.
"""

import argparse
import copy
import math
import re
import sys
from dataclasses import replace
from pathlib import Path

import yaml
from common.evaluation_policy import RAGAS_METRICS, REQUIRED_RAGAS_METRICS
from common.k8s import RUN_LOCAL_EMBEDDING
from common.telecom_gate import DEFAULT_DEMO_MIN_CORRECT, validate_demo_min_correct
from kfp.compiler import Compiler
from kfp.compiler.compiler_utils import KubernetesManifestOptions

from noka_pipeline.candidate_gate import (
    GATE_DISPLAY_NAME,
    GATE_NAME,
    build_candidate_gate,
)
from noka_pipeline.definition import (
    PIPELINE_DISPLAY_NAME,
    PIPELINE_NAME,
    PipelineConfig,
    PipelineImages,
    StepTimeouts,
    build_fine_tuning_pipeline,
)

# packages/pipeline/src/noka_pipeline/compile.py -> repo root
REPO_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_VALUES = REPO_ROOT / "chart" / "values.yaml"
DEFAULT_OUTPUT = REPO_ROOT / "chart" / "files" / "pipeline-manifest.yaml"
TRAIN_MANIFEST = "pipeline-train-manifest.yaml"
GATE_MANIFEST = "pipeline-gate-manifest.yaml"

# Baked into the manifest wherever the namespace belongs; Helm substitutes
# the release namespace at render time. Keep in sync with the replace() in
# chart/templates/pipeline.yaml.
NAMESPACE_PLACEHOLDER = "NAMESPACE"


def deep_merge(base: dict, overlay: dict) -> dict:
    """Helm-style values merge: dicts merge recursively, everything else
    (lists included) is replaced wholesale."""
    merged = copy.deepcopy(base)
    for key, value in overlay.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def load_values(paths: list[Path]) -> dict:
    """Load values files in order, each overlaying the previous."""
    merged: dict = {}
    for path in paths:
        with open(path, encoding="utf-8") as values_file:
            merged = deep_merge(merged, yaml.safe_load(values_file) or {})
    return merged


def _serving_model(values: dict, base_model: str) -> dict:
    """The llm-service model entry serving ``base_model`` (matched by its
    ``id``, the same value osft.baseModel carries) — the per-run eval
    InferenceService serves the tuned checkpoint of THAT model, so its
    args/resources/tolerations come from here."""
    models = values["llm-service"]["models"]
    matches = [model for model in models.values() if model.get("id") == base_model]
    if len(matches) != 1:
        raise SystemExit(
            f"expected exactly one llm-service model with id {base_model!r} "
            f"(osft.baseModel), found {len(matches)}: {sorted(models)}"
        )
    return matches[0]


def _without_download_dir(vllm_args: list[str]) -> list[str]:
    """Drop the model-cache PVC ``--download-dir`` pair: the per-run eval
    InferenceService serves the checkpoint from an emptyDir, not the
    chart's shared model-cache PVC."""
    filtered = list(vllm_args)
    if "--download-dir" in filtered:
        index = filtered.index("--download-dir")
        del filtered[index : index + 2]
    return filtered


def pipeline_name_from_values(values: dict) -> str:
    """The pipeline's name (chart value ``pipelines.pipelineName``),
    falling back to the packaged default. Compile bakes it into the
    manifest; the trigger uses it only as the run-name prefix (pipeline
    lookup goes by the constant display name)."""
    return (values.get("pipelines") or {}).get("pipelineName") or PIPELINE_NAME


# OGX provider_id hosting the embedding model per embedding.provider —
# mirrors the chart's noka.embeddingProviderId helper, so the baked
# EVAL_EMBEDDING_MODEL env cannot drift from the run-config's registered
# identifier. Absent provider means "inline" (synthetic/minimal values
# files need not carry the key).
EMBEDDING_PROVIDER_PREFIXES = {"inline": "sentence-transformers", "vllm": "embedding-vllm"}


def _embedding_model(values: dict) -> str:
    """The OGX embedding identifier ``<provider_id>/<model_id>``."""
    embedding = values["embedding"]
    provider = embedding.get("provider") or "inline"
    prefix = EMBEDDING_PROVIDER_PREFIXES.get(provider)
    if prefix is None:
        raise SystemExit(
            f"embedding.provider must be one of {sorted(EMBEDDING_PROVIDER_PREFIXES)},"
            f" got {provider!r}"
        )
    return f"{prefix}/{embedding['modelId']}"


# Unknown keys are typos that must fail loudly, not fall back to defaults.
TIMEOUT_KEYS = {
    "sdgSeconds": "sdg",
    "trainSeconds": "train",
    "evalsSeconds": "evals",
    "endpointsSeconds": "endpoints",
    "promoteSeconds": "promote",
}


def _step_timeouts(pipelines_values: dict) -> StepTimeouts:
    """Per-step wall-clock caps from ``pipelines.timeouts`` chart values.

    Absent or null keys default to the packaged constant (synthetic/
    minimal values files need not carry the block; a null value is
    Helm's "unset"). A scalar block, unknown keys, booleans, fractional
    or non-finite seconds, non-numeric values, and non-positive values
    all fail loudly here, naming the key — instead of a raw traceback, a
    silently-ignored typo, ``int(True)`` baking a 1-second cap, or a pod
    Kubernetes rejects at admission hours into a run."""
    raw = pipelines_values.get("timeouts")
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise SystemExit(
            f"pipelines.timeouts must be a mapping with keys {sorted(TIMEOUT_KEYS)}, got {raw!r}"
        )
    unknown = sorted(set(raw) - set(TIMEOUT_KEYS))
    if unknown:
        raise SystemExit(
            f"unknown pipelines.timeouts keys {unknown}; expected {sorted(TIMEOUT_KEYS)}"
        )
    defaults = StepTimeouts()
    seconds_by_field = {field: getattr(defaults, field) for field in TIMEOUT_KEYS.values()}
    for key, field in TIMEOUT_KEYS.items():
        value = raw.get(key)
        if value is None:
            continue
        if isinstance(value, bool):
            raise SystemExit(
                f"pipelines.timeouts.{key} must be an integer number of seconds, got {value!r}"
            )
        if isinstance(value, float) and (not math.isfinite(value) or not value.is_integer()):
            raise SystemExit(
                f"pipelines.timeouts.{key} must be an integer number of seconds, got {value!r}"
            )
        try:
            seconds = int(value)
        except (TypeError, ValueError):
            raise SystemExit(
                f"pipelines.timeouts.{key} must be an integer number of seconds, got {value!r}"
            ) from None
        if seconds <= 0:
            raise SystemExit(f"pipelines.timeouts.{key} must be positive, got {seconds}")
        seconds_by_field[field] = seconds
    return StepTimeouts(**seconds_by_field)


def _endpoints_wait_seconds(pipelines_values: dict) -> float:
    """``pipelines.evalEndpointsWaitSeconds`` with the same loud
    semantics as the timeouts: absent/null/empty means the packaged
    default; anything else must parse as a positive, finite number of
    seconds (an explicit 0 is an error, not a silent fall-back to
    1800; a boolean or NaN would otherwise coerce to 1.0 and pass the
    positivity check)."""
    raw = pipelines_values.get("evalEndpointsWaitSeconds")
    if raw is None or raw == "":
        return PipelineConfig.endpoints_wait_seconds
    if isinstance(raw, bool):
        raise SystemExit(
            f"pipelines.evalEndpointsWaitSeconds must be a number of seconds, got {raw!r}"
        )
    try:
        seconds = float(raw)
    except (TypeError, ValueError):
        raise SystemExit(
            f"pipelines.evalEndpointsWaitSeconds must be a number of seconds, got {raw!r}"
        ) from None
    if not math.isfinite(seconds):
        raise SystemExit(
            f"pipelines.evalEndpointsWaitSeconds must be a finite number of seconds, got {raw!r}"
        )
    if seconds <= 0:
        raise SystemExit(f"pipelines.evalEndpointsWaitSeconds must be positive, got {seconds}")
    return seconds


def _eval_profile(values: dict, pipelines: dict) -> dict:
    rag = pipelines.get("evalRag") or {}
    bff = values["bff"]
    guardrails = values.get("guardrails") or {}
    return {
        "ogx_image": rag.get("ogxImage", ""),
        "database_image": rag.get("databaseImage", ""),
        "database_secret": rag.get("databaseSecret", "pgvector"),
        "guardrails_url": rag.get("guardrailsUrl")
        or ("http://guardrails:8000" if guardrails.get("enabled") else ""),
        "guardrails_config_id": guardrails.get("configId", "noka"),
        "embedding_model": _embedding_model(values),
        "embedding_dimension": values["embedding"].get("dimension", 768),
        "bff_resources": bff.get("resources", {}),
        "ogx_resources": (values.get("ogx-ai") or {}).get("resources", {}),
        "database_resources": rag.get("databaseResources", {}),
        "ogx_storage": rag.get("ogxStorage", ""),
        "database_storage": rag.get("databaseStorage", ""),
        "retrieval_probe_query": rag.get("retrievalProbeQuery", ""),
        "bff_max_output_tokens": bff.get("promotedMaxOutputTokens", 16384),
        "bff_model_timeout_seconds": bff.get("modelTimeoutSeconds", "900"),
        "bff_max_tool_calls": bff.get("maxFileSearchCalls", "1"),
    }


def _configured_judge(values: dict, pipelines: dict) -> tuple[str, str]:
    judge = values["evals"]["job"].get("judge") or {}
    legacy = pipelines.get("ragasJudge") or {}
    current_pair = (judge.get("url", ""), judge.get("model", ""))
    legacy_pair = (legacy.get("url", ""), legacy.get("model", ""))
    if any(current_pair) and any(legacy_pair) and current_pair != legacy_pair:
        raise SystemExit("configure one independent judge in evals.job.judge")
    url, model = current_pair if any(current_pair) else legacy_pair
    if bool(url) != bool(model):
        raise SystemExit("set both evals.job.judge.url and evals.job.judge.model")
    return url, model


def config_from_values(values: dict) -> PipelineConfig:
    """Build the compile-time config from (merged) chart values."""
    registry = values["global"]["imageRegistry"]
    tag = values["global"]["imageTag"]

    def image(component: dict) -> str:
        return f"{registry}/{component['image']}:{component.get('imageTag') or tag}"

    # osft.baseModel defaults to serving.modelId in the chart templates.
    base_model = values["osft"].get("baseModel") or values["serving"].get("modelId")
    if not base_model:
        raise SystemExit("neither osft.baseModel nor serving.modelId is set")
    serving_model = _serving_model(values, base_model)
    pipelines_values = values.get("pipelines") or {}
    gate = pipelines_values.get("gate") or {}
    mode = gate.get("mode", "enforce")
    if mode not in {"report", "enforce"}:
        raise SystemExit("pipelines.gate.mode must be report or enforce")
    hf_token_secret = (
        pipelines_values.get("evalHfTokenSecret") or values["serving"].get("hfTokenSecret") or None
    )
    judge_url, judge_model = _configured_judge(values, pipelines_values)
    judge = values["evals"]["job"].get("judge") or {}
    embedding = pipelines_values.get("evalEmbedding") or {}
    image_refs = pipelines_values.get("evalImages") or {}
    registry_required = values["mlflow"].get("enabled", True)
    base_resources = serving_model.get("resources") or {}

    ragas_metrics = _ragas_metrics(pipelines_values)
    embedding_url = embedding.get("url", "")
    reuse_collections_run_id = _reuse_collections_run_id(pipelines_values)
    config = PipelineConfig(
        images=PipelineImages(
            bootstrap=image_refs.get("bootstrap") or image(values["bootstrap"]),
            evals=image_refs.get("evals") or image(values["evals"]["job"]),
            bff=image_refs.get("bff") or image(values["bff"]),
            trainer=image_refs.get("trainer") or image(values["osft"]),
            vllm=image_refs.get("vllm") or values["pipelines"]["evalVllmImage"],
        ),
        base_model=base_model,
        bucket=values["bootstrap"]["bucket"],
        train_data_s3_key=values["osft"]["trainDataS3Key"],
        checkpoint_s3_prefix=values["osft"]["checkpointS3Prefix"],
        teacher_url=values["sdg"]["teacherUrl"],
        teacher_model=values["sdg"]["teacherModel"],
        eval_hub_url=gate.get("url", ""),
        eval_hub_namespace=gate.get("namespace", ""),
        eval_hub_provider_id=gate.get("providerId", ""),
        gate_mode=mode,
        demo_min_correct=validate_demo_min_correct(
            gate.get("demoMinCorrect", DEFAULT_DEMO_MIN_CORRECT)
        ),
        gate_experiment=gate.get("experimentName") or "noka-candidate-gate",
        teacher_key_secret=values["sdg"].get("teacherSecret", ""),
        sdg_wait_seconds=str(values["sdg"]["waitSeconds"]),
        teacher_context_tokens=values["sdg"].get("teacherContextTokens", 0),
        teacher_token_budget=values["sdg"].get("teacherTokenBudget", 0),
        compact_teacher=values["sdg"].get("compactTeacher", False),
        tool_conversations=values["sdg"].get("toolConversations", True),
        compact_teacher_options={
            name: str(values["sdg"][key])
            for name, key in (
                ("SDG_COMPACT_MAX_COMPLETION_TOKENS", "compactTeacherMaxCompletionTokens"),
                ("SDG_COMPACT_REASONING_EFFORT", "compactTeacherReasoningEffort"),
                ("SDG_COMPACT_RESPONSE_FORMAT", "compactTeacherResponseFormat"),
                ("SDG_COMPACT_INSTRUCTIONS", "compactTeacherInstructions"),
            )
            if key in values["sdg"]
        },
        extended_sdg_options={
            name: str(values["sdg"][key])
            for name, key in (
                ("SDG_MULTI_INCIDENT_PAIRS", "multiIncidentPairs"),
                ("SDG_MULTI_INCIDENT_PER_PAIR", "multiIncidentPerPair"),
                ("SDG_NOT_COVERED_PER_RUNBOOK", "notCoveredPerRunbook"),
                ("SDG_DISTRACTOR_NEGATIVES_PER_RUNBOOK", "distractorNegativesPerRunbook"),
                ("SDG_CONTRASTIVE_PAIRS_PER_RUNBOOK", "contrastivePairsPerRunbook"),
                ("SDG_LIST_ENUMERATION_PER_RUNBOOK", "listEnumerationPerRunbook"),
            )
            if key in values["sdg"]
        },
        sdg_max_completions=values["pipelines"].get("sdgMaxCompletionsPerPrompt", 0),
        trainer_resources=values["osft"]["resources"],
        vllm_args=_without_download_dir(serving_model.get("args") or []),
        vllm_resources=base_resources,
        gpu_tolerations=serving_model.get("tolerations"),
        executor_tolerations=_executor_tolerations(pipelines_values),
        mlflow_tracking_uri=values["mlflow"]["trackingUrl"] if registry_required else "",
        mlflow_workspace=NAMESPACE_PLACEHOLDER,
        mlflow_experiment=values["evals"]["job"]["experimentName"],
        embedding_model=_embedding_model(values),
        ragas_judge_url=judge_url,
        ragas_judge_model=judge_model,
        hf_token_secret=hf_token_secret,
        name=pipeline_name_from_values(values),
        step_timeouts=_step_timeouts(pipelines_values),
        endpoints_wait_seconds=_endpoints_wait_seconds(pipelines_values),
        base_revision=values["osft"].get("baseRevision", ""),
        parent_checkpoint=values["osft"].get("resumeFromCheckpoint", ""),
        reuse_checkpoint_run_id=values["osft"].get("reuseCheckpointRunId", ""),
        reuse_checkpoint_in_place=values["osft"].get("reuseCheckpointInPlace", False),
        judge_revision=judge.get("revision", ""),
        judge_key_secret=judge.get("secretName") or judge.get("keySecret", ""),
        ragas_max_workers=(pipelines_values.get("ragasJudge") or {}).get("maxWorkers", 2),
        ragas_strictness=_ragas_strictness(pipelines_values),
        ragas_min_coverage=_ragas_min_coverage(pipelines_values),
        ragas_metrics=ragas_metrics,
        eval_quality_profile=pipelines_values.get("evalQualityProfile", "strict"),
        embedding_url=embedding_url,
        embedding_revision=embedding.get("revision", ""),
        embedding_key_secret=embedding.get("keySecret", ""),
        mcq_revision=pipelines_values.get("evalMcqRevision", ""),
        eval_node_selector=serving_model.get("nodeSelector"),
        candidate_resources=pipelines_values.get("evalCandidateResources") or base_resources,
        rag_profile=_eval_profile(values, pipelines_values),
        vector_store_name=values["bff"].get("ogxVectorStoreName", "noc-corpus"),
        eval_resources=values["evals"]["job"].get("resources"),
        registry_required=registry_required,
        reuse_collections_run_id=reuse_collections_run_id,
        artifact_base_path=pipelines_values.get("artifactBasePath") or "pipelines",
    )
    _reject_reuse_with_run_local_embeddings(
        reuse=reuse_collections_run_id,
        embedding_url=embedding_url,
        ragas_metrics=ragas_metrics,
    )
    return config


def _ragas_min_coverage(pipelines_values: dict) -> float:
    """``pipelines.ragasJudge.minCoverage``: minimum share of answerable
    fixtures each RAGAS metric must have scored for the gate to accept
    it (default 1.0 = full evidence, the historical behavior). Lowering
    it is an explicit per-deployment acceptance of partial evidence
    against a capacity-limited judge — fail loudly at compile if the
    value is not a real fraction in (0, 1]."""
    value = (pipelines_values.get("ragasJudge") or {}).get("minCoverage", 1.0)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value <= 1:
        raise SystemExit(
            f"pipelines.ragasJudge.minCoverage must be a fraction in (0, 1], got {value!r}"
        )
    return float(value)


def _executor_tolerations(pipelines_values: dict) -> list[dict]:
    """``pipelines.executorTolerations``: extra tolerations for the
    lightweight KFP executor pods (default empty — cluster-specific
    scheduling escape hatch, never a default behavior). Each entry must
    name a Kubernetes toleration field set; anything else fails loudly at
    compile."""
    entries = pipelines_values.get("executorTolerations") or []
    if not isinstance(entries, list):
        raise SystemExit("pipelines.executorTolerations must be a list of toleration objects")
    allowed = {"key", "operator", "value", "effect", "tolerationSeconds"}
    for entry in entries:
        if not isinstance(entry, dict) or not entry.get("key") or set(entry) - allowed:
            raise SystemExit(
                "pipelines.executorTolerations entries must be toleration objects with "
                f"fields among: {', '.join(sorted(allowed))}"
            )
    return entries


def _ragas_strictness(pipelines_values: dict) -> int:
    """``pipelines.ragasJudge.strictness``: ResponseRelevancy question
    generations per answer. Validate at compile so an invalid value fails
    loudly instead of inside eval-score, after hours of collection."""
    value = (pipelines_values.get("ragasJudge") or {}).get("strictness", 3)
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise SystemExit(f"pipelines.ragasJudge.strictness must be an integer >= 1, got {value!r}")
    return value


def _ragas_metrics(pipelines_values: dict) -> tuple[str, ...]:
    """``pipelines.ragasJudge.metrics``: the RAGAS metric set this
    deployment scores (empty or omitted = every supported metric, the
    default). The scorer freezes the set into inputs.json at preflight
    and the gate accepts evidence for exactly these metrics — dropping
    one is an explicit, auditable acceptance that the judge endpoint
    cannot produce it. Fail loudly at compile on names outside the
    supported set or duplicates."""
    names = (pipelines_values.get("ragasJudge") or {}).get("metrics")
    if names is None or names == []:
        return RAGAS_METRICS
    if (
        not isinstance(names, list)
        or set(names) - set(RAGAS_METRICS)
        or len(set(names)) != len(names)
    ):
        raise SystemExit(
            f"pipelines.ragasJudge.metrics must be a subset of: {', '.join(RAGAS_METRICS)}"
        )
    if not set(REQUIRED_RAGAS_METRICS) <= set(names):
        raise SystemExit(
            "pipelines.ragasJudge.metrics must keep the required metrics: "
            + ", ".join(REQUIRED_RAGAS_METRICS)
        )
    return tuple(name for name in RAGAS_METRICS if name in set(names))


def _reuse_collections_run_id(pipelines_values: dict) -> str:
    """``pipelines.evalReuseCollectionsRunId``: reuse another run's three
    comparison collections instead of re-serving both models on GPU.

    Empty (unset) is the default. A set value must be a canonical lowercase
    run UUID — fail loudly at compile, not three hours into a run whose
    collector then cannot find the artifacts."""
    value = pipelines_values.get("evalReuseCollectionsRunId") or ""
    if value and not re.fullmatch(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}", value):
        raise SystemExit(
            f"pipelines.evalReuseCollectionsRunId must be a lowercase run UUID or empty, got {value!r}"
        )
    return value


def _reject_reuse_with_run_local_embeddings(
    reuse: str, embedding_url: str, ragas_metrics: tuple[str, ...]
) -> None:
    """Collection reuse skips rag_up, so the per-run OGX embedding service
    it would bring up never exists — and answer_relevancy (the only RAGAS
    metric that calls the embedding endpoint) then fails every call in
    eval-score. Reject the combination at compile time; reuse with
    run-local embeddings is only valid when answer_relevancy is not in the
    frozen metric set."""
    if reuse and embedding_url == RUN_LOCAL_EMBEDDING and "answer_relevancy" in ragas_metrics:
        raise SystemExit(
            "pipelines.evalReuseCollectionsRunId cannot run with run-local embeddings "
            "while answer_relevancy is in pipelines.ragasJudge.metrics: the reuse DAG "
            "never starts the per-run embedding service. Point evalEmbedding.url at a "
            "shared embedding endpoint or drop answer_relevancy."
        )


def pipeline_parameters(values: dict) -> dict:
    """Per-run training hyperparameters, defaulted from osft values (the
    same knobs the static chart TrainJob renders)."""
    osft = values["osft"]
    return {
        "epochs": osft["epochs"],
        "effective_batch_size": osft["effectiveBatchSize"],
        "learning_rate": osft["learningRate"],
        "unfreeze_rank_ratio": osft["unfreezeRankRatio"],
        "max_seq_len": osft["maxSeqLen"],
        "max_tokens_per_gpu": osft["maxTokensPerGpu"],
    }


def compile_pipeline(
    config: PipelineConfig, values: dict, output: Path, *, gate: bool = False, train: bool = False
) -> None:
    """Compile to a Pipeline + PipelineVersion manifest at ``output``.

    The CRs carry ``NAMESPACE_PLACEHOLDER`` as their namespace: the chart
    substitutes the Helm release namespace at render time, so the
    checked-in manifest is namespace-agnostic."""
    name = GATE_NAME if gate else config.name
    display_name = GATE_DISPLAY_NAME if gate else PIPELINE_DISPLAY_NAME
    version_name = f"{name}-{values['global']['imageTag']}"
    gate_config = replace(
        config,
        eval_hub_url=config.eval_hub_url or "NOKA_EVAL_HUB_URL",
        eval_hub_namespace=config.eval_hub_namespace or "NOKA_EVAL_HUB_TENANT",
        eval_hub_provider_id=config.eval_hub_provider_id or "NOKA_EVAL_HUB_PROVIDER_ID",
    )
    pipeline = (
        build_candidate_gate(gate_config, NAMESPACE_PLACEHOLDER)
        if gate
        else build_fine_tuning_pipeline(config, train_only=train)
    )
    Compiler().compile(
        pipeline,
        package_path=str(output),
        pipeline_name=name,
        pipeline_display_name=display_name,
        pipeline_parameters=None if gate else pipeline_parameters(values),
        kubernetes_manifest_options=KubernetesManifestOptions(
            pipeline_name=name,
            pipeline_display_name=display_name,
            pipeline_version_name=version_name,
            pipeline_version_display_name=version_name,
            namespace=NAMESPACE_PLACEHOLDER,
            include_pipeline_manifest=True,
        ),
        kubernetes_manifest_format=True,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="noka-pipeline-compile",
        description="Compile the fine-tuning pipeline into chart/files/"
        "pipeline-manifest.yaml from chart values",
    )
    parser.add_argument(
        "--values",
        action="append",
        type=Path,
        default=None,
        help="values file(s), overlaid in order (default: chart/values.yaml;"
        " pass chart/values-gpu.yaml after it for the GPU serving shape)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"manifest output path (default: {DEFAULT_OUTPUT})",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--gate", action="store_true", help="compile the standalone candidate gate")
    mode.add_argument("--train", action="store_true", help="compile the training pipeline")
    args = parser.parse_args(argv)

    values_paths = args.values or [DEFAULT_VALUES]
    values = load_values(values_paths)
    config = config_from_values(values)
    if args.output == DEFAULT_OUTPUT and (args.gate or args.train):
        args.output = DEFAULT_OUTPUT.with_name(GATE_MANIFEST if args.gate else TRAIN_MANIFEST)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    compile_pipeline(config, values, args.output, gate=args.gate, train=args.train)
    print(f"compiled {GATE_NAME if args.gate else config.name} -> {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
