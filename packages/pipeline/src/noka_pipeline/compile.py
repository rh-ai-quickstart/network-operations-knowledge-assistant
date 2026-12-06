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
import sys
from pathlib import Path

import yaml
from kfp.compiler import Compiler
from kfp.compiler.compiler_utils import KubernetesManifestOptions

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


def _judge_threshold(key: str, value) -> str | None:
    """A gate threshold from ``evals.job.judge.<key>``: None/empty means
    "use the gate's packaged defaults" (the baked env stays unset);
    anything else must be a number in the gate's own 0.0–1.0 range
    (gate.py ``_thresholds_error``) so a typo fails HERE, at compile
    time — not from the evals step after the 4h sdg + 12h train legs.
    An explicit 0.0 is valid and bakes a pass-always gate: a conscious
    "disable this threshold" distinct from the packaged default (unlike
    the timeouts, where 0 is nonsense and rejected). The value is
    string-coerced, so an unquoted YAML float or a ``--set`` override
    does not flow into the baked env as a float."""
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        raise SystemExit(
            f"evals.job.judge.{key} must be a number between 0.0 and 1.0, got {value!r}"
        )
    try:
        threshold = float(value)
    except (TypeError, ValueError):
        raise SystemExit(
            f"evals.job.judge.{key} must be a number between 0.0 and 1.0, got {value!r}"
        ) from None
    if not 0.0 <= threshold <= 1.0:
        raise SystemExit(f"evals.job.judge.{key} must be between 0.0 and 1.0, got {value!r}")
    return str(value)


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
    # The chart mounts the HF token Secret only when serving.hfToken is set.
    hf_token_secret = "hf-token" if values["serving"].get("hfToken") else None
    ragas_judge = values["pipelines"].get("ragasJudge", {})
    judge_url = ragas_judge.get("url", "")
    judge_model = ragas_judge.get("model", "")
    if bool(judge_url) != bool(judge_model):
        raise SystemExit("set both pipelines.ragasJudge.url and pipelines.ragasJudge.model")
    pipelines_values = values.get("pipelines") or {}
    # evals.job.judge.* values; empty string = the gate's packaged default.
    judge_values = (values.get("evals", {}).get("job", {}) or {}).get("judge") or {}

    return PipelineConfig(
        images=PipelineImages(
            bootstrap=image(values["bootstrap"]),
            evals=image(values["evals"]["job"]),
            bff=image(values["bff"]),
            trainer=image(values["osft"]),
            vllm=values["pipelines"]["evalVllmImage"],
        ),
        base_model=base_model,
        bucket=values["bootstrap"]["bucket"],
        train_data_s3_key=values["osft"]["trainDataS3Key"],
        checkpoint_s3_prefix=values["osft"]["checkpointS3Prefix"],
        teacher_url=values["sdg"]["teacherUrl"],
        teacher_model=values["sdg"]["teacherModel"],
        sdg_wait_seconds=str(values["sdg"]["waitSeconds"]),
        sdg_max_completions=values["pipelines"].get("sdgMaxCompletionsPerPrompt", 0),
        trainer_resources=values["osft"]["resources"],
        vllm_args=_without_download_dir(serving_model.get("args") or []),
        vllm_resources=serving_model.get("resources"),
        gpu_tolerations=serving_model.get("tolerations"),
        mlflow_tracking_uri=values["mlflow"]["trackingUrl"],
        mlflow_workspace=NAMESPACE_PLACEHOLDER,
        mlflow_experiment=values["evals"]["job"]["experimentName"],
        embedding_model=_embedding_model(values),
        ragas_judge_url=judge_url,
        ragas_judge_model=judge_model,
        vector_store_name=values["bff"]["ogxVectorStoreName"],
        hf_token_secret=hf_token_secret,
        name=pipeline_name_from_values(values),
        step_timeouts=_step_timeouts(pipelines_values),
        endpoints_wait_seconds=_endpoints_wait_seconds(pipelines_values),
        judge_correctness_threshold=_judge_threshold(
            "correctnessThreshold", judge_values.get("correctnessThreshold")
        ),
        judge_refusal_threshold=_judge_threshold(
            "refusalThreshold", judge_values.get("refusalThreshold")
        ),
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
    }


def compile_pipeline(config: PipelineConfig, values: dict, output: Path) -> None:
    """Compile to a Pipeline + PipelineVersion manifest at ``output``.

    The CRs carry ``NAMESPACE_PLACEHOLDER`` as their namespace: the chart
    substitutes the Helm release namespace at render time, so the
    checked-in manifest is namespace-agnostic."""
    version_name = f"{config.name}-{values['global']['imageTag']}"
    pipeline = build_fine_tuning_pipeline(config)
    Compiler().compile(
        pipeline,
        package_path=str(output),
        pipeline_name=config.name,
        pipeline_display_name=PIPELINE_DISPLAY_NAME,
        pipeline_parameters=pipeline_parameters(values),
        kubernetes_manifest_options=KubernetesManifestOptions(
            pipeline_name=config.name,
            pipeline_display_name=PIPELINE_DISPLAY_NAME,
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
    args = parser.parse_args(argv)

    values_paths = args.values or [DEFAULT_VALUES]
    values = load_values(values_paths)
    config = config_from_values(values)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    compile_pipeline(config, values, args.output)
    print(f"compiled {config.name} -> {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
