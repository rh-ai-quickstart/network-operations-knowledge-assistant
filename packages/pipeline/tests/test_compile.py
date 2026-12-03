"""Compile tests: values -> PipelineConfig mapping and manifest output.

``config_from_values`` is the seam between chart/values.yaml (single
source of truth) and the compiled pipeline, so these tests pin it
against the REAL checked-in values file where possible, and use
synthetic values for the edge shapes (custom base model, HF token,
missing llm-service entry).
"""

from pathlib import Path

import pytest
import yaml
from noka_pipeline.compile import (
    DEFAULT_OUTPUT,
    DEFAULT_VALUES,
    NAMESPACE_PLACEHOLDER,
    REPO_ROOT,
    _without_download_dir,
    compile_pipeline,
    config_from_values,
    deep_merge,
    load_values,
    pipeline_parameters,
)
from noka_pipeline.definition import PIPELINE_NAME, StepTimeouts


@pytest.fixture
def values() -> dict:
    assert DEFAULT_VALUES.is_file(), f"chart values not found at {DEFAULT_VALUES}"
    return load_values([DEFAULT_VALUES])


def minimal_values(**overrides) -> dict:
    """The values shape config_from_values reads, standalone."""
    base = {
        "global": {"imageRegistry": "registry.example", "imageTag": "test"},
        "bootstrap": {"image": "noka-bootstrap", "bucket": "noka-artifacts"},
        "bff": {"image": "noka-bff", "ogxVectorStoreName": "noc-corpus"},
        "evals": {"job": {"image": "noka-evals", "experimentName": "noka-evals"}},
        "embedding": {"modelId": "org/test-embed"},
        "pipelines": {"evalVllmImage": "vllm/vllm-openai:v0.34.0"},
        "osft": {
            "image": "noka-osft-trainer",
            "baseModel": "openai/gpt-oss-20b",
            "trainDataS3Key": "sdg/sdg_output.jsonl",
            "checkpointS3Prefix": "checkpoints",
            "epochs": 3,
            "effectiveBatchSize": 32,
            "learningRate": "1.0e-4",
            "unfreezeRankRatio": "0.25",
            "resources": {"limits": {"nvidia.com/gpu": "1"}},
        },
        "sdg": {
            "teacherUrl": "http://sdg-teacher:80/v1",
            "teacherModel": "openai/gpt-oss-120b",
            "waitSeconds": "3600",
            "teacher": {"image": "vllm/vllm-openai:v0.11.1"},
        },
        "llm-service": {
            "models": {
                "gpt-oss-20b": {
                    "id": "openai/gpt-oss-20b",
                    "args": [
                        "--tool-call-parser",
                        "openai",
                        "--max-model-len",
                        "8192",
                        "--download-dir",
                        "/model-cache",
                    ],
                    "resources": {"limits": {"memory": "24Gi"}},
                }
            }
        },
        "serving": {"hfToken": ""},
        "mlflow": {"trackingUrl": "https://mlflow.example.svc:8443"},
    }
    return deep_merge(base, overrides)


def test_deep_merge_merges_dicts_replaces_lists():
    merged = deep_merge(
        {"a": {"b": 1, "c": [1, 2]}, "keep": "x"},
        {"a": {"b": 2, "c": [3]}},
    )
    assert merged == {"a": {"b": 2, "c": [3]}, "keep": "x"}


def test_without_download_dir_drops_the_pair():
    args = ["--max-model-len", "8192", "--download-dir", "/model-cache"]
    assert _without_download_dir(args) == ["--max-model-len", "8192"]
    assert _without_download_dir(["--max-model-len", "8192"]) == [
        "--max-model-len",
        "8192",
    ]


def test_config_from_real_chart_values(values):
    """The checked-in values file maps cleanly onto the config."""
    config = config_from_values(values)

    assert config.images.bootstrap == "quay.io/rh-ai-quickstart/noka-bootstrap:0.1.0"
    assert config.images.trainer == "quay.io/rh-ai-quickstart/noka-osft-trainer:0.1.0"
    assert config.images.vllm == "vllm/vllm-openai:v0.34.0"
    assert config.base_model == "openai/gpt-oss-20b"
    assert config.bucket == "noka-artifacts"
    # The model-cache PVC download-dir does not apply to the per-run
    # InferenceService (emptyDir, no PVC).
    assert "--download-dir" not in (config.vllm_args or [])
    assert "--tool-call-parser" in config.vllm_args
    assert config.hf_token_secret is None
    # The MLflow workspace follows the deploy namespace — the manifest
    # carries the placeholder and the chart substitutes the release
    # namespace at render time.
    assert config.mlflow_workspace == NAMESPACE_PLACEHOLDER
    # The pipeline's own identity, step deadlines, and gate thresholds
    # are values-driven (pipelines.*, evals.job.judge.*).
    assert config.name == "noka-fine-tuning"
    assert config.step_timeouts == StepTimeouts()
    assert config.endpoints_wait_seconds == 1800.0
    assert config.judge_correctness_threshold == "0.75"
    assert config.judge_refusal_threshold == "0.9"


def test_config_follows_pipelines_knob_overrides():
    """pipelines.pipelineName/timeouts/evalEndpointsWaitSeconds and the
    judge thresholds are per-deployment knobs — a values override flows
    into the config that gets baked."""
    values = minimal_values(
        pipelines={
            "pipelineName": "acme-fine-tuning",
            "timeouts": {
                "sdgSeconds": 60,
                "trainSeconds": 120,
                "evalsSeconds": 180,
                "endpointsSeconds": 240,
                "promoteSeconds": 300,
            },
            "evalEndpointsWaitSeconds": "900",
        },
        evals={"job": {"judge": {"correctnessThreshold": "0.6", "refusalThreshold": ""}}},
    )

    config = config_from_values(values)

    assert config.name == "acme-fine-tuning"
    assert config.step_timeouts == StepTimeouts(
        sdg=60, train=120, evals=180, endpoints=240, promote=300
    )
    assert config.endpoints_wait_seconds == 900.0
    assert config.judge_correctness_threshold == "0.6"
    # An empty threshold means "gate packaged default" — the env stays
    # unset, same emptiness semantics as the eval Job's template.
    assert config.judge_refusal_threshold is None


def test_config_defaults_pipelines_knobs_when_values_omit_them():
    """Minimal values files (no pipelines/judge blocks) compile with the
    packaged defaults — the knobs are overlays, not prerequisites."""
    config = config_from_values(minimal_values())

    assert config.name == PIPELINE_NAME
    assert config.step_timeouts == StepTimeouts()
    assert config.endpoints_wait_seconds == 1800.0
    assert config.judge_correctness_threshold is None
    assert config.judge_refusal_threshold is None


def test_makefile_pipelines_name_matches_chart_values(values):
    """The Makefile's PIPELINES_NAME default mirrors chart values
    pipelines.name (the ds-pipeline Route it resolves is named after
    it). Deriving it in make would need a YAML read on every
    invocation; this pin catches the drift instead."""
    makefile = (REPO_ROOT / "Makefile").read_text(encoding="utf-8")
    expected = f"PIPELINES_NAME ?= {values['pipelines']['name']}"
    assert expected in makefile, (
        f"Makefile PIPELINES_NAME default drifted from chart values "
        f"pipelines.name ({values['pipelines']['name']!r})"
    )


def test_config_follows_a_custom_base_model():
    """A different served model brings its own args/tolerations — nothing
    gpt-oss-specific is injected (values drive it)."""
    values = minimal_values(osft={"baseModel": "teknium/OpenHermes-2.5-Mistral-7B"})
    values["llm-service"]["models"] = {
        "openhermes": {
            "id": "teknium/OpenHermes-2.5-Mistral-7B",
            "args": ["--max-model-len", "16384"],
            "tolerations": [{"key": "g5-gpu", "effect": "NoSchedule"}],
        }
    }

    config = config_from_values(values)

    assert config.base_model == "teknium/OpenHermes-2.5-Mistral-7B"
    assert config.vllm_args == ["--max-model-len", "16384"]
    assert config.gpu_tolerations == [{"key": "g5-gpu", "effect": "NoSchedule"}]


def test_base_model_falls_back_to_serving_model_id():
    """An empty osft.baseModel derives from serving.modelId (the chart's
    single source of truth for the served model's identity)."""
    values = minimal_values(
        osft={"baseModel": ""},
        serving={"modelId": "teknium/OpenHermes-2.5-Mistral-7B"},
    )
    values["llm-service"]["models"] = {"openhermes": {"id": "teknium/OpenHermes-2.5-Mistral-7B"}}

    config = config_from_values(values)

    assert config.base_model == "teknium/OpenHermes-2.5-Mistral-7B"


def test_config_fails_when_no_base_model_anywhere():
    values = minimal_values(osft={"baseModel": ""}, serving={"hfToken": ""})
    with pytest.raises(SystemExit, match="neither osft.baseModel"):
        config_from_values(values)


def test_config_mounts_hf_token_when_set():
    values = minimal_values(serving={"hfToken": "not-empty"})
    assert config_from_values(values).hf_token_secret == "hf-token"


def test_config_fails_on_missing_serving_model():
    values = minimal_values(osft={"baseModel": "unknown/model"})
    with pytest.raises(SystemExit, match="unknown/model"):
        config_from_values(values)


def test_pipeline_parameters_come_from_osft_values():
    assert pipeline_parameters(minimal_values()) == {
        "epochs": 3,
        "effective_batch_size": 32,
        "learning_rate": "1.0e-4",
        "unfreeze_rank_ratio": "0.25",
    }


def test_compile_pipeline_writes_pipeline_and_version(tmp_path: Path):
    values = minimal_values(
        pipelines={"ragasJudge": {"url": "http://independent-judge/v1", "model": "judge-model"}}
    )
    config = config_from_values(values)
    output = tmp_path / "manifest.yaml"

    compile_pipeline(config, values, output=output)

    pipeline_doc, version_doc = yaml.safe_load_all(output.read_text(encoding="utf-8"))
    assert pipeline_doc["kind"] == "Pipeline"
    assert pipeline_doc["metadata"] == {
        "name": PIPELINE_NAME,
        "namespace": NAMESPACE_PLACEHOLDER,
    }
    assert version_doc["kind"] == "PipelineVersion"
    assert version_doc["metadata"]["name"] == f"{PIPELINE_NAME}-test"
    assert version_doc["metadata"]["namespace"] == NAMESPACE_PLACEHOLDER
    assert version_doc["spec"]["pipelineName"] == PIPELINE_NAME
    # The compiled spec and the platform features both ride the version.
    assert "pipelineSpec" in version_doc["spec"]
    assert "platformSpec" in version_doc["spec"]
    compiled = output.read_text(encoding="utf-8")
    assert "sentence-transformers/org/test-embed" in compiled
    assert "http://independent-judge/v1" in compiled
    assert "judge-model" in compiled


def test_compile_pipeline_bakes_a_custom_pipeline_name(tmp_path: Path):
    """pipelines.pipelineName flows end to end: the Pipeline, the
    PipelineVersion, and the version's pipelineName reference all carry
    the value, so the trigger (which reads the same value) finds it."""
    values = minimal_values(pipelines={"pipelineName": "acme-fine-tuning"})
    config = config_from_values(values)
    output = tmp_path / "manifest.yaml"

    compile_pipeline(config, values, output=output)

    pipeline_doc, version_doc = yaml.safe_load_all(output.read_text(encoding="utf-8"))
    assert pipeline_doc["metadata"]["name"] == "acme-fine-tuning"
    assert version_doc["metadata"]["name"] == "acme-fine-tuning-test"
    assert version_doc["spec"]["pipelineName"] == "acme-fine-tuning"


def test_chart_template_substitutes_the_namespace_placeholder():
    """compile.py bakes the placeholder, the chart template replaces it
    with the Helm release namespace — the literal is shared between the
    two files, so a rename on one side silently breaks the other."""
    template = (REPO_ROOT / "chart" / "templates" / "pipeline.yaml").read_text(encoding="utf-8")
    assert f'replace "{NAMESPACE_PLACEHOLDER}" .Release.Namespace' in template


def test_checked_in_manifest_is_namespace_agnostic():
    """The committed manifest must not target any concrete namespace —
    regenerating it with a personal namespace would pin every user's
    deploy to it."""
    assert DEFAULT_OUTPUT.is_file(), (
        f"compiled manifest not found at {DEFAULT_OUTPUT} — run `make pipelines-compile`"
    )
    for doc in yaml.safe_load_all(DEFAULT_OUTPUT.read_text(encoding="utf-8")):
        assert doc["metadata"]["namespace"] == NAMESPACE_PLACEHOLDER


def test_checked_in_manifest_matches_chart_values(values, tmp_path: Path):
    """Compile-and-diff staleness guard (APPENG-7149): the committed
    manifest must be exactly what ``make pipelines-compile`` regenerates
    from the checked-in chart values.

    The Helm render guard in chart/templates/pipeline.yaml anchors on
    the manifest's baked checkpoint prefix, so it catches model
    identity drift at deploy time — but only this regeneration diff
    catches EVERY stale bake (images, teacher URL, vLLM args, S3 keys,
    resources), including swaps whose model id is a substring of the
    old one (openai/gpt-oss-20b -> gpt-oss-20b) that a substring guard
    passes vacuously. Runs in CI via ``make test``."""
    output = tmp_path / "pipeline-manifest.yaml"
    compile_pipeline(config_from_values(values), values, output=output)
    regenerated = output.read_text(encoding="utf-8")
    committed = DEFAULT_OUTPUT.read_text(encoding="utf-8")
    assert regenerated == committed, (
        "chart/files/pipeline-manifest.yaml is stale — it differs from what "
        "`make pipelines-compile` regenerates from chart/values.yaml; recompile "
        "and commit the result"
    )
