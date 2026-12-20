"""Compile tests: values -> PipelineConfig mapping and manifest output.

``config_from_values`` is the seam between chart/values.yaml (single
source of truth) and the compiled pipeline, so these tests pin it
against the REAL checked-in values file where possible, and use
synthetic values for the edge shapes (custom base model, HF token,
missing llm-service entry).
"""

import re
from pathlib import Path

import pytest
import yaml
from common.evaluation_policy import RAGAS_METRICS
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
        "pipelines": {"evalVllmImage": "vllm/vllm-openai:v0.35.0"},
        "osft": {
            "image": "noka-osft-trainer",
            "baseModel": "openai/gpt-oss-20b",
            "trainDataS3Key": "sdg/sdg_output.jsonl",
            "checkpointS3Prefix": "checkpoints",
            "epochs": 3,
            "effectiveBatchSize": 32,
            "learningRate": "1.0e-4",
            "unfreezeRankRatio": "0.25",
            "maxSeqLen": 3072,
            "maxTokensPerGpu": 3072,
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
        "serving": {"hfTokenSecret": ""},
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
    assert config.images.vllm == "vllm/vllm-openai:v0.35.0"
    assert config.base_model == "openai/gpt-oss-20b"
    assert config.bucket == "noka-artifacts"
    # The model-cache PVC download-dir does not apply (emptyDir, no PVC).
    assert "--download-dir" not in (config.vllm_args or [])
    assert "--tool-call-parser" in config.vllm_args
    assert config.hf_token_secret is None
    # Workspace is the namespace placeholder; the chart substitutes at render.
    assert config.mlflow_workspace == NAMESPACE_PLACEHOLDER
    assert config.name == "noka-fine-tuning"
    assert config.step_timeouts == StepTimeouts()
    assert config.endpoints_wait_seconds == 1800.0
    assert not config.ragas_judge_url
    assert not config.ragas_judge_model


def test_embedding_model_follows_the_provider():
    """The baked EVAL_EMBEDDING_MODEL is the OGX identifier
    "<provider_id>/<model_id>", mirroring the chart's
    noka.embeddingProviderId helper — the vllm provider registers the
    model under embedding-vllm, and an absent provider (synthetic
    minimal values) means inline."""
    assert config_from_values(minimal_values()).embedding_model == (
        "sentence-transformers/org/test-embed"
    )
    vllm = config_from_values(
        minimal_values(embedding={"provider": "vllm", "modelId": "org/gpu-embed"})
    )
    assert vllm.embedding_model == "embedding-vllm/org/gpu-embed"


def test_unknown_embedding_provider_fails_loudly():
    """A typo'd embedding.provider must fail at compile time, not bake
    an identifier OGX cannot resolve."""
    with pytest.raises(SystemExit, match="embedding.provider"):
        config_from_values(minimal_values(embedding={"provider": "vvllm"}))


def test_config_follows_pipelines_knob_overrides():
    """Deployment values supply the deadlines and independent judge identity."""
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
        evals={
            "job": {
                "judge": {
                    "url": "https://judge.example/v1",
                    "model": "independent-judge",
                    "revision": "pinned-judge-revision",
                    "keySecret": "judge-auth",
                }
            },
        },
    )

    config = config_from_values(values)

    assert config.name == "acme-fine-tuning"
    assert config.step_timeouts == StepTimeouts(
        sdg=60, train=120, evals=180, endpoints=240, promote=300
    )
    assert config.endpoints_wait_seconds == 900.0
    assert config.ragas_judge_url == "https://judge.example/v1"
    assert config.ragas_judge_model == "independent-judge"
    assert config.judge_revision == "pinned-judge-revision"
    assert config.judge_key_secret == "judge-auth"


def test_config_defaults_pipelines_knobs_when_values_omit_them():
    """Minimal values files (no pipelines/judge blocks) compile with the
    packaged defaults — the knobs are overlays, not prerequisites."""
    config = config_from_values(minimal_values())

    assert config.name == PIPELINE_NAME
    assert config.step_timeouts == StepTimeouts()
    assert config.endpoints_wait_seconds == 1800.0
    assert not config.ragas_judge_url
    assert not config.ragas_judge_model


def test_metric_subset_follows_the_values_knob_in_canonical_order(values):
    values["pipelines"]["ragasJudge"]["metrics"] = ["context_recall", "faithfulness"]
    config = config_from_values(values)
    assert config.ragas_metrics == ("faithfulness", "context_recall")


def test_metric_subset_defaults_to_every_supported_metric(values):
    assert config_from_values(values).ragas_metrics == RAGAS_METRICS


@pytest.mark.parametrize(
    "metrics",
    [["relevance"], ["faithfulness", "faithfulness"], ["context_recall,bogus"], "faithfulness"],
)
def test_metric_subset_fails_loudly_outside_the_supported_names(values, metrics):
    values["pipelines"]["ragasJudge"]["metrics"] = metrics
    with pytest.raises(SystemExit):
        config_from_values(values)


def test_checked_in_manifest_matches_a_fresh_compile(values, tmp_path: Path):
    """CI drift guard: the checked-in manifest is a build
    artifact of chart/values.yaml, so editing a promoted knob (timeouts,
    judge identity, pipelineName) without `make pipelines-compile`
    must fail here instead of deploying stale config. The compile is
    deterministic, so byte-equality is exact."""
    assert DEFAULT_OUTPUT.is_file(), (
        f"compiled manifest not found at {DEFAULT_OUTPUT} — run `make pipelines-compile`"
    )
    fresh = tmp_path / "pipeline-manifest.yaml"
    compile_pipeline(config_from_values(values), values, fresh)

    assert fresh.read_text(encoding="utf-8") == DEFAULT_OUTPUT.read_text(encoding="utf-8"), (
        "chart/files/pipeline-manifest.yaml drifted from chart/values.yaml — "
        "run `make pipelines-compile` and commit the result (a kfp SDK upgrade "
        "changes the serialized bytes too: regenerate the manifest in the same "
        "PR as the dependency bump)"
    )


def test_config_accepts_unquoted_numeric_wait_override():
    config = config_from_values(minimal_values(pipelines={"evalEndpointsWaitSeconds": 900}))
    assert config.endpoints_wait_seconds == 900.0


def test_partial_timeouts_block_overrides_only_the_set_keys():
    """Only some keys set (a values overlay touching one deadline) — the
    rest keep the packaged defaults."""
    config = config_from_values(minimal_values(pipelines={"timeouts": {"trainSeconds": 60}}))

    assert config.step_timeouts.train == 60
    assert config.step_timeouts.sdg == StepTimeouts().sdg


def test_null_timeout_falls_back_to_the_packaged_default():
    """A null value is Helm's "unset" — it means the default, not a
    crash with a bare TypeError naming no key."""
    config = config_from_values(minimal_values(pipelines={"timeouts": {"trainSeconds": None}}))

    assert config.step_timeouts.train == StepTimeouts().train


def test_zero_timeout_fails_loudly_naming_the_key():
    """A non-positive cap compiles into a non-positive
    activeDeadlineSeconds Kubernetes rejects only at pod admission,
    hours into a run — it must fail at compile time instead."""
    values = minimal_values(pipelines={"timeouts": {"trainSeconds": 0}})
    with pytest.raises(SystemExit, match=r"trainSeconds.*positive"):
        config_from_values(values)


def test_non_numeric_timeout_fails_loudly_naming_the_key():
    values = minimal_values(pipelines={"timeouts": {"sdgSeconds": "soon"}})
    with pytest.raises(SystemExit, match=r"sdgSeconds.*integer"):
        config_from_values(values)


def test_boolean_timeout_fails_loudly_naming_the_key():
    """YAML true/false: int(True) == 1 would bake a 1-second cap while
    int(False) fails — the asymmetry hides the typo on the true side."""
    values = minimal_values(pipelines={"timeouts": {"trainSeconds": True}})
    with pytest.raises(SystemExit, match=r"trainSeconds.*integer.*True"):
        config_from_values(values)


def test_fractional_timeout_fails_loudly_naming_the_key():
    """int() silently truncates 14400.5 — a half-second-off cap nobody
    asked for. (A fractional STRING already fails int() parsing.)"""
    values = minimal_values(pipelines={"timeouts": {"trainSeconds": 14400.5}})
    with pytest.raises(SystemExit, match=r"trainSeconds.*integer.*14400.5"):
        config_from_values(values)


@pytest.mark.parametrize("non_finite", [float("nan"), float("inf")])
def test_non_finite_timeout_fails_loudly_naming_the_key(non_finite):
    """NaN passes a `<= 0` check and int(inf) raises a raw OverflowError —
    neither may reach the baked activeDeadlineSeconds."""
    values = minimal_values(pipelines={"timeouts": {"trainSeconds": non_finite}})
    with pytest.raises(SystemExit, match=r"trainSeconds.*integer"):
        config_from_values(values)


def test_scalar_timeouts_block_fails_loudly_naming_the_key():
    """`timeouts: 3600` (scalar instead of block) must fail naming
    pipelines.timeouts, not crash with `TypeError: 'int' object is not
    iterable` — the raw-traceback mode this parser promises to avoid."""
    values = minimal_values(pipelines={"timeouts": 3600})
    with pytest.raises(SystemExit, match=r"pipelines\.timeouts.*mapping.*3600"):
        config_from_values(values)


def test_unknown_timeout_key_fails_loudly():
    """A typo'd overlay key must not silently fall back to the packaged
    default, hiding the operator's intent."""
    values = minimal_values(pipelines={"timeouts": {"sdgSecond": 60}})
    with pytest.raises(SystemExit, match="sdgSecond"):
        config_from_values(values)


def test_zero_endpoints_wait_fails_loudly():
    """An explicit 0 wait is an error, not a silent fall-back to the
    1800s default (same loud semantics as the timeouts)."""
    values = minimal_values(pipelines={"evalEndpointsWaitSeconds": 0})
    with pytest.raises(SystemExit, match=r"evalEndpointsWaitSeconds.*positive"):
        config_from_values(values)


def test_non_numeric_endpoints_wait_fails_loudly():
    values = minimal_values(pipelines={"evalEndpointsWaitSeconds": "soon"})
    with pytest.raises(SystemExit, match=r"evalEndpointsWaitSeconds.*number"):
        config_from_values(values)


def test_boolean_endpoints_wait_fails_loudly():
    """float(True) == 1.0 would bake a 1-second readiness wait."""
    values = minimal_values(pipelines={"evalEndpointsWaitSeconds": True})
    with pytest.raises(SystemExit, match=r"evalEndpointsWaitSeconds.*number.*True"):
        config_from_values(values)


@pytest.mark.parametrize("non_finite", [float("nan"), float("inf")])
def test_non_finite_endpoints_wait_fails_loudly(non_finite):
    """NaN/inf both pass a `<= 0` check — the wait must be finite."""
    values = minimal_values(pipelines={"evalEndpointsWaitSeconds": non_finite})
    with pytest.raises(SystemExit, match=r"evalEndpointsWaitSeconds.*finite"):
        config_from_values(values)


@pytest.mark.parametrize("judge", [{"url": "https://judge.example/v1"}, {"model": "judge"}])
def test_partial_judge_identity_fails_at_compile_time(judge):
    values = minimal_values(evals={"job": {"judge": judge}})
    with pytest.raises(
        SystemExit, match=r"set both evals\.job\.judge\.url and evals\.job\.judge\.model"
    ):
        config_from_values(values)


def test_conflicting_legacy_and_current_judges_fail_at_compile_time():
    values = minimal_values(
        evals={"job": {"judge": {"url": "https://judge.example/v1", "model": "judge"}}},
        pipelines={"ragasJudge": {"url": "https://old.example/v1", "model": "old"}},
    )
    with pytest.raises(SystemExit, match=r"configure one independent judge in evals\.job\.judge"):
        config_from_values(values)


def test_chart_template_guards_the_pipeline_name():
    """The pipeline's KFP name is compile-baked, so a deploy-time
    pipelines.pipelineName override is inert — the chart template must
    fail the render on divergence instead (same shape as the base-model
    staleness guard; the drift test above keeps values and manifest in
    sync, this guard catches HELM_SET/overlay divergence at deploy)."""
    template = (REPO_ROOT / "chart" / "templates" / "pipeline.yaml").read_text(encoding="utf-8")
    assert "pipelines.pipelineName" in template
    assert "make pipelines-compile" in template


def test_chart_template_guards_the_embedding_model():
    """The pipeline's EVAL_EMBEDDING_MODEL env is compile-baked from
    embedding.provider + embedding.modelId, so a deploy-time override
    that skips `make pipelines-compile` is silently stale — the chart
    template must fail the render on divergence instead (same shape as
    the base-model and pipeline-name guards; the drift test above keeps
    values and manifest in sync, this guard catches HELM_SET/overlay
    divergence at deploy)."""
    template = (REPO_ROOT / "chart" / "templates" / "pipeline.yaml").read_text(encoding="utf-8")
    assert "EVAL_EMBEDDING_MODEL" in template
    assert "noka.embeddingProviderId" in template
    assert "make pipelines-compile" in template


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
    values = minimal_values(osft={"baseModel": ""}, serving={"hfTokenSecret": ""})
    with pytest.raises(SystemExit, match="neither osft.baseModel"):
        config_from_values(values)


def test_config_mounts_hf_token_when_set():
    values = minimal_values(serving={"hfTokenSecret": "existing-hf-token"})
    assert config_from_values(values).hf_token_secret == "existing-hf-token"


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
        "max_seq_len": 3072,
        "max_tokens_per_gpu": 3072,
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
    assert "pipelineSpec" in version_doc["spec"]
    assert "platformSpec" in version_doc["spec"]
    compiled = output.read_text(encoding="utf-8")
    assert "sentence-transformers/org/test-embed" in compiled
    assert "http://independent-judge/v1" in compiled
    assert "judge-model" in compiled


@pytest.fixture
def comparison_version(tmp_path: Path) -> dict:
    values = minimal_values(
        sdg={"teacherSecret": "teacher-auth"},
        serving={"hfTokenSecret": "model-download-auth"},
        evals={
            "job": {
                "judge": {
                    "url": "https://judge.example/v1",
                    "model": "independent-judge",
                    "revision": "judge-revision",
                    "secretName": "judge-auth",
                    "correctnessThreshold": 0,
                    "refusalThreshold": 0,
                }
            }
        },
    )
    path = tmp_path / "manifest.yaml"
    compile_pipeline(config_from_values(values), values, output=path)
    return list(yaml.safe_load_all(path.read_text(encoding="utf-8")))[1]["spec"]


def test_compiled_sdg_reads_teacher_api_key_from_secret(comparison_version):
    platform = comparison_version["platformSpec"]["platforms"]["kubernetes"]["deploymentSpec"]
    teacher_mapping = {"envVar": "TEACHER_API_KEY", "secretKey": "TEACHER_API_KEY"}
    assert [
        name
        for name, executor in platform["executors"].items()
        for secret in executor.get("secretAsEnv", [])
        if secret["secretName"] == "teacher-auth" and teacher_mapping in secret["keyToEnv"]
    ] == ["exec-sdg"]
    assert "TEACHER_API_KEY" not in yaml.safe_dump(comparison_version["pipelineSpec"])


def test_comparison_uses_optional_hf_secret(comparison_version):
    platform = comparison_version["platformSpec"]["platforms"]["kubernetes"]["deploymentSpec"]
    credential = {"envVar": "HF_TOKEN", "secretKey": "HF_TOKEN"}
    references = [
        secret
        for executor in platform["executors"].values()
        for secret in executor.get("secretAsEnv", [])
        if credential in secret["keyToEnv"]
    ]
    assert references
    assert all(
        secret["secretName"] == "model-download-auth" and secret["optional"]
        for secret in references
    )


def test_comparison_uses_independent_judge_and_fixed_gate(comparison_version):
    spec = comparison_version["pipelineSpec"]
    executors = spec["deploymentSpec"]["executors"]
    score = executors["exec-eval-score"]["container"]
    environment = {entry["name"]: entry.get("value") for entry in score["env"]}
    assert environment["EVAL_JUDGE_URL"] == "https://judge.example/v1"
    assert environment["EVAL_JUDGE_MODEL"] == "independent-judge"
    assert environment["EVAL_JUDGE_REVISION"] == "judge-revision"
    platform = comparison_version["platformSpec"]["platforms"]["kubernetes"]["deploymentSpec"]
    judge_secrets = platform["executors"]["exec-eval-score"]["secretAsEnv"]
    assert any(
        secret["secretName"] == "judge-auth"
        and {"envVar": "EVAL_JUDGE_API_KEY", "secretKey": "EVAL_JUDGE_API_KEY"}
        in secret["keyToEnv"]
        for secret in judge_secrets
    )
    serialized = yaml.safe_dump(spec)
    assert "noka-tuned-llm" not in serialized
    assert "EVAL_JUDGE_CORRECTNESS_THRESHOLD" not in serialized
    assert "EVAL_JUDGE_REFUSAL_THRESHOLD" not in serialized
    assert "--comparison-dir" in executors["exec-eval-gate"]["container"]["args"]
    assert "--require-comparison" in executors["exec-promote"]["container"]["args"]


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
    """Compile-and-diff staleness guard: the committed
    manifest must be exactly what ``make pipelines-compile`` regenerates
    from the DEFAULT chart values (chart/values.yaml alone — no overlay).

    The Helm render guard in chart/templates/pipeline.yaml anchors on
    the manifest's baked checkpoint prefix, so it catches model
    identity drift at deploy time — but only this regeneration diff
    catches EVERY stale bake (images, teacher URL, vLLM args, S3 keys,
    resources), including swaps whose model id is a substring of the
    old one (openai/gpt-oss-20b -> gpt-oss-20b) that a substring guard
    passes vacuously. Runs in CI via ``make test``.

    GPU flow: ``make pipelines-compile SERVING_DEVICE=gpu`` layers
    chart/values-gpu.yaml on top and bakes a GPU-flavored manifest (GPU
    tolerations, 32k args). That result must NOT be committed — the
    repo carries one canonical manifest and this test pins it to the
    default serving shape; a GPU pipeline deploy regenerates locally
    with the overlay and deploys that artifact (see the compile module
    docstring)."""
    output = tmp_path / "pipeline-manifest.yaml"
    compile_pipeline(config_from_values(values), values, output=output)
    regenerated = output.read_text(encoding="utf-8")
    committed = DEFAULT_OUTPUT.read_text(encoding="utf-8")
    assert regenerated == committed, (
        "chart/files/pipeline-manifest.yaml is stale — it differs from what "
        "`make pipelines-compile` regenerates from chart/values.yaml (the "
        "default serving shape; a SERVING_DEVICE=gpu compile bakes a "
        "GPU-flavored manifest that is a local deploy artifact, not the "
        "committed one); recompile with the default SERVING_DEVICE and "
        "commit the result"
    )


def test_metric_subset_cannot_drop_the_required_metrics(values):
    """faithfulness is indexed unconditionally by the promotion policy's
    absolute checks — a subset dropping it must fail at compile, not crash
    the gate with a KeyError after hours of scoring."""
    values["pipelines"]["ragasJudge"]["metrics"] = ["context_recall"]
    with pytest.raises(SystemExit, match="required metrics"):
        config_from_values(values)


@pytest.mark.parametrize(
    "strictness",
    [0, -1, "3", 1.5, True],
)
def test_ragas_strictness_must_be_a_positive_integer(values, strictness):
    values["pipelines"]["ragasJudge"]["strictness"] = strictness
    with pytest.raises(SystemExit, match="strictness"):
        config_from_values(values)


def test_executor_tolerations_default_to_empty(values):
    """The public quickstart manifest stays cluster-agnostic: without the
    chart/env knob, no tolerations are baked into any KFP executor."""
    config = config_from_values(values)
    assert config.executor_tolerations == []


def test_executor_tolerations_flow_from_the_values_knob(values):
    values["pipelines"]["executorTolerations"] = [
        {"key": "g6e-gpu", "operator": "Exists", "effect": "NoSchedule"}
    ]
    config = config_from_values(values)
    assert config.executor_tolerations == [
        {"key": "g6e-gpu", "operator": "Exists", "effect": "NoSchedule"}
    ]


@pytest.mark.parametrize(
    "tolerations",
    [{"key": "g6e-gpu"}, [{"effect": "NoSchedule"}], [{"key": "k", "bogus": 1}], "x"],
)
def test_executor_tolerations_reject_malformed_entries(values, tolerations):
    values["pipelines"]["executorTolerations"] = tolerations
    with pytest.raises(SystemExit, match="executorTolerations"):
        config_from_values(values)


def test_collection_reuse_with_run_local_embeddings_rejects_answer_relevancy(values):
    """The reuse DAG never starts the per-run OGX embedding service, so
    answer_relevancy (the only metric that calls it) would fail every
    score call — reject the combination at compile time."""
    values["pipelines"]["evalReuseCollectionsRunId"] = "ef870282-cac2-4f47-b250-d37fa6bee62a"
    values["pipelines"]["evalEmbedding"] = {"url": "run-local"}
    with pytest.raises(SystemExit, match="answer_relevancy"):
        config_from_values(values)


def test_collection_reuse_with_run_local_embeddings_allows_dropped_answer_relevancy(values):
    values["pipelines"]["evalReuseCollectionsRunId"] = "ef870282-cac2-4f47-b250-d37fa6bee62a"
    values["pipelines"]["evalEmbedding"] = {"url": "run-local"}
    values["pipelines"]["ragasJudge"]["metrics"] = ["context_recall", "faithfulness"]
    config = config_from_values(values)
    assert config.reuse_collections_run_id == "ef870282-cac2-4f47-b250-d37fa6bee62a"


def test_collection_reuse_with_shared_embeddings_allows_answer_relevancy(values):
    values["pipelines"]["evalReuseCollectionsRunId"] = "ef870282-cac2-4f47-b250-d37fa6bee62a"
    values["pipelines"]["evalEmbedding"] = {"url": "https://shared.example/v1"}
    config = config_from_values(values)
    assert "answer_relevancy" in config.ragas_metrics


@pytest.mark.parametrize("mode", ["report", "enforce"])
@pytest.mark.parametrize("mlflow_enabled", [True, False])
def test_candidate_gate_binds_every_executor_input(values, tmp_path, mode, mlflow_enabled):
    values["mlflow"]["enabled"] = mlflow_enabled
    values["pipelines"]["gate"]["mode"] = mode
    output = tmp_path / "candidate-gate.yaml"
    compile_pipeline(config_from_values(values), values, output=output, gate=True)

    _, version = yaml.safe_load_all(output.read_text(encoding="utf-8"))
    spec = version["spec"]["pipelineSpec"]
    components = spec["components"]
    executors = spec["deploymentSpec"]["executors"]
    for graph in (spec["root"], *components.values()):
        for task_name, task in graph.get("dag", {}).get("tasks", {}).items():
            component = components[task["componentRef"]["name"]]
            if "executorLabel" not in component:
                continue
            args = executors[component["executorLabel"]]["container"]["args"]
            placeholders = set(
                re.findall(r"\{\{\$\.inputs\.parameters\['([^']+)'\]\}\}", " ".join(args))
            )
            bindings = task.get("inputs", {}).get("parameters", {})
            assert placeholders <= bindings.keys(), task_name

    evaluator = executors["exec-eval-hub-job"]["container"]["args"]
    assert "--base-cache-key" not in evaluator
    for name, executor in executors.items():
        if name.startswith("exec-eval-hub-"):
            container = executor["container"]
            assert ("--experiment" in container["args"]) == mlflow_enabled
            assert (
                any(env["name"] == "MLFLOW_TRACKING_URI" for env in container.get("env", []))
                == mlflow_enabled
            )
    if mode == "report":
        resolver = executors["exec-resolve-report-candidate"]["container"]["args"]
        publisher = executors["exec-publish-report"]["container"]["args"]
        assert "--require-corpus-manifest" not in resolver
        assert "--corpus-manifest-uri" not in resolver
        assert "--corpus-manifest-sha256" not in resolver
        assert publisher.count("--evidence-json") == 1
    else:
        base_evaluator = executors["exec-eval-hub-base-job"]["container"]["args"]
        publisher = executors["exec-publish-gate"]["container"]["args"]
        resolver = executors["exec-resolve-candidate"]["container"]["args"]
        assert "--require-corpus-manifest" in resolver
        assert "--base-cache-key" in base_evaluator
        assert publisher.count("--evidence-json") == 3


def test_compile_pipeline_plumbs_extended_sdg_knobs(values, tmp_path: Path):
    """All extended SDG class counts and shared teacher request options from
    chart/values.yaml must reach the KFP sdg step container env even when
    compactTeacher is disabled."""
    values["sdg"]["compactTeacherReasoningEffort"] = "low"
    output = tmp_path / "train.yaml"
    compile_pipeline(config_from_values(values), values, output=output, train=True)

    _, version = yaml.safe_load_all(output.read_text(encoding="utf-8"))
    sdg_container = version["spec"]["pipelineSpec"]["deploymentSpec"]["executors"]["exec-sdg"][
        "container"
    ]
    env = {entry["name"]: entry.get("value", "") for entry in sdg_container.get("env", [])}
    assert env["SDG_TOOL_CONVERSATIONS"] == "true"
    assert env["SDG_COMPACT_MAX_COMPLETION_TOKENS"] == "4096"
    assert env["SDG_COMPACT_REASONING_EFFORT"] == "low"
    assert env["SDG_COMPACT_RESPONSE_FORMAT"] == "json_schema"
    assert env["SDG_MULTI_INCIDENT_PAIRS"] == "45"
    assert env["SDG_MULTI_INCIDENT_PER_PAIR"] == "9"
    assert env["SDG_NOT_COVERED_PER_RUNBOOK"] == "40"
    assert env["SDG_DISTRACTOR_NEGATIVES_PER_RUNBOOK"] == "36"
    assert env["SDG_CONTRASTIVE_PAIRS_PER_RUNBOOK"] == "36"
    assert env["SDG_LIST_ENUMERATION_PER_RUNBOOK"] == "28"
