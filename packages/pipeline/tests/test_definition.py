"""Definition tests: compile in-memory and assert the compiled graph.

These exercise the real kfp compiler (no doubles), then read the IR back
and assert the mechanics the chain depends on: step order, the exit
handler tearing the eval endpoints down, caching disabled (a cached
teardown would leak the serving GPU), run-id placeholders living in args
(never env — the launcher does not substitute env values), the gate
report artifact handoff, and the per-model vLLM serving args.
"""

from pathlib import Path

import pytest
import yaml
from noka_pipeline.definition import PipelineConfig, PipelineImages, build_fine_tuning_pipeline

BASE_MODEL = "openai/gpt-oss-20b"


def make_config(**overrides) -> PipelineConfig:
    defaults = dict(
        images=PipelineImages(
            bootstrap="registry/noka-bootstrap:tag",
            evals="registry/noka-evals:tag",
            bff="registry/noka-bff:tag",
            trainer="registry/noka-osft-trainer:tag",
            vllm="vllm/vllm-openai:v0.11.1",
        ),
        base_model=BASE_MODEL,
        bucket="noka-artifacts",
        train_data_s3_key="sdg/sdg_output.jsonl",
        teacher_url="http://sdg-teacher:80/v1",
        teacher_model="openai/gpt-oss-120b",
        sdg_wait_seconds="3600",
        mlflow_tracking_uri="https://mlflow.example.svc:8443",
        mlflow_workspace="noka",
        mlflow_experiment="noka-evals",
        vector_store_name="noc-corpus",
        vllm_args=["--tool-call-parser", "openai", "--max-model-len", "8192"],
        gpu_tolerations=[{"key": "g5-gpu", "effect": "NoSchedule", "operator": "Exists"}],
    )
    defaults.update(overrides)
    return PipelineConfig(**defaults)


@pytest.fixture
def compiled(tmp_path: Path) -> dict:
    """Compile the default config; returns both IR documents parsed."""
    from kfp.compiler import Compiler

    package = tmp_path / "pipeline.yaml"
    Compiler().compile(
        build_fine_tuning_pipeline(make_config()),
        package_path=str(package),
        pipeline_name="noka-fine-tuning",
    )
    documents = list(yaml.safe_load_all(package.read_text(encoding="utf-8")))
    return {"ir": documents[0], "platform": documents[1]}


def executor(ir: dict, name: str) -> dict:
    return ir["deploymentSpec"]["executors"][f"exec-{name}"]


def container_of(ir: dict, name: str) -> dict:
    return executor(ir, name)["container"]


def test_steps_chain_inside_the_exit_handler(compiled):
    """sdg -> train -> endpoints up -> evals -> promote, all inside the
    exit handler; the teardown task runs after it in all cases."""
    root_tasks = compiled["ir"]["root"]["dag"]["tasks"]
    assert "eval-endpoints-down" in root_tasks
    teardown = root_tasks["eval-endpoints-down"]
    assert teardown["dependentTasks"] == ["exit-handler-1"]

    inner = compiled["ir"]["components"]["comp-exit-handler-1"]["dag"]["tasks"]
    assert inner["osft-train"]["dependentTasks"] == ["sdg"]
    assert inner["eval-endpoints-up"]["dependentTasks"] == ["osft-train"]
    assert inner["evals"]["dependentTasks"] == ["eval-endpoints-up"]
    assert inner["promote"]["dependentTasks"] == ["evals"]


def test_caching_disabled_on_every_step(compiled):
    """Every step is a side effect (S4 writes, TrainJobs, serving pods) —
    and a cache-hit teardown would skip the delete and leak the GPU."""
    tasks = compiled["ir"]["components"]["comp-exit-handler-1"]["dag"]["tasks"]
    tasks["eval-endpoints-down"] = compiled["ir"]["root"]["dag"]["tasks"]["eval-endpoints-down"]
    for name, task in tasks.items():
        # enableCache false serializes as an absent key (proto default);
        # true is explicit. Assert the explicit-true flag is never set.
        assert task.get("cachingOptions", {}).get("enableCache") is not True, name


def test_run_id_placeholders_only_in_args(compiled):
    """The launcher substitutes {{$.pipeline_job_uuid}} in command/args
    only — every run-scoped value must live there, never in env."""
    for name in ("sdg", "osft-train", "eval-endpoints-up", "evals", "promote"):
        container = container_of(compiled["ir"], name)
        args = " ".join(str(arg) for arg in container.get("args", []))
        command = " ".join(str(part) for part in container["command"])
        if "pipeline_job_uuid" in args + command:
            for env in container.get("env", []):
                assert "pipeline_job_uuid" not in str(env.get("value", "")), name

    train_args = [str(a) for a in container_of(compiled["ir"], "osft-train")["args"]]
    assert "{{$.pipeline_job_uuid}}" in train_args


def test_train_step_receives_the_checkpoint_and_hyperparameters(compiled):
    container = container_of(compiled["ir"], "osft-train")
    args = [str(arg) for arg in container["args"]]
    assert "--base-model" in args and BASE_MODEL in args
    # Hyperparameters are pipeline parameters, resolved from the run's
    # inputs, not baked.
    assert any("inputs.parameters" in arg for arg in args)
    assert container["image"] == "registry/noka-bootstrap:tag"


def test_checkpoint_uri_flows_to_endpoints_and_promotion(compiled):
    """Both the endpoints-up step and promotion target the raw S4 prefix
    the TrainJob uploads to (sanitized base model, pipeline-<runId>)."""
    expected_suffix = "checkpoints/openai_gpt-oss-20b/pipeline-{{$.pipeline_job_uuid}}"
    up_args = [str(a) for a in container_of(compiled["ir"], "eval-endpoints-up")["args"]]
    promote_args = [str(a) for a in container_of(compiled["ir"], "promote")["args"]]
    assert f"s3://noka-artifacts/{expected_suffix}" in up_args
    assert f"s3://noka-artifacts/{expected_suffix}" in promote_args
    assert "--training-data" in promote_args


def test_gate_report_artifact_handoff(compiled):
    """evals writes the gate report as an output artifact; promote reads
    the same artifact — the gate decision travels as a file path arg."""
    evals_command = [str(part) for part in container_of(compiled["ir"], "evals")["command"]]
    promote_args = [str(a) for a in container_of(compiled["ir"], "promote")["args"]]
    assert "evals-gate" in evals_command[2]
    assert any("outputs.artifacts['gate_report'].path" in part for part in evals_command)
    assert any("inputs.artifacts['gate_report'].path" in part for part in promote_args)


def test_evals_step_targets_per_run_endpoints(compiled):
    """MCQ leg hits the bridge Service; RAGAS leg the per-run BFF; the
    MLflow run and gate are pinned to the run id."""
    container = container_of(compiled["ir"], "evals")
    command = [str(part) for part in container["command"]]
    script = command[2]
    positional = command[4:]
    assert positional[0] == "http://noka-eval-bff-{{$.pipeline_job_uuid}}:8000"
    assert positional[1] == "{{$.pipeline_job_uuid}}"
    env = {e["name"]: e["value"] for e in container["env"]}
    assert env["MODEL_URL"] == "http://noka-tuned-llm"
    assert env["MODEL_NAME"] == BASE_MODEL
    assert env["EVAL_MODEL_API_URL"] == "http://noka-tuned-llm/v1"
    assert env["MLFLOW_EXPERIMENT"] == "noka-evals"
    assert '--output "$3"' in script


def test_sdg_step_talks_to_the_teacher(compiled):
    container = container_of(compiled["ir"], "sdg")
    env = {e["name"]: e["value"] for e in container["env"]}
    assert env["VLLM_API_BASE"] == "http://sdg-teacher:80/v1"
    assert env["TEACHER_MODEL"] == "openai/gpt-oss-120b"
    assert env["S4_BUCKET"] == "noka-artifacts"


def test_secrets_and_volumes(compiled):
    platform = compiled["platform"]["platforms"]["kubernetes"]["deploymentSpec"]["executors"]
    sdg = platform["exec-sdg"]
    assert sdg["secretAsEnv"][0]["secretName"] == "s4-credentials"
    promote = platform["exec-promote"]
    assert promote["secretAsEnv"][0]["secretName"] == "s4-credentials"
    evals = platform["exec-evals"]
    assert evals["configMapAsVolume"][0]["configMapName"] == "openshift-service-ca.crt"
    # Default config has no HF token secret mounted.
    assert all(s["secretName"] != "hf-token" for s in evals.get("secretAsEnv", []))


def test_hf_token_mounted_only_when_configured(tmp_path):
    from kfp.compiler import Compiler

    package = tmp_path / "pipeline.yaml"
    Compiler().compile(
        build_fine_tuning_pipeline(make_config(hf_token_secret="hf-token")),
        package_path=str(package),
        pipeline_name="noka-fine-tuning",
    )
    documents = list(yaml.safe_load_all(package.read_text(encoding="utf-8")))
    evals = documents[1]["platforms"]["kubernetes"]["deploymentSpec"]["executors"]["exec-evals"]
    assert any(s["secretName"] == "hf-token" for s in evals["secretAsEnv"])


def test_vllm_serving_args_follow_the_base_model(tmp_path):
    """A non-gpt-oss base model serves with ITS args (the chart's values
    convention), passed to the endpoints-up step verbatim."""
    from kfp.compiler import Compiler

    config = make_config(
        base_model="teknium/OpenHermes-2.5-Mistral-7B",
        vllm_args=["--max-model-len", "16384"],
    )
    package = tmp_path / "pipeline.yaml"
    Compiler().compile(
        build_fine_tuning_pipeline(config),
        package_path=str(package),
        pipeline_name="noka-fine-tuning",
    )
    ir = list(yaml.safe_load_all(package.read_text(encoding="utf-8")))[0]
    args = [str(a) for a in container_of(ir, "eval-endpoints-up")["args"]]
    assert "--vllm-args-json" in args
    assert args[args.index("--vllm-args-json") + 1] == '["--max-model-len", "16384"]'
    # The sanitized checkpoint prefix follows the model id.
    assert (
        "s3://noka-artifacts/checkpoints/teknium_OpenHermes-2.5-Mistral-7B/"
        "pipeline-{{$.pipeline_job_uuid}}" in args
    )


def test_step_timeouts(compiled):
    platform = compiled["platform"]["platforms"]["kubernetes"]["deploymentSpec"]["executors"]
    assert platform["exec-sdg"]["activeDeadlineSeconds"] == "14400"
    assert platform["exec-osft-train"]["activeDeadlineSeconds"] == "43200"
    assert platform["exec-evals"]["activeDeadlineSeconds"] == "14400"


def test_pipeline_parameters_are_the_training_hyperparameters(compiled):
    """Only how-hard-this-run-trains is a parameter; the model and stack
    are baked at compile time."""
    parameters = compiled["ir"]["root"]["inputDefinitions"]["parameters"]
    assert set(parameters) == {
        "epochs",
        "effective_batch_size",
        "learning_rate",
        "unfreeze_rank_ratio",
    }
