"""Definition tests: compile in-memory and assert the compiled graph.

These exercise the real kfp compiler (no doubles), then read the IR back
and assert the mechanics the chain depends on: step order, the exit
handler tearing the eval endpoints down, caching disabled (a cached
teardown would leak the serving GPU), run IDs from pod metadata, the gate
report artifact handoff, and the per-model vLLM serving args.
"""

from pathlib import Path

import pytest
import yaml
from noka_pipeline.definition import (
    PipelineConfig,
    PipelineImages,
    StepTimeouts,
    build_fine_tuning_pipeline,
)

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


def env_of(container: dict) -> dict:
    """Env as a name->value dict, but first refuse duplicate names:
    Kubernetes rejects them at pod admission, so a compile bug that
    sets one env var twice must fail here, not in the cluster."""
    names = [e["name"] for e in container["env"]]
    duplicates = sorted({n for n in names if names.count(n) > 1})
    assert not duplicates, f"duplicate env names in compiled step: {duplicates}"
    return {e["name"]: e["value"] for e in container["env"]}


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


def test_run_scoped_steps_read_the_run_id_from_pod_metadata(compiled):
    executors = compiled["platform"]["platforms"]["kubernetes"]["deploymentSpec"]["executors"]
    for name in ("osft-train", "eval-endpoints-up", "evals", "promote", "eval-endpoints-down"):
        assert executors[f"exec-{name}"]["fieldPathAsEnv"] == [
            {"fieldPath": "metadata.labels['pipeline/runid']", "name": "NOKA_PIPELINE_RUN_ID"}
        ]
        container = container_of(compiled["ir"], name)
        command_and_args = container["command"] + container.get("args", [])
        assert any("$(NOKA_PIPELINE_RUN_ID)" in str(part) for part in command_and_args)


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
    expected_suffix = "checkpoints/openai_gpt-oss-20b/pipeline-$(NOKA_PIPELINE_RUN_ID)"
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
    assert positional[0] == "http://noka-eval-bff-$(NOKA_PIPELINE_RUN_ID):8000"
    assert positional[1] == "$(NOKA_PIPELINE_RUN_ID)"
    env = env_of(container)
    assert env["MODEL_URL"] == "http://noka-tuned-llm"
    assert env["MODEL_NAME"] == BASE_MODEL
    assert env["EVAL_MODEL_API_URL"] == "http://noka-tuned-llm/v1"
    assert env["MLFLOW_EXPERIMENT"] == "noka-evals"
    assert '--output "$3"' in script


def test_sdg_step_talks_to_the_teacher(compiled):
    container = container_of(compiled["ir"], "sdg")
    env = env_of(container)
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
    assert evals["configMapAsVolume"][0]["configMapName"] == "noka-pipeline-service-ca"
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
        "pipeline-$(NOKA_PIPELINE_RUN_ID)" in args
    )


def test_step_timeouts(compiled):
    platform = compiled["platform"]["platforms"]["kubernetes"]["deploymentSpec"]["executors"]
    assert platform["exec-sdg"]["activeDeadlineSeconds"] == "14400"
    assert platform["exec-osft-train"]["activeDeadlineSeconds"] == "43200"
    assert platform["exec-evals"]["activeDeadlineSeconds"] == "14400"


def test_step_timeouts_follow_the_config(tmp_path):
    """The deadlines are chart values (pipelines.timeouts.*) baked at
    compile time — a per-deployment override reaches every step."""
    from kfp.compiler import Compiler

    config = make_config(
        step_timeouts=StepTimeouts(sdg=60, train=120, evals=180, endpoints=240, promote=300)
    )
    package = tmp_path / "pipeline.yaml"
    Compiler().compile(
        build_fine_tuning_pipeline(config),
        package_path=str(package),
        pipeline_name="noka-fine-tuning",
    )
    platform = list(yaml.safe_load_all(package.read_text(encoding="utf-8")))[1]
    executors = platform["platforms"]["kubernetes"]["deploymentSpec"]["executors"]
    assert executors["exec-sdg"]["activeDeadlineSeconds"] == "60"
    assert executors["exec-osft-train"]["activeDeadlineSeconds"] == "120"
    assert executors["exec-evals"]["activeDeadlineSeconds"] == "180"
    assert executors["exec-eval-endpoints-up"]["activeDeadlineSeconds"] == "240"
    assert executors["exec-promote"]["activeDeadlineSeconds"] == "300"


def test_endpoints_wait_seconds_flows_into_the_up_step(tmp_path):
    """pipelines.evalEndpointsWaitSeconds is baked as the --wait-seconds
    arg the bootstrap eval-endpoints up command parses (APPENG-7150:
    the override was config-mapped but never asserted in compiled
    output)."""
    from kfp.compiler import Compiler

    config = make_config(endpoints_wait_seconds=900.0)
    package = tmp_path / "pipeline.yaml"
    Compiler().compile(
        build_fine_tuning_pipeline(config),
        package_path=str(package),
        pipeline_name="noka-fine-tuning",
    )
    ir = list(yaml.safe_load_all(package.read_text(encoding="utf-8")))[0]
    args = [str(arg) for arg in container_of(ir, "eval-endpoints-up")["args"]]
    assert args[args.index("--wait-seconds") + 1] == "900.0"


def test_step_timeouts_reject_non_positive_values():
    """A non-positive cap is unrepresentable: Kubernetes rejects the pod
    only at admission, hours into a run (APPENG-7150)."""
    with pytest.raises(ValueError, match="train.*positive"):
        StepTimeouts(train=0)
    with pytest.raises(ValueError, match="sdg.*positive"):
        StepTimeouts(sdg=-1)


def test_evals_step_carries_the_gate_contract(compiled):
    """The gate (evals-gate, MLflow mode) reads its contract from env:
    judge metrics are expected-absent (the judge leg is eval-Job-only
    so far — the run gates composite-only), and the judge thresholds
    come from chart values when set."""
    env = env_of(container_of(compiled["ir"], "evals"))
    assert env["EVAL_JUDGE_REQUIRED"] == "false"


def test_evals_step_sets_judge_thresholds_when_configured(tmp_path):
    from kfp.compiler import Compiler

    config = make_config(judge_correctness_threshold="0.6", judge_refusal_threshold="0.95")
    package = tmp_path / "pipeline.yaml"
    Compiler().compile(
        build_fine_tuning_pipeline(config),
        package_path=str(package),
        pipeline_name="noka-fine-tuning",
    )
    ir = list(yaml.safe_load_all(package.read_text(encoding="utf-8")))[0]
    env = env_of(container_of(ir, "evals"))
    assert env["EVAL_JUDGE_CORRECTNESS_THRESHOLD"] == "0.6"
    assert env["EVAL_JUDGE_REFUSAL_THRESHOLD"] == "0.95"


def test_evals_step_leaves_thresholds_unset_by_default(compiled):
    """No thresholds configured (empty chart values) = no env = the
    gate applies its packaged defaults."""
    env = env_of(container_of(compiled["ir"], "evals"))
    assert "EVAL_JUDGE_CORRECTNESS_THRESHOLD" not in env
    assert "EVAL_JUDGE_REFUSAL_THRESHOLD" not in env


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
