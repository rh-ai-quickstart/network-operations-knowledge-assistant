"""Compile the real KFP DAG and verify the evaluation and training contracts."""

from pathlib import Path

import pytest
import yaml
from kfp.compiler import Compiler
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
        vllm_args=["--tool-call-parser", "openai", "--max-model-len", "8192"],
        gpu_tolerations=[{"key": "g5-gpu", "effect": "NoSchedule", "operator": "Exists"}],
    )
    return PipelineConfig(**(defaults | overrides))


def compile_config(path: Path, **overrides) -> dict:
    Compiler().compile(
        build_fine_tuning_pipeline(make_config(**overrides)),
        package_path=str(path),
        pipeline_name="noka-fine-tuning",
    )
    ir, platform = list(yaml.safe_load_all(path.read_text(encoding="utf-8")))
    return {"ir": ir, "platform": platform}


@pytest.fixture
def compiled(tmp_path: Path) -> dict:
    return compile_config(tmp_path / "pipeline.yaml")


def container_of(compiled: dict, name: str) -> dict:
    return compiled["ir"]["deploymentSpec"]["executors"][f"exec-{name}"]["container"]


def platform_executors(compiled: dict) -> dict:
    return compiled["platform"]["platforms"]["kubernetes"]["deploymentSpec"]["executors"]


def env_of(container: dict) -> dict:
    values = container["env"]
    names = [entry["name"] for entry in values]
    assert len(names) == len(set(names)), "duplicate env names in compiled step"
    return {entry["name"]: entry.get("value", "") for entry in values}


def dag_for_task(ir: dict, task: dict) -> dict:
    return ir["components"][task["componentRef"]["name"]]["dag"]["tasks"]


def evaluation_dag(ir: dict) -> dict:
    root = ir["root"]["dag"]["tasks"]
    main = dag_for_task(ir, root[root["eval-endpoints-down"]["dependentTasks"][0]])
    evaluation = next(
        task for task in main.values() if task["taskInfo"]["name"] == "evaluate-and-promote"
    )
    return dag_for_task(ir, evaluation)


def test_train_and_eval_run_inside_exit_handler(compiled):
    ir = compiled["ir"]
    root = ir["root"]["dag"]["tasks"]
    cleanup = root["eval-endpoints-down"]
    assert cleanup["dependentTasks"] == ["exit-handler-1"]
    assert cleanup["inputs"]["parameters"]["phase"]["runtimeValue"]["constant"] == "all"
    assert cleanup["triggerPolicy"]["strategy"] == "ALL_UPSTREAM_TASKS_COMPLETED"
    main = dag_for_task(ir, root["exit-handler-1"])
    assert main["sdg"]["dependentTasks"] == ["eval-preflight"]
    assert main["osft-train"]["dependentTasks"] == ["sdg"]
    assert main["osft-train"]["inputs"]["parameters"]["training_key"]["taskOutputParameter"] == {
        "producerTask": "sdg",
        "outputParameterKey": "training_key",
    }
    evaluate = next(
        task for task in main.values() if task["taskInfo"]["name"] == "evaluate-and-promote"
    )
    assert set(evaluate["dependentTasks"]) == {"osft-train", "eval-preflight"}
    assert evaluate["triggerPolicy"]["condition"].endswith("== 'true'")
    assert evaluate["inputs"]["parameters"]["pipelinechannel--eval-preflight-evaluate"] == {
        "taskOutputParameter": {"producerTask": "eval-preflight", "outputParameterKey": "evaluate"}
    }


def test_gpu_workers_release_before_successors_and_scoring(compiled):
    tasks = evaluation_dag(compiled["ir"])
    names = {task["taskInfo"]["name"]: key for key, task in tasks.items()}
    releases = {
        task["inputs"]["parameters"]["phase"]["runtimeValue"]["constant"]: key
        for key, task in tasks.items()
        if key.startswith("eval-endpoints-down")
    }
    ordered = [
        names["Verify candidate artifact"],
        releases["trainer"],
        names["Serve base"],
        names["Collect base"],
        releases["base"],
        names["Serve OSFT"],
        names["Collect osft"],
        names["Serve and seed OSFT+RAG"],
        names["Collect osft-rag"],
        releases["candidate"],
        "eval-score",
        "eval-gate",
    ]
    for earlier, later in zip(ordered, ordered[1:], strict=False):
        assert earlier in tasks[later]["dependentTasks"]
    assert tasks[names["Serve and seed OSFT+RAG"]]["inputs"]["artifacts"][
        "predictor_endpoints"
    ] == {
        "taskOutputArtifact": {
            "outputArtifactKey": "endpoints",
            "producerTask": names["Serve OSFT"],
        }
    }


def test_caching_disabled_on_every_step(compiled):
    ir = compiled["ir"]
    for component in [ir["root"], *ir["components"].values()]:
        for name, task in component.get("dag", {}).get("tasks", {}).items():
            assert task.get("cachingOptions", {}).get("enableCache") is not True, name


def test_run_scoped_steps_read_the_run_id_from_pod_metadata(compiled):
    executors = platform_executors(compiled)
    scopes = (
        "osft-train",
        "eval-preflight",
        "verify-candidate",
        "predictor-up",
        "predictor-up-2",
        "rag-up",
        "promote",
        "eval-endpoints-down",
        "eval-endpoints-down-2",
        "eval-endpoints-down-3",
        "eval-endpoints-down-4",
    )
    for name in scopes:
        assert executors[f"exec-{name}"]["fieldPathAsEnv"] == [
            {"fieldPath": "metadata.labels['pipeline/runid']", "name": "NOKA_PIPELINE_RUN_ID"}
        ]
        assert "$(NOKA_PIPELINE_RUN_ID)" in container_of(compiled, name)["args"]


def test_train_step_receives_the_checkpoint_and_hyperparameters(compiled):
    container = container_of(compiled, "osft-train")
    args = container["args"]
    assert "--base-model" in args and BASE_MODEL in args
    assert any("inputs.parameters" in arg for arg in args)
    assert container["image"] == "registry/noka-bootstrap:tag"
    assert "--reuse-checkpoint-run-id" not in args


def test_reuse_checkpoint_preserves_evaluation_and_mounts_s4(tmp_path):
    source = "00000000-0000-4000-8000-000000000001"
    compiled = compile_config(tmp_path / "pipeline.yaml", reuse_checkpoint_run_id=source)
    args = container_of(compiled, "osft-train")["args"]
    assert args[args.index("--reuse-checkpoint-run-id") + 1] == source
    assert "--reuse-in-place" not in args
    assert (
        platform_executors(compiled)["exec-osft-train"]["secretAsEnv"][0]["secretName"]
        == "s4-credentials"
    )
    assert "--require-comparison" in container_of(compiled, "promote")["args"]


def test_reuse_checkpoint_in_place_binds_the_origin_run(tmp_path):
    source = "00000000-0000-4000-8000-000000000001"
    compiled = compile_config(
        tmp_path / "pipeline.yaml",
        reuse_checkpoint_run_id=source,
        reuse_checkpoint_in_place=True,
    )
    source_uri = f"s3://noka-artifacts/checkpoints/openai_gpt-oss-20b/pipeline-{source}"
    # The evaluated checkpoint lives at the origin prefix: no copy per attempt.
    assert "--reuse-in-place" in container_of(compiled, "osft-train")["args"]
    for name in ("verify-candidate", "promote"):
        args = container_of(compiled, name)["args"]
        assert source_uri in args
        assert args[args.index("--checkpoint-run-id") + 1] == source
    # Preflight freezes the same origin owner into inputs.json so the
    # gate can bind the candidate raw URI to it.
    preflight_args = container_of(compiled, "eval-preflight")["args"]
    assert preflight_args[preflight_args.index("--checkpoint-run-id") + 1] == source


def test_checkpoint_uri_flows_to_verification_and_promotion(compiled):
    expected = "s3://noka-artifacts/checkpoints/openai_gpt-oss-20b/pipeline-$(NOKA_PIPELINE_RUN_ID)"
    for name in ("verify-candidate", "promote"):
        assert expected in container_of(compiled, name)["args"]
    # Without checkpoint reuse the frozen owner is this run itself.
    preflight_args = container_of(compiled, "eval-preflight")["args"]
    assert (
        preflight_args[preflight_args.index("--checkpoint-run-id") + 1] == "$(NOKA_PIPELINE_RUN_ID)"
    )
    for name in ("predictor-up", "predictor-up-2", "rag-up", "promote"):
        args = container_of(compiled, name)["args"]
        assert args[args.index("--candidate") + 1] == "{{$.inputs.artifacts['candidate'].path}}"


def test_gate_report_artifact_handoff(compiled):
    gate = container_of(compiled, "eval-gate")
    assert gate["command"] == ["python", "-m", "evals.gate_publish"]
    assert (
        gate["args"][gate["args"].index("--output") + 1]
        == "{{$.outputs.artifacts['gate_report'].path}}"
    )
    promote_args = container_of(compiled, "promote")["args"]
    assert (
        promote_args[promote_args.index("--gate-report") + 1]
        == "{{$.inputs.artifacts['gate_report'].path}}"
    )
    assert (
        promote_args[promote_args.index("--promotion-output") + 1]
        == "{{$.outputs.artifacts['promotion'].path}}"
    )


def test_only_the_pass_branch_stages_the_checkpoint(compiled):
    ir = compiled["ir"]
    tasks = evaluation_dag(ir)
    branch_group = next(task for key, task in tasks.items() if key.startswith("condition-branches"))
    branches = dag_for_task(ir, branch_group)
    branch_names = {task["taskInfo"]["name"]: task for task in branches.values()}
    passed = branch_names["gate-passed"]
    rejected = branch_names["gate-did-not-pass"]
    condition = passed["triggerPolicy"]["condition"]
    assert condition.endswith("== 'pass'")
    assert "eval-gate-verdict" in condition
    assert rejected["triggerPolicy"]["condition"] == f"!({condition})"
    promotion = dag_for_task(ir, passed)["promote"]
    assert set(promotion["inputs"]["artifacts"]) == {"candidate", "gate_report"}
    assert "reject-candidate" in dag_for_task(ir, rejected)


def test_collectors_use_run_owned_endpoint_artifacts(compiled):
    tasks = evaluation_dag(compiled["ir"])
    legs = {}
    for name, task in tasks.items():
        if name.startswith("eval-collect"):
            leg = task["inputs"]["parameters"]["leg"]["runtimeValue"]["constant"]
            legs[leg] = task["inputs"]["artifacts"]["endpoints"]["taskOutputArtifact"][
                "producerTask"
            ]
    assert {leg: tasks[name]["taskInfo"]["name"] for leg, name in legs.items()} == {
        "base": "Serve base",
        "osft": "Serve OSFT",
        "osft-rag": "Serve and seed OSFT+RAG",
    }


def test_reuse_collections_skip_gpu_serving_entirely(tmp_path):
    """The score/gate-only retry path: with a collection-reuse pin the
    graph compiles without any model serving — the three collect steps
    copy the pinned run's KFP artifacts instead (2026-12-12: fresh runs
    kept re-paying ~2-3h of GPU re-collection for score-stage fixes)."""
    compiled = compile_config(
        tmp_path / "pipeline.yaml",
        reuse_collections_run_id="ef870282-cac2-4f47-b250-d37fa6bee62a",
    )
    executors = platform_executors(compiled)
    for name in (
        "exec-eval-collect-reuse",
        "exec-eval-collect-reuse-2",
        "exec-eval-collect-reuse-3",
        "exec-eval-score",
        "exec-eval-gate",
        "exec-promote",
    ):
        assert name in executors
    for name in (
        "exec-predictor-up",
        "exec-predictor-up-2",
        "exec-rag-up",
        "exec-eval-collect",
        "exec-eval-collect-2",
        "exec-eval-collect-3",
    ):
        assert name not in executors
    prior = "ef870282-cac2-4f47-b250-d37fa6bee62a"
    for name in ("eval-collect-reuse", "eval-collect-reuse-2", "eval-collect-reuse-3"):
        args = container_of(compiled, name)["args"]
        assert args[args.index("--reuse-prior") + 1] == prior
        assert args[args.index("--artifact-root") + 1] == "pipelines/noka-fine-tuning"
    assert env_of(container_of(compiled, "eval-collect-reuse"))["S4_BUCKET"] == "noka-artifacts"
    preflight_args = container_of(compiled, "eval-preflight")["args"]
    assert preflight_args[preflight_args.index("--collection-reuse-run-id") + 1] == prior


def test_reuse_collections_run_sequentially_into_score(tmp_path):
    compiled = compile_config(
        tmp_path / "pipeline.yaml",
        reuse_collections_run_id="ef870282-cac2-4f47-b250-d37fa6bee62a",
    )
    tasks = evaluation_dag(compiled["ir"])
    assert "eval-collect-reuse" in tasks["eval-collect-reuse-2"]["dependentTasks"]
    assert "eval-collect-reuse-2" in tasks["eval-collect-reuse-3"]["dependentTasks"]
    assert "eval-collect-reuse-3" in tasks["eval-score"]["dependentTasks"]
    collection_tasks = ("eval-collect-reuse", "eval-collect-reuse-2", "eval-collect-reuse-3")
    assert {
        leg: tasks[name]["taskInfo"]["name"]
        for leg, name in zip(("base", "osft", "osft-rag"), collection_tasks, strict=True)
    } == {
        "base": "Reuse base collection",
        "osft": "Reuse osft collection",
        "osft-rag": "Reuse osft-rag collection",
    }


def test_sdg_step_talks_to_the_teacher(compiled):
    variables = env_of(container_of(compiled, "sdg"))
    assert variables["VLLM_API_BASE"] == "http://sdg-teacher:80/v1"
    assert variables["TEACHER_MODEL"] == "openai/gpt-oss-120b"
    assert variables["S4_BUCKET"] == "noka-artifacts"


def test_teacher_token_limits_reach_the_sdg_executor(tmp_path):
    compiled = compile_config(
        tmp_path / "pipeline.yaml",
        teacher_context_tokens=8192,
        teacher_token_budget=350000,
        compact_teacher=True,
        compact_teacher_options={
            "SDG_COMPACT_MAX_COMPLETION_TOKENS": "2560",
            "SDG_COMPACT_REASONING_EFFORT": "medium",
            "SDG_COMPACT_RESPONSE_FORMAT": "json_object",
            "SDG_COMPACT_INSTRUCTIONS": "Focus on escalation criteria.",
        },
    )
    variables = env_of(container_of(compiled, "sdg"))
    assert variables["SDG_TEACHER_CONTEXT_TOKENS"] == "8192"
    assert variables["SDG_TEACHER_TOKEN_BUDGET"] == "350000"
    assert variables["SDG_COMPACT_TEACHER"] == "true"
    assert variables["SDG_COMPACT_MAX_COMPLETION_TOKENS"] == "2560"
    assert variables["SDG_COMPACT_REASONING_EFFORT"] == "medium"
    assert variables["SDG_COMPACT_RESPONSE_FORMAT"] == "json_object"
    assert variables["SDG_COMPACT_INSTRUCTIONS"] == "Focus on escalation criteria."


def test_secrets_and_volumes(compiled):
    executors = platform_executors(compiled)
    for name in ("sdg", "promote"):
        assert executors[f"exec-{name}"]["secretAsEnv"][0]["secretName"] == "s4-credentials"
    assert (
        executors["exec-eval-gate"]["configMapAsVolume"][0]["configMapName"]
        == "noka-pipeline-service-ca"
    )
    assert all(
        secret["secretName"] != "hf-token"
        for secret in executors["exec-eval-gate"].get("secretAsEnv", [])
    )


def test_hf_token_mounted_only_for_direct_collectors_when_configured(tmp_path):
    compiled = compile_config(tmp_path / "pipeline.yaml", hf_token_secret="hf-token")
    executors = platform_executors(compiled)
    for name in ("exec-eval-collect", "exec-eval-collect-2"):
        assert any(secret["secretName"] == "hf-token" for secret in executors[name]["secretAsEnv"])
    assert not executors["exec-eval-collect-3"].get("secretAsEnv")


def test_vllm_serving_args_follow_the_base_model(tmp_path):
    compiled = compile_config(
        tmp_path / "pipeline.yaml",
        base_model="teknium/OpenHermes-2.5-Mistral-7B",
        vllm_args=["--max-model-len", "16384"],
    )
    for name in ("predictor-up", "predictor-up-2"):
        args = container_of(compiled, name)["args"]
        assert args[args.index("--vllm-args-json") + 1] == '["--max-model-len", "16384"]'
    assert (
        "s3://noka-artifacts/checkpoints/teknium_OpenHermes-2.5-Mistral-7B/"
        "pipeline-$(NOKA_PIPELINE_RUN_ID)"
    ) in container_of(compiled, "verify-candidate")["args"]


def test_step_timeouts(compiled):
    executors = platform_executors(compiled)
    assert executors["exec-sdg"]["activeDeadlineSeconds"] == "14400"
    assert executors["exec-osft-train"]["activeDeadlineSeconds"] == "43200"
    # 2026-12-12: 4h -> 6h — a degraded-judge score leg (sweep + two
    # retry rounds) died at exactly the 14400s cap mid-retry.
    assert executors["exec-eval-score"]["activeDeadlineSeconds"] == "21600"


def test_eval_role_labels_only_the_scoring_executor(compiled):
    executors = platform_executors(compiled)
    labeled = {
        name
        for name, options in executors.items()
        if options.get("podMetadata", {}).get("labels", {}).get("noka-eval-role") == "score"
    }
    assert labeled == {"exec-eval-score"}


def test_private_embedding_profile_releases_predictor_before_scoring(tmp_path):
    compiled = compile_config(
        tmp_path / "pipeline.yaml",
        embedding_url="run-local",
        ragas_max_workers=1,
        ragas_strictness=1,
    )
    tasks = evaluation_dag(compiled["ir"])
    score_dependencies = tasks["eval-score"]["dependentTasks"]
    release = next(
        tasks[name] for name in score_dependencies if name.startswith("eval-endpoints-down")
    )
    phase = release["inputs"]["parameters"]["phase"]["runtimeValue"]["constant"]
    assert phase == "candidate-predictor"
    score_environment = env_of(container_of(compiled, "eval-score"))
    assert score_environment["EVAL_EMBEDDING_API_URL"] == "run-local"
    assert score_environment["EVAL_RAGAS_MAX_WORKERS"] == "1"
    assert score_environment["EVAL_RAGAS_STRICTNESS"] == "1"
    assert score_environment["EVAL_RAGAS_MIN_COVERAGE"] == "1.0"


def test_partial_evidence_floor_is_baked_into_every_judge_env_task(tmp_path):
    # Preflight freezes the floor into inputs.json; the gate later enforces
    # that frozen value (it carries no judge env of its own).
    compiled = compile_config(tmp_path / "pipeline.yaml", ragas_min_coverage=0.6)
    for step in ("eval-preflight", "eval-score"):
        assert env_of(container_of(compiled, step))["EVAL_RAGAS_MIN_COVERAGE"] == "0.6"


def test_ragas_metric_set_is_baked_into_every_judge_env_task(tmp_path):
    # Same freeze-and-enforce split as the coverage floor: preflight
    # freezes the set into inputs.json and the gate (no judge env of its
    # own) later binds the report to exactly that set. Default = every
    # supported metric.
    compiled = compile_config(tmp_path / "pipeline.yaml")
    for step in ("eval-preflight", "eval-score"):
        assert env_of(container_of(compiled, step))["EVAL_RAGAS_METRICS"] == (
            "faithfulness,answer_relevancy,context_precision,context_recall"
        )
    compiled = compile_config(
        tmp_path / "pipeline.yaml",
        ragas_metrics=("faithfulness", "context_recall"),
    )
    for step in ("eval-preflight", "eval-score"):
        assert env_of(container_of(compiled, step))["EVAL_RAGAS_METRICS"] == (
            "faithfulness,context_recall"
        )


def test_step_timeouts_follow_the_config(tmp_path):
    compiled = compile_config(
        tmp_path / "pipeline.yaml",
        step_timeouts=StepTimeouts(sdg=60, train=120, evals=180, endpoints=240, promote=300),
    )
    executors = platform_executors(compiled)
    expected = {
        "sdg": "60",
        "osft-train": "120",
        "eval-score": "180",
        "eval-gate": "180",
        "predictor-up": "240",
        "rag-up": "240",
        "eval-endpoints-down": "240",
        "promote": "300",
    }
    for name, seconds in expected.items():
        assert executors[f"exec-{name}"]["activeDeadlineSeconds"] == seconds


def test_endpoints_wait_seconds_flows_into_up_and_down_steps(tmp_path):
    compiled = compile_config(tmp_path / "pipeline.yaml", endpoints_wait_seconds=900.0)
    for name in ("predictor-up", "rag-up", "eval-endpoints-down"):
        args = container_of(compiled, name)["args"]
        assert args[args.index("--wait-seconds") + 1] == "900.0"


def test_step_timeouts_reject_non_positive_values():
    with pytest.raises(ValueError, match="train.*positive"):
        StepTimeouts(train=0)
    with pytest.raises(ValueError, match="sdg.*positive"):
        StepTimeouts(sdg=-1)


def test_pipeline_parameters_include_hyperparameters_and_opt_in_evaluation(compiled):
    parameters = compiled["ir"]["root"]["inputDefinitions"]["parameters"]
    assert set(parameters) == {
        "dataset_s3_key",
        "epochs",
        "effective_batch_size",
        "learning_rate",
        "unfreeze_rank_ratio",
        "max_seq_len",
        "max_tokens_per_gpu",
        "evaluate_reused_dataset",
        "corpus_manifest_uri",
        "corpus_manifest_sha256",
        "wait_for_teacher_release",
    }
    assert parameters["evaluate_reused_dataset"]["defaultValue"] is False
