"""Build the three-way evaluation tail from the compiled deployment profile."""

import dataclasses
import json
from types import SimpleNamespace

from common.k8s import RUN_LOCAL_EMBEDDING
from common.s4 import PIPELINE_RECEIPT_PREFIX, PIPELINE_RECEIPT_PREFIX_ENV
from kfp import dsl
from kfp.kubernetes import (
    add_pod_label,
    set_image_pull_policy,
    set_timeout,
    use_field_path_as_env,
    use_secret_as_env,
)

from noka_pipeline.definition import (
    KSERVE_DEPLOYMENT_MODE_ARG,
    RUN_ID,
    RUN_ID_ENV,
    RUN_ID_FIELD,
    PipelineConfig,
    _hf_token,
    _mlflow_env,
    _s4_env,
    apply_executor_tolerations,
)


def configure_task(
    task: dsl.PipelineTask, timeout: int, executor_tolerations: list[dict] | None = None
) -> None:
    task.set_caching_options(False)
    set_image_pull_policy(task, "Always")
    set_timeout(task, timeout)
    use_field_path_as_env(task, RUN_ID_ENV, RUN_ID_FIELD)
    apply_executor_tolerations(task, executor_tolerations)


def configure_eval(task: dsl.PipelineTask, config: PipelineConfig) -> None:
    resources = config.eval_resources or {}
    for method, section, resource in (
        (task.set_cpu_request, "requests", "cpu"),
        (task.set_memory_request, "requests", "memory"),
        (task.set_cpu_limit, "limits", "cpu"),
        (task.set_memory_limit, "limits", "memory"),
    ):
        if quantity := resources.get(section, {}).get(resource):
            method(str(quantity))


def _judge_env(task: dsl.PipelineTask, config: PipelineConfig) -> None:
    for name, value in {
        "EVAL_JUDGE_URL": config.ragas_judge_url,
        "EVAL_JUDGE_MODEL": config.ragas_judge_model,
        "EVAL_JUDGE_REVISION": config.judge_revision,
        "EVAL_QUALITY_PROFILE": config.eval_quality_profile,
        "EVAL_RAGAS_MIN_COVERAGE": str(config.ragas_min_coverage),
        "EVAL_RAGAS_METRICS": ",".join(config.ragas_metrics),
        "EVAL_EMBEDDING_API_URL": config.embedding_url,
        "EVAL_EMBEDDING_MODEL": config.embedding_model,
        "EVAL_EMBEDDING_REVISION": config.embedding_revision,
    }.items():
        task.set_env_variable(name, value)
    if config.judge_key_secret:
        use_secret_as_env(
            task,
            secret_name=config.judge_key_secret,
            secret_key_to_env={"EVAL_JUDGE_API_KEY": "EVAL_JUDGE_API_KEY"},
        )
    if config.embedding_key_secret:
        use_secret_as_env(
            task,
            secret_name=config.embedding_key_secret,
            secret_key_to_env={"EVAL_EMBEDDING_API_KEY": "EVAL_EMBEDDING_API_KEY"},
        )


def _preflight_env(task: dsl.PipelineTask, config: PipelineConfig) -> None:
    images = dataclasses.asdict(config.images)
    for name in ("ogx_image", "database_image"):
        images[name] = (config.rag_profile or {}).get(name, "")
    task.set_env_variable("EVAL_IMAGE_DIGESTS_JSON", json.dumps(images))
    task.set_env_variable("EVAL_MCQ_REVISION", config.mcq_revision)
    _judge_env(task, config)


def _up_args(config: PipelineConfig) -> list[str]:
    return [
        "--run-id",
        RUN_ID,
        "--bootstrap-image",
        config.images.bootstrap,
        "--vllm-image",
        config.images.vllm,
        "--bff-image",
        config.images.bff,
        "--bucket",
        config.bucket,
        KSERVE_DEPLOYMENT_MODE_ARG,
        "--vllm-args-json",
        json.dumps(config.vllm_args or []),
        "--resources-json",
        json.dumps(config.vllm_resources or {}),
        "--candidate-resources-json",
        json.dumps(config.candidate_resources or {}),
        "--tolerations-json",
        json.dumps(config.gpu_tolerations or []),
        "--node-selector-json",
        json.dumps(config.eval_node_selector or {}),
        "--rag-profile-json",
        json.dumps(config.rag_profile or {}),
        "--vector-store-name",
        config.vector_store_name,
        "--wait-seconds",
        str(config.endpoints_wait_seconds),
        *(
            [
                "--eval-hub-namespace",
                config.eval_hub_namespace,
                "--eval-hub-provider-id",
                config.eval_hub_provider_id,
            ]
            if config.eval_hub_namespace
            else []
        ),
        *(["--hf-token-secret", config.hf_token_secret] if config.hf_token_secret else []),
    ]


def evaluation_components(config: PipelineConfig):
    images = config.images
    checkpoint_uri = config.checkpoint_s3_uri()
    # Which run id the checkpoint prefix must be bound to: with in-place
    # reuse, the reused (origin) run owns the evaluated checkpoint.
    checkpoint_run_id = (
        config.reuse_checkpoint_run_id
        if config.reuse_checkpoint_run_id and config.reuse_checkpoint_in_place
        else RUN_ID
    )

    @dsl.container_component
    def eval_preflight(
        dataset_s3_key: str,
        evaluate_reused_dataset: bool,
        corpus_manifest_uri: str,
        corpus_manifest_sha256: str,
        inputs: dsl.Output[dsl.Artifact],
        evaluate: dsl.OutputPath(str),
    ):
        return dsl.ContainerSpec(
            image=images.evals,
            command=["python", "-m", "evals.pipeline_inputs"],
            args=[
                "--run-id",
                RUN_ID,
                "--base-model",
                config.base_model,
                "--base-revision",
                config.base_revision,
                "--collection-reuse-run-id",
                config.reuse_collections_run_id,
                # The gate binds the candidate raw URI to this run id
                # (frozen into inputs.json; equals this run unless
                # in-place checkpoint reuse pins an origin run).
                "--checkpoint-run-id",
                checkpoint_run_id,
                "--dataset-s3-key",
                dataset_s3_key,
                "--evaluate-reused-dataset",
                evaluate_reused_dataset,
                "--corpus-manifest-uri",
                corpus_manifest_uri,
                "--corpus-manifest-sha256",
                corpus_manifest_sha256,
                "--serving-resources-json",
                json.dumps(
                    {
                        "base": config.vllm_resources or {},
                        "candidate": config.candidate_resources or {},
                    }
                ),
                "--rag-profile-json",
                json.dumps(config.rag_profile or {}),
                "--output",
                inputs.path,
                "--evaluate-output",
                evaluate,
            ],
        )

    @dsl.container_component
    def verify_candidate(inputs: dsl.Input[dsl.Artifact], candidate: dsl.Output[dsl.Artifact]):
        return dsl.ContainerSpec(
            image=images.bootstrap,
            command=["python", "-m", "bootstrap", "eval-checkpoint", "candidate"],
            args=[
                "--run-id",
                RUN_ID,
                "--checkpoint-run-id",
                checkpoint_run_id,
                "--uri",
                checkpoint_uri,
                "--inputs",
                inputs.path,
                "--output",
                candidate.path,
            ],
        )

    @dsl.container_component
    def predictor_up(
        phase: str,
        inputs: dsl.Input[dsl.Artifact],
        candidate: dsl.Input[dsl.Artifact],
        endpoints: dsl.Output[dsl.Artifact],
    ):
        return dsl.ContainerSpec(
            image=images.bootstrap,
            command=["python", "-m", "bootstrap", "eval-endpoints", "up"],
            args=[
                "--phase",
                phase,
                "--inputs",
                inputs.path,
                "--candidate",
                candidate.path,
                "--output",
                endpoints.path,
                *_up_args(config),
            ],
        )

    @dsl.container_component
    def rag_up(
        inputs: dsl.Input[dsl.Artifact],
        candidate: dsl.Input[dsl.Artifact],
        predictor_endpoints: dsl.Input[dsl.Artifact],
        endpoints: dsl.Output[dsl.Artifact],
    ):
        return dsl.ContainerSpec(
            image=images.bootstrap,
            command=["python", "-m", "bootstrap", "eval-endpoints", "up"],
            args=[
                "--phase",
                "rag",
                "--inputs",
                inputs.path,
                "--candidate",
                candidate.path,
                "--predictor-endpoints",
                predictor_endpoints.path,
                "--output",
                endpoints.path,
                *_up_args(config),
            ],
        )

    @dsl.container_component
    def eval_endpoints_down(phase: str):
        return dsl.ContainerSpec(
            image=images.bootstrap,
            command=["python", "-m", "bootstrap", "eval-endpoints", "down"],
            args=[
                "--phase",
                phase,
                "--run-id",
                RUN_ID,
                "--wait-seconds",
                str(min(config.endpoints_wait_seconds, config.step_timeouts.endpoints)),
            ],
        )

    @dsl.container_component
    def eval_collect(
        leg: str,
        inputs: dsl.Input[dsl.Artifact],
        endpoints: dsl.Input[dsl.Artifact],
        responses: dsl.Output[dsl.Artifact],
    ):
        return dsl.ContainerSpec(
            image=images.evals,
            command=["evals-collect"],
            args=[
                "--leg",
                leg,
                "--inputs",
                inputs.path,
                "--endpoints",
                endpoints.path,
                "--output-dir",
                responses.path,
            ],
        )

    @dsl.container_component
    def eval_collect_reuse(
        leg: str,
        inputs: dsl.Input[dsl.Artifact],
        responses: dsl.Output[dsl.Artifact],
    ):
        # Score/gate-only retry: copy this leg's collection from the pinned
        # prior run's KFP artifacts instead of serving both models on GPU.
        return dsl.ContainerSpec(
            image=images.evals,
            command=["evals-collect"],
            args=[
                "--leg",
                leg,
                "--inputs",
                inputs.path,
                "--output-dir",
                responses.path,
                "--reuse-prior",
                config.reuse_collections_run_id,
                "--artifact-root",
                f"{config.artifact_base_path}/{config.name}",
            ],
        )

    @dsl.container_component
    def eval_score(
        inputs: dsl.Input[dsl.Artifact],
        candidate: dsl.Input[dsl.Artifact],
        base: dsl.Input[dsl.Artifact],
        osft: dsl.Input[dsl.Artifact],
        osft_rag: dsl.Input[dsl.Artifact],
        comparison: dsl.Output[dsl.Artifact],
    ):
        return dsl.ContainerSpec(
            image=images.evals,
            command=["evals-score"],
            args=[
                "--inputs",
                inputs.path,
                "--candidate",
                candidate.path,
                "--base",
                base.path,
                "--osft",
                osft.path,
                "--osft-rag",
                osft_rag.path,
                "--output-dir",
                comparison.path,
            ],
        )

    @dsl.container_component
    def eval_gate(
        comparison: dsl.Input[dsl.Artifact],
        gate_report: dsl.Output[dsl.Artifact],
        verdict: dsl.OutputPath(str),
    ):
        return dsl.ContainerSpec(
            image=images.evals,
            command=["python", "-m", "evals.gate_publish"],
            args=[
                "--comparison-dir",
                comparison.path,
                "--output",
                gate_report.path,
                "--verdict-output",
                verdict,
            ],
        )

    @dsl.container_component
    def reject_candidate(verdict: str):
        return dsl.ContainerSpec(
            image=images.evals,
            command=["/bin/sh", "-c", 'echo "Comparison verdict: $1" >&2; exit 1', "--"],
            args=[verdict],
        )

    @dsl.container_component
    def promote(
        gate_report: dsl.Input[dsl.Artifact],
        candidate: dsl.Input[dsl.Artifact],
        promotion: dsl.Output[dsl.Artifact],
    ):
        return dsl.ContainerSpec(
            image=images.bootstrap,
            command=["python", "-m", "bootstrap", "promote-checkpoint"],
            args=[
                "--require-comparison",
                "--run-id",
                RUN_ID,
                "--checkpoint-run-id",
                checkpoint_run_id,
                "--checkpoint-s3-uri",
                checkpoint_uri,
                "--candidate",
                candidate.path,
                "--gate-report",
                gate_report.path,
                "--base-model",
                config.base_model,
                "--promotion-output",
                promotion.path,
                *(["--registry-required"] if config.registry_required else []),
            ],
        )

    return SimpleNamespace(
        preflight=eval_preflight,
        verify=verify_candidate,
        predictor_up=predictor_up,
        rag_up=rag_up,
        down=eval_endpoints_down,
        collect=eval_collect,
        collect_reuse=eval_collect_reuse,
        score=eval_score,
        gate=eval_gate,
        reject=reject_candidate,
        promote=promote,
    )


def prepare_preflight(task, config: PipelineConfig) -> None:
    configure_task(task, config.step_timeouts.endpoints, config.executor_tolerations)
    configure_eval(task, config)
    _preflight_env(task, config)


def _collect(components, config, leg, inputs, up):
    task = components.collect(leg=leg, inputs=inputs, endpoints=up.outputs["endpoints"])
    task.set_display_name(f"Collect {leg}")
    configure_task(task, config.step_timeouts.evals, config.executor_tolerations)
    configure_eval(task, config)
    if leg != "osft-rag":
        _hf_token(task, config)
        task.set_env_variable("LM_EVAL_CMD", "lm_eval")
        task.set_env_variable("HF_HOME", "/app/hf-cache")
    return task.outputs["responses"]


def _reuse_collect(components, config, leg, inputs, predecessor):
    task = components.collect_reuse(leg=leg, inputs=inputs)
    task.set_display_name(f"Reuse {leg} collection")
    task.after(predecessor)
    configure_task(task, config.step_timeouts.endpoints, config.executor_tolerations)
    configure_eval(task, config)
    _s4_env(task, config.bucket)
    return task


def _serve_and_collect(components, config, inputs, candidate, predecessor):
    """Bring both models up on GPU and collect the three comparison legs."""
    base_up = components.predictor_up(phase="base", inputs=inputs, candidate=candidate)
    _bring_up(base_up.after(predecessor), config, "Serve base")
    base = _collect(components, config, "base", inputs, base_up)
    base_down = components.down(phase="base").after(base.task)
    configure_task(base_down, config.step_timeouts.endpoints, config.executor_tolerations)
    candidate_up = components.predictor_up(phase="candidate", inputs=inputs, candidate=candidate)
    _bring_up(candidate_up.after(base_down), config, "Serve OSFT")
    osft = _collect(components, config, "osft", inputs, candidate_up)
    rag_up = components.rag_up(
        inputs=inputs, candidate=candidate, predictor_endpoints=candidate_up.outputs["endpoints"]
    )
    _bring_up(rag_up.after(osft.task), config, "Serve and seed OSFT+RAG")
    osft_rag = _collect(components, config, "osft-rag", inputs, rag_up)
    down_phase = (
        "candidate-predictor" if config.embedding_url == RUN_LOCAL_EMBEDDING else "candidate"
    )
    candidate_down = components.down(phase=down_phase).after(osft_rag.task)
    configure_task(candidate_down, config.step_timeouts.endpoints, config.executor_tolerations)
    return candidate_down, {"base": base, "osft": osft, "osft_rag": osft_rag}


def _reuse_collections(components, config, inputs, predecessor):
    """Copy the pinned prior run's collections; no GPU is served at all.

    Keys are eval-score's parameter names (the osft-rag leg maps to
    osft_rag), so collect_comparison can splat them as kwargs."""
    responses = {}
    previous = predecessor
    for leg, parameter in (("base", "base"), ("osft", "osft"), ("osft-rag", "osft_rag")):
        task = _reuse_collect(components, config, leg, inputs, previous)
        responses[parameter] = task.outputs["responses"]
        previous = task
    return responses


def _bring_up(task, config, display_name):
    task.set_display_name(display_name)
    configure_task(task, config.step_timeouts.endpoints, config.executor_tolerations)
    _s4_env(task, config.bucket)
    return task


def collect_comparison(components, config, inputs, train):
    verify = components.verify(inputs=inputs).after(train)
    _bring_up(verify, config, "Verify candidate artifact")
    candidate = verify.outputs["candidate"]
    release_trainer = components.down(phase="trainer").after(verify)
    configure_task(release_trainer, config.step_timeouts.endpoints, config.executor_tolerations)
    if config.reuse_collections_run_id:
        responses = _reuse_collections(components, config, inputs, release_trainer)
        score = components.score(inputs=inputs, candidate=candidate, **responses).after(
            responses["osft_rag"].task
        )
    else:
        candidate_down, responses = _serve_and_collect(
            components, config, inputs, candidate, release_trainer
        )
        score = components.score(inputs=inputs, candidate=candidate, **responses).after(
            candidate_down
        )
    configure_task(score, config.step_timeouts.evals, config.executor_tolerations)
    configure_eval(score, config)
    add_pod_label(score, "noka-eval-role", "score")
    _judge_env(score, config)
    score.set_env_variable("EVAL_RAGAS_MAX_WORKERS", str(config.ragas_max_workers))
    score.set_env_variable("EVAL_RAGAS_STRICTNESS", str(config.ragas_strictness))
    return candidate, score.outputs["comparison"]


def run_evaluation(components, config, inputs, train) -> None:
    candidate, comparison = collect_comparison(components, config, inputs, train)
    gate = components.gate(comparison=comparison)
    configure_task(gate, config.step_timeouts.evals, config.executor_tolerations)
    configure_eval(gate, config)
    _s4_env(gate, config.bucket)
    gate.set_env_variable(PIPELINE_RECEIPT_PREFIX_ENV, PIPELINE_RECEIPT_PREFIX)
    if config.mlflow_tracking_uri:
        _mlflow_env(gate, config)
    verdict = gate.outputs["verdict"]
    with dsl.If(verdict == "pass", name="gate-passed"):
        promotion = components.promote(gate_report=gate.outputs["gate_report"], candidate=candidate)
        configure_task(promotion, config.step_timeouts.promote, config.executor_tolerations)
        _s4_env(promotion, config.bucket)
        promotion.set_env_variable("EVAL_QUALITY_PROFILE", config.eval_quality_profile)
        promotion.set_env_variable(PIPELINE_RECEIPT_PREFIX_ENV, PIPELINE_RECEIPT_PREFIX)
        if config.registry_required:
            _mlflow_env(promotion, config)
    with dsl.Else(name="gate-did-not-pass"):
        rejection = components.reject(verdict=verdict)
        configure_task(rejection, config.step_timeouts.evals, config.executor_tolerations)
