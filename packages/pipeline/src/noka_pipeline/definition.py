"""Compile the NOKA fine-tuning and three-way candidate evaluation DAG."""

import dataclasses
import json
from dataclasses import dataclass

from common.evaluation_policy import RAGAS_METRICS
from common.s4 import PIPELINE_RECEIPT_PREFIX, PIPELINE_RECEIPT_PREFIX_ENV
from common.telecom_gate import DEFAULT_DEMO_MIN_CORRECT
from kfp import dsl
from kfp.kubernetes import (
    add_toleration,
    set_image_pull_policy,
    set_timeout,
    use_config_map_as_volume,
    use_field_path_as_env,
    use_secret_as_env,
)

PIPELINE_NAME = "noka-fine-tuning"
# Client.get_pipeline_id filters on display_name, not the CR name —
# trigger.py and compile.py must agree on this single source.
PIPELINE_DISPLAY_NAME = "NOKA fine-tuning chain"

RUN_ID_ENV = "NOKA_PIPELINE_RUN_ID"
RUN_ID_FIELD = "metadata.labels['pipeline/runid']"
RUN_ID = f"$({RUN_ID_ENV})"


def apply_executor_tolerations(task: dsl.PipelineTask, tolerations: list[dict] | None) -> None:
    """Add the deployment's executor tolerations to a KFP executor pod.

    Chart value ``pipelines.executorTolerations`` (default empty). dev02
    sets it to its ``g6e-gpu`` NoSchedule taint — the shared CPU pool is
    saturated, so the tiny GPU-free executors (<=2 CPU) would stay Pending
    until a general-pool slot frees up. The default stays empty so the
    public quickstart manifest is not coupled to one cluster's taints."""
    for toleration in tolerations or []:
        add_toleration(task, **toleration)


# Secrets/ConfigMaps the chart renders that the steps mount.
S4_CREDENTIALS_SECRET = "s4-credentials"
MLFLOW_CA_CONFIG_MAP = "noka-pipeline-service-ca"
MLFLOW_CA_MOUNT_PATH = "/etc/mlflow-ca"


@dataclass(frozen=True)
class StepTimeouts:
    """Step wall-clock caps in seconds: each step pod carries its cap as
    ``activeDeadlineSeconds``, enforced by the kubelet — a wedged step's
    pod is killed and the step fails instead of running forever. On the
    train leg the killed pod is the ``launch-trainjob`` launcher: the
    TrainJob it applied keeps running past the cap (bootstrap/trainjob.py
    design), so the train cap bounds the wait, not the workload. Only
    the sdg default mirrors a chart Job deadline (4h, incl. the teacher
    wait); the chart TrainJob sets no deadline of its own and the eval
    Job's is 10800s, so training/evals are pipeline-only caps.
    Per-deployment overrides come from the ``pipelines.timeouts`` chart
    values via compile.py."""

    sdg: int = 14400
    train: int = 43200
    # 6h (2026-12-12): a degraded-maas score leg — 1h45 main sweep plus two
    # ~1.5h answer_relevancy retry rounds — died at exactly the old 4h cap.
    # Keep chart values.yaml `pipelines.timeouts.evalsSeconds` in sync.
    evals: int = 21600
    endpoints: int = 7200
    promote: int = 1800

    def __post_init__(self):
        # K8s rejects a non-positive activeDeadlineSeconds only at pod
        # admission. Iterating dataclasses.fields keeps the check
        # covering every field — a hardcoded name list would silently
        # lose a future field's positivity check.
        for field in dataclasses.fields(self):
            value = getattr(self, field.name)
            if value <= 0:
                raise ValueError(
                    f"StepTimeouts.{field.name} must be a positive number of seconds, got {value}"
                )


# S4 client literals (the chart's noka.s4Env shape).
S4_ENDPOINT = "http://s4:7480"
S4_SECURE = "false"
# Helm substitutes the mode into the eval endpoint CLI argument at render time.
KSERVE_DEPLOYMENT_MODE_ARG = "--kserve-deployment-mode=NOKA_KSERVE_DEPLOYMENT_MODE"


@dataclass(frozen=True)
class PipelineImages:
    """Container images, resolved from chart values at compile time."""

    bootstrap: str
    evals: str
    bff: str
    trainer: str
    vllm: str


@dataclass(frozen=True)
class PipelineConfig:
    """Compile-time configuration baked into the pipeline manifest.

    Single source of truth is chart/values.yaml — compile.py builds this
    from the rendered values, so a value change is one edit plus
    ``make pipelines-compile``. ``vllm_args``/``vllm_resources``/
    ``gpu_tolerations`` describe serving the BASE model's checkpoint and
    follow the chart's per-model values convention (a non-gpt-oss base
    model brings its own args — ``--tool-call-parser openai`` is
    gpt-oss-only). ``hf_token_secret`` names the mounted HF token Secret
    configured for pipeline downloads, if any.
    ``name`` and ``step_timeouts`` carry the chart's ``pipelines.*`` values.
    """

    images: PipelineImages
    base_model: str
    bucket: str
    train_data_s3_key: str
    teacher_url: str
    teacher_model: str
    sdg_wait_seconds: str
    mlflow_tracking_uri: str
    mlflow_workspace: str
    mlflow_experiment: str
    eval_hub_url: str = ""
    eval_hub_namespace: str = ""
    eval_hub_provider_id: str = ""
    gate_mode: str = "enforce"
    demo_min_correct: int = DEFAULT_DEMO_MIN_CORRECT
    gate_experiment: str = "noka-candidate-gate"
    teacher_key_secret: str = ""
    embedding_model: str = ""
    sdg_max_completions: int = 0
    teacher_context_tokens: int = 0
    teacher_token_budget: int = 0
    compact_teacher: bool = False
    # Write the QA/key-facts/extractive-summary rows as serving-shaped tool
    # conversations (SDG_TOOL_CONVERSATIONS env on the job).
    tool_conversations: bool = True
    compact_teacher_options: dict[str, str] = dataclasses.field(default_factory=dict)
    extended_sdg_options: dict[str, str] = dataclasses.field(default_factory=dict)
    ragas_judge_url: str = ""
    ragas_judge_model: str = ""
    checkpoint_s3_prefix: str = "checkpoints"
    trainer_resources: dict | None = None
    vllm_args: list[str] | None = None
    vllm_resources: dict | None = None
    gpu_tolerations: list[dict] | None = None
    # Extra tolerations for the lightweight KFP executor pods
    # (chart pipelines.executorTolerations, default empty — a
    # cluster-specific scheduling escape hatch, not a default behavior).
    executor_tolerations: list[dict] | None = None
    endpoints_wait_seconds: float = 1800.0
    hf_token_secret: str | None = None
    # Chart value pipelines.pipelineName (the constant is the packaged default).
    name: str = PIPELINE_NAME
    step_timeouts: StepTimeouts = StepTimeouts()
    base_revision: str = ""
    parent_checkpoint: str = ""
    reuse_checkpoint_run_id: str = ""
    judge_revision: str = ""
    judge_key_secret: str = ""
    ragas_max_workers: int = 2
    # ResponseRelevancy question generations per answer (RAGAS strictness,
    # default 3). See score.py for why a capacity-limited judge gateway may
    # need 1.
    ragas_strictness: int = 3
    # Minimum share of answerable fixtures each RAGAS metric must have
    # scored for the gate to accept it (1.0 = full evidence, the default).
    # A lower value is an explicit per-deployment acceptance of partial
    # evidence against a capacity-limited judge.
    ragas_min_coverage: float = 1.0
    # RAGAS metrics this deployment scores and the gate accepts evidence
    # for (default = every supported metric). Dropping one is an explicit
    # per-deployment acceptance that the judge endpoint cannot produce it
    # (2026-12-13: the shared judge gateway's ~120s generation cut makes
    # answer_relevancy unattainable at any strictness).
    ragas_metrics: tuple[str, ...] = RAGAS_METRICS
    eval_quality_profile: str = "strict"
    embedding_url: str = ""
    embedding_revision: str = ""
    embedding_key_secret: str = ""
    mcq_revision: str = ""
    eval_node_selector: dict | None = None
    candidate_resources: dict | None = None
    rag_profile: dict | None = None
    vector_store_name: str = "noc-corpus"
    eval_resources: dict | None = None
    registry_required: bool = True
    reuse_checkpoint_in_place: bool = False
    # Prior KFP run whose three collected comparison legs are reused
    # verbatim instead of re-served on GPU (score/gate-only retry cycles).
    # Empty means collect fresh.
    reuse_collections_run_id: str = ""
    # Chart value pipelines.artifactBasePath — S4 prefix root under which
    # KFP stores per-run step artifacts (`<base>/<pipeline>/<run-id>/`).
    artifact_base_path: str = "pipelines"

    def checkpoint_s3_uri(self) -> str:
        """Raw S4 prefix the TrainJob uploads to (bootstrap's sanitized
        base-model layout), with the run id left as a launcher
        placeholder — substituted in args at runtime."""
        sanitized_base = self.base_model.replace("/", "_")
        # In-place reuse evaluates the reused checkpoint where it already
        # lives: no per-attempt 12.84 GiB copy, no S4 headroom spent.
        source = (
            self.reuse_checkpoint_run_id
            if self.reuse_checkpoint_run_id and self.reuse_checkpoint_in_place
            else RUN_ID
        )
        return f"s3://{self.bucket}/{self.checkpoint_s3_prefix}/{sanitized_base}/pipeline-{source}"


def _s4_env(task: dsl.PipelineTask, bucket: str) -> None:
    """S4 client env: literals + the shared s4-credentials Secret."""
    task.set_env_variable("S4_ENDPOINT", S4_ENDPOINT)
    task.set_env_variable("S4_SECURE", S4_SECURE)
    task.set_env_variable("S4_BUCKET", bucket)
    use_secret_as_env(
        task,
        secret_name=S4_CREDENTIALS_SECRET,
        secret_key_to_env={
            "AWS_ACCESS_KEY_ID": "S4_ACCESS_KEY",
            "AWS_SECRET_ACCESS_KEY": "S4_SECRET_KEY",
        },
    )


def _mlflow_env(task: dsl.PipelineTask, config: PipelineConfig) -> None:
    """Platform-MLflow env + the service-serving CA ConfigMap volume."""
    task.set_env_variable("MLFLOW_TRACKING_URI", config.mlflow_tracking_uri)
    task.set_env_variable("MLFLOW_WORKSPACE", config.mlflow_workspace)
    task.set_env_variable("MLFLOW_EXPERIMENT", config.mlflow_experiment)
    # Per-connection CA (NOT SSL_CERT_FILE — see common/mlflow.py).
    task.set_env_variable("MLFLOW_CA_FILE", f"{MLFLOW_CA_MOUNT_PATH}/service-ca.crt")
    use_config_map_as_volume(
        task, config_map_name=MLFLOW_CA_CONFIG_MAP, mount_path=MLFLOW_CA_MOUNT_PATH
    )


def _hf_token(task: dsl.PipelineTask, config: PipelineConfig) -> None:
    """Mount the configured HF Secret for tasks that pull model or dataset files."""
    if config.hf_token_secret:
        use_secret_as_env(
            task,
            secret_name=config.hf_token_secret,
            secret_key_to_env={"HF_TOKEN": "HF_TOKEN"},
            optional=True,
        )


def build_fine_tuning_pipeline(config: PipelineConfig, *, train_only: bool = False):
    """Factory: the @dsl.pipeline for one compiled configuration.

    ContainerSpec images must be definition-time literals, so the
    component functions close over this call's config; the returned
    pipeline is compiled (compile.py) into the chart's checked-in
    Pipeline/PipelineVersion manifest.
    """
    from noka_pipeline.evaluation import (
        configure_task,
        evaluation_components,
        prepare_preflight,
        run_evaluation,
    )

    images = config.images
    generated_key = f"{config.train_data_s3_key.removesuffix('.jsonl')}-{RUN_ID}.jsonl"

    @dsl.container_component
    def sdg(dataset_s3_key: str, training_key: dsl.OutputPath(str)):
        return dsl.ContainerSpec(
            image=images.bootstrap,
            command=["python", "-m", "bootstrap", "run-sdg"],
            args=[
                "--reuse-key",
                dataset_s3_key,
                "--output-key-path",
                training_key,
                "--generated-key",
                generated_key,
            ],
        )

    @dsl.container_component
    def osft_train(
        training_key: str,
        wait_for_teacher_release: bool,
        epochs: int = 3,
        effective_batch_size: int = 32,
        learning_rate: str = "1.0e-4",
        unfreeze_rank_ratio: str = "0.25",
        max_seq_len: int = 3072,
        max_tokens_per_gpu: int = 3072,
    ):
        return dsl.ContainerSpec(
            image=images.bootstrap,
            command=["python", "-m", "bootstrap", "launch-trainjob"],
            args=[
                "--run-id",
                RUN_ID,
                "--trainer-image",
                images.trainer,
                "--base-model",
                config.base_model,
                "--base-revision",
                config.base_revision,
                "--resume-from-checkpoint",
                config.parent_checkpoint,
                "--wait-for-teacher-release",
                wait_for_teacher_release,
                "--timeout-seconds",
                str(config.step_timeouts.train),
                "--bucket",
                config.bucket,
                "--train-data-s3-key",
                training_key,
                "--checkpoint-s3-prefix",
                config.checkpoint_s3_prefix,
                "--unfreeze-rank-ratio",
                unfreeze_rank_ratio,
                "--epochs",
                epochs,
                "--effective-batch-size",
                effective_batch_size,
                "--learning-rate",
                learning_rate,
                "--max-seq-len",
                max_seq_len,
                "--max-tokens-per-gpu",
                max_tokens_per_gpu,
                "--resources-json",
                json.dumps(config.trainer_resources or {}),
                *(
                    ["--reuse-checkpoint-run-id", config.reuse_checkpoint_run_id]
                    if config.reuse_checkpoint_run_id
                    else []
                ),
                *(["--reuse-in-place"] if config.reuse_checkpoint_in_place else []),
            ],
        )

    @dsl.container_component
    def stage_candidate(checkpoint_uri: dsl.OutputPath(str), receipt: dsl.Output[dsl.Artifact]):
        return dsl.ContainerSpec(
            image=images.bootstrap,
            command=["python", "-m", "bootstrap", "eval-checkpoint", "resolve"],
            args=[
                "--uri",
                config.checkpoint_s3_uri(),
                "--run-id",
                RUN_ID,
                "--base-model",
                config.base_model,
                "--base-revision",
                config.base_revision,
                "--uri-output",
                checkpoint_uri,
                "--publish",
                "--output",
                receipt.path,
            ],
        )

    evaluation = evaluation_components(config)

    def launch_training(
        sdg_task,
        wait_for_teacher_release,
        epochs,
        effective_batch_size,
        learning_rate,
        unfreeze_rank_ratio,
        max_seq_len,
        max_tokens_per_gpu,
    ):
        # Stable dev tag is re-pushed on rebuilds; without Always a node
        # that cached the older build runs stale code.
        set_image_pull_policy(sdg_task, "Always")
        apply_executor_tolerations(sdg_task, config.executor_tolerations)
        sdg_task.set_env_variable("VLLM_API_BASE", config.teacher_url)
        sdg_task.set_env_variable("TEACHER_MODEL", config.teacher_model)
        if config.teacher_key_secret:
            use_secret_as_env(
                sdg_task,
                secret_name=config.teacher_key_secret,
                secret_key_to_env={"TEACHER_API_KEY": "TEACHER_API_KEY"},
            )
        sdg_task.set_env_variable("SDG_WAIT_SECONDS", config.sdg_wait_seconds)
        if config.teacher_context_tokens:
            sdg_task.set_env_variable(
                "SDG_TEACHER_CONTEXT_TOKENS", str(config.teacher_context_tokens)
            )
        if config.teacher_token_budget:
            sdg_task.set_env_variable("SDG_TEACHER_TOKEN_BUDGET", str(config.teacher_token_budget))
        if config.compact_teacher:
            sdg_task.set_env_variable("SDG_COMPACT_TEACHER", "true")
        # Shared teacher request options apply to both compact and extended SDG
        # classes, matching chart/templates/sdg.yaml.
        for name, value in config.compact_teacher_options.items():
            sdg_task.set_env_variable(name, value)
        # Use the same QA tool-conversation setting as the static chart Job.
        sdg_task.set_env_variable(
            "SDG_TOOL_CONVERSATIONS", "true" if config.tool_conversations else "false"
        )
        for name, value in config.extended_sdg_options.items():
            sdg_task.set_env_variable(name, value)
        if config.sdg_max_completions:
            sdg_task.set_env_variable(
                "SDG_MAX_COMPLETIONS_PER_PROMPT", str(config.sdg_max_completions)
            )
        _s4_env(sdg_task, config.bucket)
        use_field_path_as_env(sdg_task, RUN_ID_ENV, RUN_ID_FIELD)
        sdg_task.set_caching_options(False)
        set_timeout(sdg_task, config.step_timeouts.sdg)

        train_task = osft_train(
            training_key=sdg_task.outputs["training_key"],
            wait_for_teacher_release=wait_for_teacher_release,
            epochs=epochs,
            effective_batch_size=effective_batch_size,
            learning_rate=learning_rate,
            unfreeze_rank_ratio=unfreeze_rank_ratio,
            max_seq_len=max_seq_len,
            max_tokens_per_gpu=max_tokens_per_gpu,
        )
        train_task.set_caching_options(False)
        set_image_pull_policy(train_task, "Always")
        apply_executor_tolerations(train_task, config.executor_tolerations)
        set_timeout(train_task, config.step_timeouts.train)
        if config.reuse_checkpoint_run_id:
            _s4_env(train_task, config.bucket)

        use_field_path_as_env(train_task, RUN_ID_ENV, RUN_ID_FIELD)
        return train_task

    @dsl.pipeline(
        name=config.name,
        display_name=PIPELINE_DISPLAY_NAME,
        description="Generate or reuse training data, train OSFT and publish the checkpoint.",
    )
    def train_pipeline(
        dataset_s3_key: str = "",
        epochs: int = 3,
        effective_batch_size: int = 32,
        learning_rate: str = "1.0e-4",
        unfreeze_rank_ratio: str = "0.25",
        max_seq_len: int = 3072,
        max_tokens_per_gpu: int = 3072,
        wait_for_teacher_release: bool = False,
    ):
        teardown = evaluation.down(phase="trainer")
        configure_task(teardown, config.step_timeouts.endpoints, config.executor_tolerations)
        with dsl.ExitHandler(exit_task=teardown):
            sdg_task = sdg(dataset_s3_key=dataset_s3_key)
            train_task = launch_training(
                sdg_task,
                wait_for_teacher_release,
                epochs,
                effective_batch_size,
                learning_rate,
                unfreeze_rank_ratio,
                max_seq_len,
                max_tokens_per_gpu,
            )
            candidate = stage_candidate().after(train_task)
            configure_task(candidate, config.step_timeouts.endpoints, config.executor_tolerations)
            _s4_env(candidate, config.bucket)
            candidate.set_env_variable(PIPELINE_RECEIPT_PREFIX_ENV, PIPELINE_RECEIPT_PREFIX)

    if train_only:
        return train_pipeline

    @dsl.pipeline(
        name=config.name,
        display_name=PIPELINE_DISPLAY_NAME,
        description=(
            "SDG -> OSFT -> sequential base and candidate evaluation -> checkpoint admission"
        ),
    )
    def fine_tuning(
        dataset_s3_key: str = "",
        epochs: int = 3,
        effective_batch_size: int = 32,
        learning_rate: str = "1.0e-4",
        unfreeze_rank_ratio: str = "0.25",
        max_seq_len: int = 3072,
        max_tokens_per_gpu: int = 3072,
        evaluate_reused_dataset: bool = False,
        wait_for_teacher_release: bool = False,
        corpus_manifest_uri: str = "",
        corpus_manifest_sha256: str = "",
    ):
        teardown = evaluation.down(phase="all")
        configure_task(teardown, config.step_timeouts.endpoints, config.executor_tolerations)
        with dsl.ExitHandler(exit_task=teardown):
            preflight = evaluation.preflight(
                dataset_s3_key=dataset_s3_key,
                evaluate_reused_dataset=evaluate_reused_dataset,
                corpus_manifest_uri=corpus_manifest_uri,
                corpus_manifest_sha256=corpus_manifest_sha256,
            )
            prepare_preflight(preflight, config)
            sdg_task = sdg(dataset_s3_key=dataset_s3_key).after(preflight)
            train_task = launch_training(
                sdg_task,
                wait_for_teacher_release,
                epochs,
                effective_batch_size,
                learning_rate,
                unfreeze_rank_ratio,
                max_seq_len,
                max_tokens_per_gpu,
            )

            with dsl.If(preflight.outputs["evaluate"] == "true", name="evaluate-and-promote"):
                run_evaluation(evaluation, config, preflight.outputs["inputs"], train_task)

    return fine_tuning
