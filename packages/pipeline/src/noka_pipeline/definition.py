"""Compile the NOKA fine-tuning and three-way candidate evaluation DAG."""

import dataclasses
import json
from dataclasses import dataclass

from kfp import dsl
from kfp.kubernetes import (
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
    evals: int = 14400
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
    teacher_key_secret: str = ""
    embedding_model: str = ""
    sdg_max_completions: int = 0
    teacher_context_tokens: int = 0
    teacher_token_budget: int = 0
    compact_teacher: bool = False
    compact_teacher_options: dict[str, str] = dataclasses.field(default_factory=dict)
    ragas_judge_url: str = ""
    ragas_judge_model: str = ""
    checkpoint_s3_prefix: str = "checkpoints"
    trainer_resources: dict | None = None
    vllm_args: list[str] | None = None
    vllm_resources: dict | None = None
    gpu_tolerations: list[dict] | None = None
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

    def checkpoint_s3_uri(self) -> str:
        """Raw S4 prefix the TrainJob uploads to (bootstrap's sanitized
        base-model layout), with the run id left as a launcher
        placeholder — substituted in args at runtime."""
        sanitized_base = self.base_model.replace("/", "_")
        return f"s3://{self.bucket}/{self.checkpoint_s3_prefix}/{sanitized_base}/pipeline-{RUN_ID}"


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


def build_fine_tuning_pipeline(config: PipelineConfig):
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
                "--resources-json",
                json.dumps(config.trainer_resources or {}),
                *(
                    ["--reuse-checkpoint-run-id", config.reuse_checkpoint_run_id]
                    if config.reuse_checkpoint_run_id
                    else []
                ),
            ],
        )

    evaluation = evaluation_components(config)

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
        evaluate_reused_dataset: bool = False,
        wait_for_teacher_release: bool = False,
        corpus_manifest_uri: str = "",
        corpus_manifest_sha256: str = "",
    ):
        teardown = evaluation.down(phase="all")
        configure_task(teardown, config.step_timeouts.endpoints)
        with dsl.ExitHandler(exit_task=teardown):
            preflight = evaluation.preflight(
                dataset_s3_key=dataset_s3_key,
                evaluate_reused_dataset=evaluate_reused_dataset,
                corpus_manifest_uri=corpus_manifest_uri,
                corpus_manifest_sha256=corpus_manifest_sha256,
            )
            prepare_preflight(preflight, config)
            sdg_task = sdg(dataset_s3_key=dataset_s3_key).after(preflight)
            # Stable dev tag is re-pushed on rebuilds; without Always a node
            # that cached the older build runs stale code.
            set_image_pull_policy(sdg_task, "Always")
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
                sdg_task.set_env_variable(
                    "SDG_TEACHER_TOKEN_BUDGET", str(config.teacher_token_budget)
                )
            if config.compact_teacher:
                sdg_task.set_env_variable("SDG_COMPACT_TEACHER", "true")
                for name, value in config.compact_teacher_options.items():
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
            )
            train_task.set_caching_options(False)
            set_image_pull_policy(train_task, "Always")
            set_timeout(train_task, config.step_timeouts.train)
            train_task.after(sdg_task)
            if config.reuse_checkpoint_run_id:
                _s4_env(train_task, config.bucket)

            with dsl.If(preflight.outputs["evaluate"] == "true", name="evaluate-and-promote"):
                run_evaluation(evaluation, config, preflight.outputs["inputs"], train_task)

        use_field_path_as_env(train_task, RUN_ID_ENV, RUN_ID_FIELD)

    return fine_tuning
