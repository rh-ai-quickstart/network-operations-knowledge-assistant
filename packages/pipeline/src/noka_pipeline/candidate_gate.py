"""Build the standalone Eval Hub evaluation and promotion pipeline."""

import json

from common.s4 import PIPELINE_RECEIPT_PREFIX, PIPELINE_RECEIPT_PREFIX_ENV
from kfp import dsl

from noka_pipeline.definition import RUN_ID, PipelineConfig, _mlflow_env, _s4_env
from noka_pipeline.evaluation import (
    _bring_up,
    configure_eval,
    configure_task,
    evaluation_components,
)

GATE_NAME = "noka-candidate-gate"
GATE_DISPLAY_NAME = "NOKA candidate gate"
CACHE_MISS = "miss"
JOB_EXIT_GRACE_SECONDS = 30


def _job_args(config: PipelineConfig) -> list[str]:
    return [
        "--url",
        config.eval_hub_url,
        "--tenant",
        config.eval_hub_namespace,
    ]


def build_candidate_gate(config: PipelineConfig, namespace: str):
    endpoints = evaluation_components(config)
    bootstrap_image = config.images.bootstrap
    evals_image = config.images.evals

    def resolve_spec(checkpoint_uri, inputs, candidate, corpus_args=()):
        return dsl.ContainerSpec(
            image=bootstrap_image,
            command=["python", "-m", "bootstrap", "eval-checkpoint", "resolve"],
            args=[
                "--uri",
                checkpoint_uri,
                "--run-id",
                RUN_ID,
                "--base-model",
                config.base_model,
                "--base-revision",
                config.base_revision,
                *corpus_args,
                "--inputs-output",
                inputs.path,
                "--output",
                candidate.path,
            ],
        )

    @dsl.container_component
    def resolve_candidate(
        checkpoint_uri: str,
        corpus_manifest_uri: str,
        corpus_manifest_sha256: str,
        inputs: dsl.Output[dsl.Artifact],
        candidate: dsl.Output[dsl.Artifact],
    ):
        return resolve_spec(
            checkpoint_uri,
            inputs,
            candidate,
            (
                "--require-corpus-manifest",
                "--corpus-manifest-uri",
                corpus_manifest_uri,
                "--corpus-manifest-sha256",
                corpus_manifest_sha256,
            ),
        )

    @dsl.container_component
    def resolve_report_candidate(
        checkpoint_uri: str,
        inputs: dsl.Output[dsl.Artifact],
        candidate: dsl.Output[dsl.Artifact],
    ):
        return resolve_spec(checkpoint_uri, inputs, candidate)

    def eval_spec(endpoint_record, score, cache_args=()):
        return dsl.ContainerSpec(
            image=evals_image,
            command=["python", "-m", "evals.evalhub_jobs"],
            args=[
                *_job_args(config),
                "evaluate",
                "--provider-id",
                config.eval_hub_provider_id,
                "--serving-namespace",
                namespace,
                *(["--experiment", config.gate_experiment] if config.mlflow_tracking_uri else []),
                "--endpoints",
                endpoint_record.path,
                "--timeout",
                str(max(1, config.step_timeouts.evals - JOB_EXIT_GRACE_SECONDS)),
                *cache_args,
                "--output",
                score,
            ],
        )

    @dsl.container_component
    def eval_hub_job(
        endpoint_record: dsl.Input[dsl.Artifact],
        score: dsl.OutputPath(str),
    ):
        return eval_spec(endpoint_record, score)

    @dsl.container_component
    def eval_hub_base_job(
        endpoint_record: dsl.Input[dsl.Artifact],
        score: dsl.OutputPath(str),
        base_cache_key: str,
    ):
        return eval_spec(endpoint_record, score, ("--base-cache-key", base_cache_key))

    @dsl.container_component
    def base_cache(
        candidate: dsl.Input[dsl.Artifact],
        cached_key: dsl.OutputPath(str),
        cached_score: dsl.OutputPath(str),
    ):
        return dsl.ContainerSpec(
            image=evals_image,
            command=["python", "-m", "evals.evalhub_jobs"],
            args=[
                *_job_args(config),
                "base-cache",
                "--provider-id",
                config.eval_hub_provider_id,
                "--candidate",
                candidate.path,
                "--serving-runtime",
                json.dumps({"image": config.images.vllm, "args": config.vllm_args or []}),
                "--key-output",
                cached_key,
                "--score-output",
                cached_score,
            ],
        )

    def publish_spec(candidate, gate, mode, *scores, report_args=()):
        return dsl.ContainerSpec(
            image=evals_image,
            command=["python", "-m", "evals.telecom_gate"],
            args=[
                "--candidate",
                candidate.path,
                "--mode",
                mode,
                *(argument for score in scores for argument in ("--evidence-json", score)),
                *report_args,
                "--output",
                gate.path,
            ],
        )

    @dsl.container_component
    def publish_report(
        candidate: dsl.Input[dsl.Artifact],
        osft: str,
        mode: str,
        gate: dsl.Output[dsl.Artifact],
    ):
        return publish_spec(
            candidate,
            gate,
            mode,
            osft,
            report_args=("--demo-min-correct", str(config.demo_min_correct)),
        )

    @dsl.container_component
    def publish_gate(
        candidate: dsl.Input[dsl.Artifact],
        osft: str,
        rag: str,
        base: str,
        mode: str,
        gate: dsl.Output[dsl.Artifact],
    ):
        return publish_spec(candidate, gate, mode, osft, rag, base)

    @dsl.container_component
    def promote_candidate(
        checkpoint_uri: str,
        candidate: dsl.Input[dsl.Artifact],
        gate: dsl.Input[dsl.Artifact],
        promotion: dsl.Output[dsl.Artifact],
    ):
        return dsl.ContainerSpec(
            image=bootstrap_image,
            command=["python", "-m", "bootstrap", "promote-checkpoint"],
            args=[
                "--require-eval-hub",
                "--run-id",
                RUN_ID,
                "--checkpoint-s3-uri",
                checkpoint_uri,
                "--candidate",
                candidate.path,
                "--gate-report",
                gate.path,
                "--base-model",
                config.base_model,
                "--promotion-output",
                promotion.path,
                *(["--registry-required"] if config.registry_required else []),
            ],
        )

    def submit(endpoint_record, base_cache_key=None):
        if base_cache_key is None:
            job = eval_hub_job(endpoint_record=endpoint_record)
        else:
            job = eval_hub_base_job(endpoint_record=endpoint_record, base_cache_key=base_cache_key)
            _s4_env(job, config.bucket)
        configure_task(job, config.step_timeouts.evals, config.executor_tolerations)
        configure_eval(job, config)
        if config.mlflow_tracking_uri:
            _mlflow_env(job, config)
        return job

    def publish(candidate, osft, **kwargs):
        component = publish_gate if kwargs else publish_report
        task = component(
            candidate=candidate, osft=osft.outputs["score"], mode=config.gate_mode, **kwargs
        )
        configure_task(task, config.step_timeouts.endpoints, config.executor_tolerations)
        _s4_env(task, config.bucket)
        task.set_env_variable(PIPELINE_RECEIPT_PREFIX_ENV, PIPELINE_RECEIPT_PREFIX)
        return task

    def enforce(resolution, predictor, osft):
        candidate = resolution.outputs["candidate"]
        inputs = resolution.outputs["inputs"]
        rag = endpoints.rag_up(
            inputs=inputs, candidate=candidate, predictor_endpoints=predictor.outputs["endpoints"]
        ).after(osft)
        _bring_up(rag, config, "Serve and seed OSFT+RAG")
        rag_job = submit(rag.outputs["endpoints"])
        released = endpoints.down(phase="candidate").after(rag_job)
        configure_task(released, config.step_timeouts.endpoints, config.executor_tolerations)
        cache = base_cache(candidate=candidate).after(released)
        configure_task(cache, config.step_timeouts.endpoints, config.executor_tolerations)
        _s4_env(cache, config.bucket)
        with dsl.If(cache.outputs["cached_score"] == CACHE_MISS):
            base = endpoints.predictor_up(phase="base", inputs=inputs, candidate=candidate)
            _bring_up(base, config, "Serve base")
            measured = submit(base.outputs["endpoints"], base_cache_key=cache.outputs["cached_key"])
            base_released = endpoints.down(phase="base").after(measured)
            configure_task(
                base_released, config.step_timeouts.endpoints, config.executor_tolerations
            )
            measured_report = publish(
                candidate,
                osft,
                rag=rag_job.outputs["score"],
                base=measured.outputs["score"],
            ).after(base_released)
        with dsl.Else():
            cached_report = publish(
                candidate,
                osft,
                rag=rag_job.outputs["score"],
                base=cache.outputs["cached_score"],
            )

        return dsl.OneOf(measured_report.outputs["gate"], cached_report.outputs["gate"])

    @dsl.pipeline(name=GATE_NAME, display_name=GATE_DISPLAY_NAME)
    def candidate_gate(
        checkpoint_uri: str,
        corpus_manifest_uri: str = "",
        corpus_manifest_sha256: str = "",
    ):
        teardown = endpoints.down(phase="all")
        configure_task(teardown, config.step_timeouts.endpoints, config.executor_tolerations)
        with dsl.ExitHandler(exit_task=teardown):
            if config.gate_mode == "report":
                resolution = resolve_report_candidate(checkpoint_uri=checkpoint_uri)
            else:
                resolution = resolve_candidate(
                    checkpoint_uri=checkpoint_uri,
                    corpus_manifest_uri=corpus_manifest_uri,
                    corpus_manifest_sha256=corpus_manifest_sha256,
                )
            configure_task(resolution, config.step_timeouts.endpoints, config.executor_tolerations)
            _s4_env(resolution, config.bucket)
            candidate = resolution.outputs["candidate"]
            predictor = endpoints.predictor_up(
                phase="candidate", inputs=resolution.outputs["inputs"], candidate=candidate
            )
            _bring_up(predictor, config, "Serve OSFT")
            osft = submit(predictor.outputs["endpoints"])
            if config.gate_mode == "report":
                publish(candidate, osft)
            else:
                gate = enforce(resolution, predictor, osft)
                promotion = promote_candidate(
                    checkpoint_uri=checkpoint_uri, candidate=candidate, gate=gate
                )
                configure_task(promotion, config.step_timeouts.promote, config.executor_tolerations)
                _s4_env(promotion, config.bucket)
                promotion.set_env_variable(PIPELINE_RECEIPT_PREFIX_ENV, PIPELINE_RECEIPT_PREFIX)
                if config.registry_required:
                    _mlflow_env(promotion, config)

    return candidate_gate
