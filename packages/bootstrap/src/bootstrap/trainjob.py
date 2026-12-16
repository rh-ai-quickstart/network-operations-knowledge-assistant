"""Launch and wait for the pipeline's per-run OSFT TrainJob.

The chart's static TrainJob (templates/osft-trainjob.yaml) cannot be
updated in place (its spec is immutable — retraining on the chart path
means deleting it and letting the chart recreate it), so the
fine-tuning pipeline applies its own per-run TrainJob
(``osft-train-<runId>``) instead of touching it: the manifest built
here mirrors that template field-for-field, and the TrainingRuntime it
references (``osft-trainer``) is chart-owned and shared by both paths.

The launcher applies the TrainJob and then polls its status conditions
until the Training Operator reports Succeeded or Failed (the wall-clock
cap keeps a wedged run from blocking the pipeline forever). A failed
TrainJob fails the step — the pipeline's eval and promotion steps never
run on a checkpoint that was not fully produced.
"""

import argparse
import json
import logging
import sys
import time
from uuid import UUID

from botocore.exceptions import BotoCoreError, ClientError
from common.k8s import K8sClient, K8sError
from common.s4 import S4Settings, s4_client

from bootstrap.checkpoint_reuse import reuse_checkpoint
from bootstrap.model_sync import ModelSyncError

logger = logging.getLogger(__name__)

TRAINING_RUNTIME_NAME = "osft-trainer"
# Training Operator JobCondition types; dev02's Trainer reports
# "Complete", not "Succeeded".
SUCCESS_CONDITIONS = ("Complete", "Succeeded")
TERMINAL_CONDITIONS = (*SUCCESS_CONDITIONS, "Failed")
DEFAULT_POLL_INTERVAL_SECONDS = 30.0


class TrainJobError(Exception):
    """TrainJob launch or wait failed."""


def build_trainjob_manifest(
    run_id: str,
    trainer_image: str,
    base_model: str,
    bucket: str,
    train_data_s3_key: str,
    checkpoint_s3_prefix: str,
    unfreeze_rank_ratio: str,
    epochs: int,
    effective_batch_size: int,
    learning_rate: str,
    max_seq_len: int | None = None,
    max_tokens_per_gpu: int | None = None,
    resume_from_checkpoint: str = "",
    resources: dict | None = None,
    base_revision: str = "",
) -> dict:
    """Per-run TrainJob manifest, mirroring templates/osft-trainjob.yaml.

    The checkpoint name is derived from the run id (``pipeline-<runId>``)
    so every run uploads under a fresh raw S4 prefix — the trainer refuses
    a reused name before any GPU time is spent. The trainer references
    the same s4-credentials and optional hf-token Secrets as the chart path.
    """
    checkpoint_name = f"pipeline-{run_id}"
    return {
        "apiVersion": "trainer.kubeflow.org/v1alpha1",
        "kind": "TrainJob",
        "metadata": {
            "name": f"osft-train-{run_id}",
            "labels": {"app": "osft-train", "noka-pipeline-run": run_id},
        },
        "spec": {
            "runtimeRef": {"kind": "TrainingRuntime", "name": TRAINING_RUNTIME_NAME},
            "trainer": {
                "image": trainer_image,
                "command": ["python", "-m", "noka_osft.train"],
                "args": [
                    f"--base-model={base_model}",
                    *([f"--base-revision={base_revision}"] if base_revision else []),
                    f"--train-data-path=s3://{bucket}/{train_data_s3_key}",
                    "--output-dir=/scratch/output/model",
                    f"--unfreeze-rank-ratio={unfreeze_rank_ratio}",
                    f"--epochs={epochs}",
                    f"--effective-batch-size={effective_batch_size}",
                    f"--learning-rate={learning_rate}",
                    # Omitted flags fall back to the trainer's built-in limit.
                    *([f"--max-seq-len={max_seq_len}"] if max_seq_len else []),
                    *([f"--max-tokens-per-gpu={max_tokens_per_gpu}"] if max_tokens_per_gpu else []),
                    f"--resume-from-checkpoint={resume_from_checkpoint}",
                    # Without this flag an unset S4 env would exit 0 with
                    # the checkpoint lost to the emptyDir pod.
                    "--upload-required",
                ],
                "resourcesPerNode": resources or {},
                "env": [
                    {"name": "HOME", "value": "/tmp"},
                    {"name": "CHECKPOINT_NAME", "value": checkpoint_name},
                    {"name": "CHECKPOINT_S3_PREFIX", "value": checkpoint_s3_prefix},
                    # hf-xet's chunk cache would double-count the snapshot
                    # against the scratch emptyDir's sizeLimit budget.
                    {"name": "HF_HUB_DISABLE_XET", "value": "1"},
                    {
                        "name": "HF_TOKEN",
                        "valueFrom": {
                            "secretKeyRef": {
                                "name": "hf-token",
                                "key": "HF_TOKEN",
                                "optional": True,
                            }
                        },
                    },
                    {"name": "S4_ENDPOINT", "value": "http://s4:7480"},
                    {"name": "S4_SECURE", "value": "false"},
                    {"name": "S4_BUCKET", "value": bucket},
                    {
                        "name": "S4_ACCESS_KEY",
                        "valueFrom": {
                            "secretKeyRef": {
                                "name": "s4-credentials",
                                "key": "AWS_ACCESS_KEY_ID",
                            }
                        },
                    },
                    {
                        "name": "S4_SECRET_KEY",
                        "valueFrom": {
                            "secretKeyRef": {
                                "name": "s4-credentials",
                                "key": "AWS_SECRET_ACCESS_KEY",
                            }
                        },
                    },
                ],
            },
        },
    }


def terminal_condition(trainjob: dict) -> tuple[str, str] | None:
    """(type, status) of the first true terminal JobCondition, or None.

    Conditions carry a reason string in ``message``; only the Succeeded /
    Failed types with status True end the wait.
    """
    for condition in (trainjob.get("status") or {}).get("conditions") or []:
        if condition.get("type") in TERMINAL_CONDITIONS and condition.get("status") == "True":
            return condition["type"], condition["status"]
    return None


def clean_up_active_trainjob(client: K8sClient, run_id: str) -> None:
    name = f"osft-train-{run_id}"
    trainjob = client.get("TrainJob", name)
    if trainjob is None or terminal_condition(trainjob):
        return
    if trainjob.get("metadata", {}).get("labels", {}).get("noka-pipeline-run") == run_id:
        client.delete("TrainJob", name)
        logger.info("deleted unfinished TrainJob %s", name)


def launch_trainjob(
    client: K8sClient,
    manifest: dict,
    timeout_seconds: float,
    poll_interval_seconds: float = DEFAULT_POLL_INTERVAL_SECONDS,
    clock=time.monotonic,
    sleep=time.sleep,
) -> dict:
    """Apply the TrainJob and block until it reaches a terminal condition.

    Returns the final TrainJob object. Raises ``TrainJobError`` on
    timeout or a Failed condition.
    """
    name = manifest["metadata"]["name"]
    client.apply(manifest)
    logger.info("TrainJob %s applied; waiting for completion", name)
    deadline = clock() + timeout_seconds
    while True:
        trainjob = client.get("TrainJob", name)
        if trainjob is None:
            raise TrainJobError(f"TrainJob {name} disappeared after apply")
        condition = terminal_condition(trainjob)
        if condition is not None:
            condition_type, status = condition
            if condition_type in SUCCESS_CONDITIONS:
                logger.info("TrainJob %s succeeded", name)
                return trainjob
            raise TrainJobError(f"TrainJob {name} terminal condition: {condition_type}={status}")
        if clock() >= deadline:
            raise TrainJobError(
                f"TrainJob {name} not terminal after {timeout_seconds:.0f}s; "
                "leaving it running — delete it (oc delete trainjob "
                f"{name}) before re-running with the same run id"
            )
        sleep(poll_interval_seconds)


def wait_for_teacher_release(
    client: K8sClient, run_id: str, training_key: str, timeout_seconds: float
) -> None:
    name = f"noka-teacher-released-{UUID(run_id).hex}"
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        acknowledgment = client.get("ConfigMap", name)
        if acknowledgment:
            values = acknowledgment.get("data") or {}
            if (values.get("run_id"), values.get("training_key")) != (run_id, training_key):
                raise TrainJobError(f"teacher release acknowledgment mismatch: {name}")
            return
        time.sleep(min(DEFAULT_POLL_INTERVAL_SECONDS, max(0, deadline - time.monotonic())))
    raise TrainJobError(f"timed out waiting for teacher release acknowledgment {name}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="launch-trainjob", description="Apply and wait for the pipeline's OSFT TrainJob"
    )
    parser.add_argument("--run-id", required=True, help="pipeline run id (names the TrainJob)")
    parser.add_argument("--trainer-image", required=True, help="noka-osft-trainer image reference")
    parser.add_argument("--base-model", required=True, help="model being fine-tuned (HF id)")
    parser.add_argument("--base-revision", default="")
    parser.add_argument(
        "--wait-for-teacher-release", default="false", type=str.lower, choices=("true", "false")
    )
    parser.add_argument("--bucket", required=True, help="S4 bucket for data and checkpoint")
    parser.add_argument("--train-data-s3-key", required=True, help="SDG output key in the bucket")
    parser.add_argument(
        "--checkpoint-s3-prefix", default="checkpoints", help="raw checkpoint prefix"
    )
    parser.add_argument("--unfreeze-rank-ratio", default="0.25")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--effective-batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", default="1.0e-4")
    parser.add_argument(
        "--max-seq-len",
        type=int,
        default=None,
        help="sample encoding limit (omit for the trainer's built-in default)",
    )
    parser.add_argument(
        "--max-tokens-per-gpu",
        type=int,
        default=None,
        help="packed forward budget per GPU (omit for the trainer's built-in default)",
    )
    parser.add_argument(
        "--resume-from-checkpoint",
        default="",
        help="s3:// URI of a previously uploaded checkpoint to continue from",
    )
    parser.add_argument("--reuse-checkpoint-run-id", default="")
    parser.add_argument(
        "--reuse-in-place",
        action="store_true",
        help="evaluate the reused checkpoint at its existing S4 prefix (no copy)",
    )
    parser.add_argument(
        "--resources-json",
        default="{}",
        help="trainer resourcesPerNode as JSON (requests/limits)",
    )
    parser.add_argument(
        "--timeout-seconds",
        type=float,
        default=43200.0,
        help="wall-clock cap for the training wait (12h default)",
    )
    args = parser.parse_args(argv)

    try:
        if args.reuse_checkpoint_run_id:
            uri = reuse_checkpoint(s4_client(S4Settings.from_env()), args)
            print(f"checkpoint reused from {args.reuse_checkpoint_run_id}: {uri}")
            return 0
        resources = json.loads(args.resources_json)
        manifest = build_trainjob_manifest(
            run_id=args.run_id,
            trainer_image=args.trainer_image,
            base_model=args.base_model,
            bucket=args.bucket,
            train_data_s3_key=args.train_data_s3_key,
            checkpoint_s3_prefix=args.checkpoint_s3_prefix,
            unfreeze_rank_ratio=args.unfreeze_rank_ratio,
            epochs=args.epochs,
            effective_batch_size=args.effective_batch_size,
            learning_rate=args.learning_rate,
            max_seq_len=args.max_seq_len,
            max_tokens_per_gpu=args.max_tokens_per_gpu,
            resume_from_checkpoint=args.resume_from_checkpoint,
            resources=resources,
            base_revision=args.base_revision,
        )
        client = K8sClient()
        started = time.monotonic()
        if args.wait_for_teacher_release == "true":
            wait_for_teacher_release(
                client, args.run_id, args.train_data_s3_key, args.timeout_seconds
            )
        remaining = args.timeout_seconds - (time.monotonic() - started)
        if remaining <= 0:
            raise TrainJobError("training deadline expired before TrainJob launch")
        launch_trainjob(client, manifest, remaining)
    except (
        BotoCoreError,
        ClientError,
        K8sError,
        TrainJobError,
        ModelSyncError,
        ValueError,
        KeyError,
    ) as error:
        print(f"train step failed: {error}", file=sys.stderr)
        return 1
    checkpoint_name = f"pipeline-{args.run_id}"
    print(
        f"checkpoint uploaded: s3://{args.bucket}/{args.checkpoint_s3_prefix}/"
        f"{args.base_model.replace('/', '_')}/{checkpoint_name}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
