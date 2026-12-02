"""Per-run eval endpoints for the fine-tuning pipeline (APPENG-7105).

The promotion gate must score the TUNED checkpoint, not the deployed base
model — so before the eval legs run, the pipeline stands up a per-run
serving path for the checkpoint the TrainJob just produced, and tears it
down after:

- ``noka-eval-llm-<runId>`` — KServe InferenceService (RawDeployment, no
  Knative) whose initContainer fetches the checkpoint from the raw S4
  prefix (``bootstrap fetch-checkpoint``) into a shared emptyDir and
  whose vLLM container serves it. Same serving technology as the chart's
  llm-service path.
- ``noka-tuned-llm`` — FIXED-name bridge Service selecting the
  InferenceService predictor pods. The shared OGX run-config carries a
  second, inert ``remote::vllm`` provider (``noka-llm-tuned``) pointing
  at this name, so the per-run BFF only has to set
  ``OGX_MODEL=noka-llm-tuned/<id>``: retrieval stays in the shared OGX
  (against the real corpus vector store — a per-run OGX would have an
  empty store registry), generation routes to the tuned checkpoint. The
  fixed name means one fine-tuning eval at a time — the TrainJob already
  serializes runs on GPU capacity.
- ``noka-eval-bff-<runId>`` — BFF Deployment + Service pointed at the
  tuned provider, so the RAGAS leg measures the tuned model's RAG
  answers, not the deployed base model's.

``up`` applies the objects and waits for readiness; ``down`` deletes
them (tolerating already-gone). The eval legs and the judge (base
endpoint) are wired by the pipeline definition, not here.
"""

import argparse
import json
import logging
import sys
import time

from bootstrap.k8s import K8sClient, K8sError

logger = logging.getLogger(__name__)

# Fixed names the shared OGX provider URL and the eval legs target.
BRIDGE_SERVICE_NAME = "noka-tuned-llm"
OGX_TUNED_PROVIDER_PREFIX = "noka-llm-tuned"
CHECKPOINT_DIR = "/model"
VLLM_PORT = 8080
# KServe adds a predictor suffix and the namespace to the hostname.
EVAL_LLM_RUN_ID_LENGTH = 16
DEFAULT_POLL_INTERVAL_SECONDS = 15.0
DEFAULT_WAIT_SECONDS = 1800.0
# vLLM args after --model/--served-model-name when the caller passes none:
# the chart's llm-service gpt-oss-20b defaults (values.yaml
# llm-service.models.gpt-oss-20b.args minus the PVC download-dir, which
# does not apply to a checkpoint served from an emptyDir). Model-specific
# — a different base model passes its own args (the chart's values
# convention), because --tool-call-parser openai is gpt-oss only.
DEFAULT_VLLM_ARGS = [
    "--tool-call-parser",
    "openai",
    "--enable-auto-tool-choice",
    "--max-model-len",
    "8192",
]


class EvalEndpointError(Exception):
    """Eval endpoint setup or teardown failed."""


def eval_llm_name(run_id: str) -> str:
    short_run_id = run_id.replace("-", "")[:EVAL_LLM_RUN_ID_LENGTH]
    return f"noka-eval-llm-{short_run_id}"


def eval_bff_name(run_id: str) -> str:
    return f"noka-eval-bff-{run_id}"


def build_inference_service(
    run_id: str,
    bootstrap_image: str,
    vllm_image: str,
    base_model: str,
    checkpoint_s3_uri: str,
    bucket: str,
    vllm_args: list[str] | None = None,
    resources: dict | None = None,
    tolerations: list | None = None,
) -> dict:
    """Per-run vLLM InferenceService serving the tuned checkpoint from S4.

    RawDeployment mode (the same mode the chart's llm-service subchart
    uses): no Knative, and the predictor containers/initContainers/volumes
    are ours. The predictor pods KServe creates are labeled
    ``app: isvc.<name>-predictor`` — the bridge Service selects that.
    """
    name = eval_llm_name(run_id)
    checkpoint_mounts = [{"name": "model", "mountPath": CHECKPOINT_DIR}]
    return {
        "apiVersion": "serving.kserve.io/v1beta1",
        "kind": "InferenceService",
        "metadata": {
            "name": name,
            "labels": {"app": name, "noka-pipeline-run": run_id},
            "annotations": {"serving.kserve.io/deploymentMode": "RawDeployment"},
        },
        "spec": {
            "predictor": {
                "initContainers": [
                    {
                        "name": "fetch-checkpoint",
                        "image": bootstrap_image,
                        "imagePullPolicy": "Always",
                        "command": ["python", "-m", "bootstrap", "fetch-checkpoint"],
                        "args": [checkpoint_s3_uri, CHECKPOINT_DIR],
                        "env": _s4_env(bucket),
                        "volumeMounts": checkpoint_mounts,
                    }
                ],
                "containers": [
                    {
                        # RawDeployment requires the serving container to
                        # carry this name.
                        "name": "kserve-container",
                        "image": vllm_image,
                        "command": ["vllm", "serve"],
                        "ports": [{"containerPort": VLLM_PORT}],
                        "volumeMounts": checkpoint_mounts,
                        "env": [{"name": "HOME", "value": "/tmp"}],
                        "args": [
                            CHECKPOINT_DIR,
                            "--served-model-name",
                            base_model,
                            "--port",
                            str(VLLM_PORT),
                            "--enable-tokenizer-info-endpoint",
                            # Model-specific extras (--tool-call-parser,
                            # --max-model-len, tensor parallelism...) come
                            # from the caller so a non-gpt-oss base model
                            # serves with its own args, same convention as
                            # llm-service.models.<name>.args.
                            *(vllm_args if vllm_args is not None else DEFAULT_VLLM_ARGS),
                        ],
                        "readinessProbe": {
                            "httpGet": {"path": "/health", "port": VLLM_PORT},
                            "initialDelaySeconds": 120,
                            "periodSeconds": 10,
                            "failureThreshold": 60,
                        },
                        "resources": resources or {},
                    }
                ],
                "volumes": [{"name": "model", "emptyDir": {}}],
                **({"tolerations": tolerations} if tolerations else {}),
            }
        },
    }


def build_bridge_service(run_id: str) -> dict:
    """Fixed-name Service bridging the OGX tuned provider to this run's pods.

    The shared OGX provider URL is a static ConfigMap value, so it needs
    a stable Service name; the selector is repointed at each run's
    predictor pods. One eval at a time (see module docstring).
    """
    return {
        "apiVersion": "v1",
        "kind": "Service",
        "metadata": {
            "name": BRIDGE_SERVICE_NAME,
            "labels": {"noka-pipeline-managed": "true", "noka-pipeline-run": run_id},
        },
        "spec": {
            "ports": [{"port": 80, "targetPort": VLLM_PORT, "name": "http"}],
            "selector": {"app": f"isvc.{eval_llm_name(run_id)}-predictor"},
        },
    }


def build_bff_deployment(
    run_id: str,
    bff_image: str,
    base_model: str,
    vector_store_name: str,
) -> dict:
    """Per-run BFF pointed at the tuned OGX provider (shared OGX, shared store)."""
    name = eval_bff_name(run_id)
    return {
        "apiVersion": "apps/v1",
        "kind": "Deployment",
        "metadata": {"name": name, "labels": {"app": name, "noka-pipeline-run": run_id}},
        "spec": {
            "replicas": 1,
            "selector": {"matchLabels": {"app": name}},
            "template": {
                "metadata": {"labels": {"app": name, "noka-pipeline-run": run_id}},
                "spec": {
                    "containers": [
                        {
                            "name": "bff",
                            "image": bff_image,
                            "imagePullPolicy": "Always",
                            "ports": [{"containerPort": 8000, "protocol": "TCP"}],
                            "env": [
                                {"name": "OGX_BASE_URL", "value": "http://ogx-ai:8321"},
                                {
                                    "name": "OGX_MODEL",
                                    "value": f"{OGX_TUNED_PROVIDER_PREFIX}/{base_model}",
                                },
                                {
                                    "name": "OGX_VECTOR_STORE_NAME",
                                    "value": vector_store_name,
                                },
                                {
                                    "name": "MODEL_HEALTH_URL",
                                    "value": f"http://{BRIDGE_SERVICE_NAME}/health",
                                },
                                {"name": "MODEL_TIMEOUT_SECONDS", "value": "300"},
                                {"name": "S4_HEALTH_URL", "value": "http://s4:7480"},
                            ],
                            "readinessProbe": {
                                "httpGet": {"path": "/ready", "port": 8000},
                                "initialDelaySeconds": 5,
                                "periodSeconds": 10,
                            },
                            "livenessProbe": {
                                "httpGet": {"path": "/health", "port": 8000},
                                "initialDelaySeconds": 10,
                                "periodSeconds": 30,
                            },
                        }
                    ]
                },
            },
        },
    }


def build_bff_service(run_id: str) -> dict:
    name = eval_bff_name(run_id)
    return {
        "apiVersion": "v1",
        "kind": "Service",
        "metadata": {"name": name, "labels": {"app": name, "noka-pipeline-run": run_id}},
        "spec": {
            "type": "ClusterIP",
            "ports": [{"port": 8000, "targetPort": 8000, "protocol": "TCP", "name": "http"}],
            "selector": {"app": name},
        },
    }


def _s4_env(bucket: str) -> list[dict]:
    """S4 client env from the shared s4-credentials Secret (noka.s4Env shape)."""
    return [
        {"name": "S4_ENDPOINT", "value": "http://s4:7480"},
        {"name": "S4_SECURE", "value": "false"},
        {"name": "S4_BUCKET", "value": bucket},
        {
            "name": "S4_ACCESS_KEY",
            "valueFrom": {"secretKeyRef": {"name": "s4-credentials", "key": "AWS_ACCESS_KEY_ID"}},
        },
        {
            "name": "S4_SECRET_KEY",
            "valueFrom": {
                "secretKeyRef": {"name": "s4-credentials", "key": "AWS_SECRET_ACCESS_KEY"}
            },
        },
    ]


def bring_up(
    client: K8sClient,
    manifests: list[dict],
    timeout_seconds: float,
    poll_interval_seconds: float = DEFAULT_POLL_INTERVAL_SECONDS,
    clock=time.monotonic,
    sleep=time.sleep,
) -> None:
    """Apply every manifest, then wait for the IS and BFF to become ready."""
    for manifest in manifests:
        client.apply(manifest)
        logger.info("applied %s %s", manifest["kind"], manifest["metadata"]["name"])
    deadline = clock() + timeout_seconds
    pending = {manifest["kind"] for manifest in manifests}
    while pending:
        for kind in sorted(pending):
            if _ready(client, kind, manifests):
                pending.discard(kind)
        if not pending:
            break
        if clock() >= deadline:
            raise EvalEndpointError(
                f"eval endpoints not ready after {timeout_seconds:.0f}s: {sorted(pending)}"
            )
        sleep(poll_interval_seconds)
    logger.info("eval endpoints ready")


def _ready(client: K8sClient, kind: str, manifests: list[dict]) -> bool:
    """Ready condition of one applied object (InferenceService or BFF)."""
    names = {manifest["kind"]: manifest["metadata"]["name"] for manifest in manifests}
    if kind == "InferenceService":
        isvc = client.get("InferenceService", names["InferenceService"])
        conditions = (isvc or {}).get("status", {}).get("conditions") or []
        return any(
            condition.get("type") == "Ready" and condition.get("status") == "True"
            for condition in conditions
        )
    if kind == "Deployment":
        deployment = client.get("Deployment", names["Deployment"])
        conditions = (deployment or {}).get("status", {}).get("conditions") or []
        return any(
            condition.get("type") == "Available" and condition.get("status") == "True"
            for condition in conditions
        )
    # Services and ConfigMaps have no readiness to wait on.
    return True


def tear_down(client: K8sClient, run_id: str) -> None:
    """Delete this run's eval objects; already-gone is success (idempotent)."""
    for kind, name in (
        ("InferenceService", eval_llm_name(run_id)),
        ("Service", BRIDGE_SERVICE_NAME),
        ("Service", eval_bff_name(run_id)),
        ("Deployment", eval_bff_name(run_id)),
    ):
        client.delete(kind, name)
        logger.info("deleted %s %s", kind, name)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="eval-endpoints",
        description="Stand up / tear down the pipeline's per-run eval endpoints",
    )
    parser.add_argument("action", choices=["up", "down"], help="apply + wait, or delete")
    parser.add_argument("--run-id", required=True, help="pipeline run id (names the objects)")
    parser.add_argument("--base-model", help="model being fine-tuned (served-model-name)")
    parser.add_argument("--checkpoint-s3-uri", help="raw S4 prefix of the tuned checkpoint")
    parser.add_argument("--bucket", default="noka-artifacts", help="S4 bucket")
    parser.add_argument("--bootstrap-image", help="noka-bootstrap image (fetch initContainer)")
    parser.add_argument(
        "--vllm-image", default="vllm/vllm-openai:v0.34.0", help="vLLM server image"
    )
    parser.add_argument("--bff-image", help="noka-bff image (per-run BFF)")
    parser.add_argument("--vector-store-name", default="noc-corpus", help="OGX vector store name")
    parser.add_argument(
        "--vllm-args-json",
        default=None,
        help="vLLM args after --model/--served-model-name as a JSON array"
        " (default: the chart's gpt-oss-20b serving args; pass the base"
        " model's own args for any other model)",
    )
    parser.add_argument("--resources-json", default="{}", help="vLLM container resources as JSON")
    parser.add_argument("--tolerations-json", default="[]", help="GPU-node tolerations as JSON")
    parser.add_argument(
        "--wait-seconds",
        type=float,
        default=DEFAULT_WAIT_SECONDS,
        help="readiness wait budget (checkpoint fetch + model load)",
    )
    args = parser.parse_args(argv)

    try:
        client = K8sClient()
        if args.action == "down":
            tear_down(client, args.run_id)
            return 0
        missing = [
            flag
            for flag in ("base_model", "checkpoint_s3_uri", "bootstrap_image", "bff_image")
            if not getattr(args, flag)
        ]
        if missing:
            parser.error(f"up requires --{', --'.join(flag.replace('_', '-') for flag in missing)}")
        manifests = [
            build_inference_service(
                run_id=args.run_id,
                bootstrap_image=args.bootstrap_image,
                vllm_image=args.vllm_image,
                base_model=args.base_model,
                checkpoint_s3_uri=args.checkpoint_s3_uri,
                bucket=args.bucket,
                vllm_args=json.loads(args.vllm_args_json) if args.vllm_args_json else None,
                resources=json.loads(args.resources_json),
                tolerations=json.loads(args.tolerations_json),
            ),
            build_bridge_service(args.run_id),
            build_bff_deployment(
                run_id=args.run_id,
                bff_image=args.bff_image,
                base_model=args.base_model,
                vector_store_name=args.vector_store_name,
            ),
            build_bff_service(args.run_id),
        ]
        bring_up(client, manifests, args.wait_seconds)
    except (K8sError, EvalEndpointError, ValueError) as error:
        print(f"eval-endpoints {args.action} failed: {error}", file=sys.stderr)
        return 1
    print(f"tuned model: http://{BRIDGE_SERVICE_NAME}/v1 (model {args.base_model})")
    print(f"tuned RAG BFF: http://{eval_bff_name(args.run_id)}:8000")
    return 0


if __name__ == "__main__":
    sys.exit(main())
