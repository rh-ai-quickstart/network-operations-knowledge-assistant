"""Kubernetes manifests for the private W-03 serving phases."""

import uuid
from dataclasses import dataclass

from common.k8s import EVALUATION_OGX_PORT as OGX_PORT
from common.k8s import evaluation_ogx_url, evaluation_predictor_name, evaluation_resource_name
from common.telecom_gate import BENCHMARK_ID

RUN_LABEL = "noka-pipeline-run"
PHASE_LABEL = "noka-eval-phase"
EVAL_ROLE_LABEL = "noka-eval-role"
RUNNER_LABEL = "pipeline/runid"
EVAL_HUB_POD_LABELS = {
    "app": "evalhub",
    "component": "evaluation-job",
    "benchmark_id": BENCHMARK_ID,
}
NAMESPACE_NAME_LABEL = "kubernetes.io/metadata.name"
VLLM_PORT = 8080
BFF_PORT = 8000
POSTGRES_PORT = 5432
HTTP_PORT = 80
GPU_RESOURCE = "nvidia.com/gpu"
STORAGE_RESOURCE = "ephemeral-storage"
MODEL_DIR = "/model"
OGX_CONFIG_KEY = "eval-config.yaml"
PREDICTOR_ROLES = {"base": "base", "candidate": "osft"}
SECURITY_CONTEXT = {
    "allowPrivilegeEscalation": False,
    "runAsNonRoot": True,
    "capabilities": {"drop": ["ALL"]},
    "seccompProfile": {"type": "RuntimeDefault"},
}


@dataclass(frozen=True)
class EvalRun:
    run_id: str

    def __post_init__(self):
        if str(uuid.UUID(self.run_id)) != self.run_id:
            raise ValueError("run id must be a lowercase, hyphenated UUID")

    def name(self, role: str) -> str:
        return evaluation_resource_name(self.run_id, role)

    def labels(self, phase: str) -> dict:
        return {RUN_LABEL: self.run_id, PHASE_LABEL: phase}

    def predictor(self, phase: str) -> str:
        return evaluation_predictor_name(self.run_id, PREDICTOR_ROLES[phase])

    def predictor_selector(self, phase: str) -> dict:
        return {"app": f"isvc.{self.predictor(phase)}-predictor"}

    def model_url(self, phase: str) -> str:
        return f"http://{self.name(PREDICTOR_ROLES[phase] + '-svc')}:{HTTP_PORT}"

    @property
    def bff_url(self) -> str:
        return f"http://{self.name('bff')}:{BFF_PORT}"

    @property
    def ogx_url(self) -> str:
        return evaluation_ogx_url(self.run_id)


@dataclass(frozen=True)
class PredictorProfile:
    image: str
    bootstrap_image: str
    resources: dict
    node_selector: dict
    tolerations: list
    vllm_args: list
    kserve_mode: str
    hf_token_secret: str
    s4_env: list

    def __post_init__(self):
        for budget in ("requests", "limits"):
            allocation = self.resources.get(budget, {})
            if str(allocation.get(GPU_RESOURCE)) != "1" or not allocation.get(STORAGE_RESOURCE):
                raise ValueError(
                    f"predictor {budget} require one GPU and bounded ephemeral storage"
                )
        source_flags = {"--model", "--served-model-name", "--revision", "--port", "--download-dir"}
        if any(arg.partition("=")[0] in source_flags for arg in self.vllm_args):
            raise ValueError("predictor vLLM arguments must leave model source and port run-owned")


def env(name: str, value: str) -> dict:
    return {"name": name, "value": str(value)}


def secret_env(name: str, secret: str, key: str, optional: bool = False) -> dict:
    return {
        "name": name,
        "valueFrom": {
            "secretKeyRef": {"name": secret, "key": key, "optional": optional},
        },
    }


def _meta(name: str, labels: dict) -> dict:
    return {"name": name, "labels": labels}


def _volume(name: str, size: str) -> dict:
    return {"name": name, "emptyDir": {"sizeLimit": size}}


def _mount(name: str, path: str, *, read_only: bool = False) -> dict:
    return {"name": name, "mountPath": path, "readOnly": read_only}


def _container(name: str, image: str, port: int, resources: dict, variables: list) -> dict:
    return {
        "name": name,
        "image": image,
        "imagePullPolicy": "Always",
        "securityContext": SECURITY_CONTEXT,
        "resources": resources,
        "ports": [{"containerPort": port, "protocol": "TCP"}],
        "env": variables,
    }


def _http_probe(path: str, port: int) -> dict:
    return {"httpGet": {"path": path, "port": port}, "periodSeconds": 10, "timeoutSeconds": 5}


def predictor_manifest(
    run: EvalRun, phase: str, inputs: dict, candidate: dict | None, profile: PredictorProfile
) -> dict:
    predictor_env = [env("HOME", "/tmp"), env("HF_HUB_DISABLE_XET", "1")]
    if profile.hf_token_secret and phase == "base":
        predictor_env.append(secret_env("HF_TOKEN", profile.hf_token_secret, "HF_TOKEN", True))
    model_name = inputs["base_model"]
    source_args = (
        [model_name, "--revision", inputs["base_revision"]] if candidate is None else [MODEL_DIR]
    )
    serving = _container(
        "kserve-container", profile.image, VLLM_PORT, profile.resources, predictor_env
    )
    serving["command"] = ["vllm", "serve"]
    serving["args"] = [
        *source_args,
        "--served-model-name",
        model_name,
        "--port",
        str(VLLM_PORT),
        "--enable-tokenizer-info-endpoint",
        "--download-dir",
        MODEL_DIR,
        *profile.vllm_args,
    ]
    serving["volumeMounts"] = [_mount("model", MODEL_DIR)]
    serving["readinessProbe"] = _http_probe("/health", VLLM_PORT)
    pod_spec = _predictor_pod(profile, serving, candidate)
    return {
        "apiVersion": "serving.kserve.io/v1beta1",
        "kind": "InferenceService",
        "metadata": {
            **_meta(
                run.predictor(phase),
                {
                    **run.labels(phase),
                    "networking.kserve.io/visibility": "cluster-local",
                },
            ),
            "annotations": {"serving.kserve.io/deploymentMode": profile.kserve_mode},
        },
        "spec": {"predictor": {"minReplicas": 1, "maxReplicas": 1, **pod_spec}},
    }


def _predictor_pod(profile: PredictorProfile, serving: dict, candidate: dict | None) -> dict:
    pod_spec = {
        "containers": [serving],
        "volumes": [_volume("model", profile.resources["limits"][STORAGE_RESOURCE])],
        "nodeSelector": profile.node_selector,
        "tolerations": profile.tolerations,
        "automountServiceAccountToken": False,
    }
    if candidate is None:
        return pod_spec
    storage = {
        key: {STORAGE_RESOURCE: profile.resources[key][STORAGE_RESOURCE]}
        for key in ("requests", "limits")
    }
    pod_spec["initContainers"] = [
        {
            "name": "fetch-checkpoint",
            "image": profile.bootstrap_image,
            "imagePullPolicy": "Always",
            "securityContext": SECURITY_CONTEXT,
            "command": ["python", "-m", "bootstrap", "fetch-eval-checkpoint"],
            "args": [
                "--uri",
                candidate["raw_uri"],
                "--manifest-sha256",
                candidate["manifest_sha256"],
                "--destination",
                MODEL_DIR,
            ],
            "resources": storage,
            "env": profile.s4_env,
            "volumeMounts": [_mount("model", MODEL_DIR)],
        }
    ]
    return pod_spec


def service(name: str, labels: dict, selector: dict, port: int, target: int) -> dict:
    return {
        "apiVersion": "v1",
        "kind": "Service",
        "metadata": _meta(name, labels),
        "spec": {
            "type": "ClusterIP",
            "selector": selector,
            "ports": [{"name": "service", "port": port, "targetPort": target}],
        },
    }


def network_policy(
    name: str,
    labels: dict,
    selector: dict,
    port: int,
    peers: list[dict],
    *,
    eval_hub_namespace: str = "",
    eval_hub_provider_id: str = "",
) -> dict:
    sources = [{"podSelector": {"matchLabels": peer}} for peer in peers]
    if eval_hub_namespace:
        if not eval_hub_provider_id:
            raise ValueError("Eval Hub ingress requires a provider ID")
        sources.append(
            {
                "namespaceSelector": {"matchLabels": {NAMESPACE_NAME_LABEL: eval_hub_namespace}},
                "podSelector": {
                    "matchLabels": {**EVAL_HUB_POD_LABELS, "provider_id": eval_hub_provider_id}
                },
            }
        )
    return {
        "apiVersion": "networking.k8s.io/v1",
        "kind": "NetworkPolicy",
        "metadata": _meta(name, labels),
        "spec": {
            "podSelector": {"matchLabels": selector},
            "policyTypes": ["Ingress"],
            "ingress": [
                {
                    "from": sources,
                    "ports": [{"protocol": "TCP", "port": port}],
                }
            ],
        },
    }


def deployment(name: str, labels: dict, container: dict, volumes: list[dict] | None = None) -> dict:
    selector = {"app": name}
    return {
        "apiVersion": "apps/v1",
        "kind": "Deployment",
        "metadata": _meta(name, labels),
        "spec": {
            "replicas": 1,
            "strategy": {"type": "Recreate"},
            "selector": {"matchLabels": selector},
            "template": {
                "metadata": {"labels": {**labels, **selector}},
                "spec": {
                    "containers": [container],
                    "volumes": volumes or [],
                    "automountServiceAccountToken": False,
                    "enableServiceLinks": False,
                },
            },
        },
    }


def _cpu_resources(profile: dict, role: str, storage: str | None = None) -> dict:
    resources = profile[f"{role}_resources"]
    for budget in ("requests", "limits"):
        if GPU_RESOURCE in resources.get(budget, {}):
            raise ValueError(f"{role} must be CPU-only")
    if storage is None:
        return resources
    return {
        budget: {**resources.get(budget, {}), STORAGE_RESOURCE: storage}
        for budget in ("requests", "limits")
    }


def bff_deployment(
    run: EvalRun, image: str, model_name: str, store_name: str, profile: dict
) -> dict:
    variables = {
        "OGX_BASE_URL": run.ogx_url,
        "OGX_MODEL": f"noka-llm/{model_name}",
        "OGX_VECTOR_STORE_NAME": store_name,
        "MODEL_HEALTH_URL": run.model_url("candidate") + "/health",
        "MODEL_TIMEOUT_SECONDS": profile["bff_model_timeout_seconds"],
        # Name must match the BFF Settings field exactly (pydantic-settings
        # maps env names 1:1 to field names and ignores everything else).
        # The old BFF_MAX_FILE_SEARCH_CALLS spelling was silently dropped, so
        # the eval BFF kept the default cap of 1 and heavy fixtures burned
        # their accumulated output budget re-trying skipped file_search calls.
        "MAX_FILE_SEARCH_CALLS": profile.get("bff_max_tool_calls", "1"),
        "OGX_MAX_OUTPUT_TOKENS": profile["bff_max_output_tokens"],
        "S4_HEALTH_URL": profile.get("s4_endpoint", "http://s4:7480"),
        "GUARDRAILS_ENABLED": "true",
        "GUARDRAILS_BASE_URL": profile["guardrails_url"],
        "GUARDRAILS_CONFIG_ID": profile["guardrails_config_id"],
        "GUARDRAILS_CHECK_MODEL": profile.get("guardrails_check_model") or model_name,
        "EVAL_EVIDENCE_ENABLED": "true",
        "CHAT_SYSTEM_PROMPT": profile["system_prompt"],
    }
    container = _container(
        "bff",
        image,
        BFF_PORT,
        _cpu_resources(profile, "bff"),
        [env(name, value) for name, value in variables.items()],
    )
    container["readinessProbe"] = _http_probe("/ready", BFF_PORT)
    labels = {**run.labels("candidate"), EVAL_ROLE_LABEL: "bff"}
    return deployment(run.name("bff"), labels, container)


def ogx_deployment(run: EvalRun, model_name: str, profile: dict) -> dict:
    variables = _ogx_env(run, model_name, profile)
    storage = profile["ogx_storage"]
    container = _container(
        "ogx", profile["ogx_image"], OGX_PORT, _cpu_resources(profile, "ogx", storage), variables
    )
    container["readinessProbe"] = _http_probe("/v1/health", OGX_PORT)
    container["volumeMounts"] = [
        _mount("config", "/app-config", read_only=True),
        _mount("data", "/data"),
    ]
    volumes = [
        {"name": "config", "configMap": {"name": run.name("config")}},
        _volume("data", storage),
    ]
    return deployment(run.name("ogx"), run.labels("candidate"), container, volumes)


def _ogx_env(run: EvalRun, model_name: str, profile: dict) -> list[dict]:
    return [
        env("RUN_CONFIG_PATH", f"/app-config/{OGX_CONFIG_KEY}"),
        env("OGX_PORT", OGX_PORT),
        env("HOME", "/data"),
        env("HF_HOME", "/data/huggingface"),
        env("SQLITE_STORE_DIR", "/data"),
        env("FILES_STORAGE_DIR", "/data/files"),
        env("POSTGRES_HOST", run.name("db")),
        env("POSTGRES_PORT", POSTGRES_PORT),
        env("NOKA_EVAL_MODEL", model_name),
        env("NOKA_EVAL_EMBEDDING_MODEL", profile["embedding_model"].split("/", 1)[1]),
        env("NOKA_EVAL_PREDICTOR_URL", f"{run.model_url('candidate')}/v1"),
        env("NOKA_EVAL_MODERATION_ENDPOINT", f"{run.bff_url}/moderations"),
        secret_env("POSTGRES_USER", profile["database_secret"], "user"),
        secret_env("POSTGRES_PASSWORD", profile["database_secret"], "password"),
        secret_env("POSTGRES_DBNAME", profile["database_secret"], "dbname"),
    ]


def database_deployment(run: EvalRun, profile: dict) -> dict:
    database_secret = profile["database_secret"]
    storage = profile["database_storage"]
    container = _container(
        "pgvector",
        profile["database_image"],
        POSTGRES_PORT,
        _cpu_resources(profile, "database", storage),
        [
            secret_env("POSTGRES_USER", database_secret, "user"),
            secret_env("POSTGRES_PASSWORD", database_secret, "password"),
            secret_env("POSTGRES_DB", database_secret, "dbname"),
            env("PGDATA", "/var/lib/postgresql/data/pgdata"),
        ],
    )
    container["volumeMounts"] = [
        _mount("data", "/var/lib/postgresql/data"),
        _mount("config", "/docker-entrypoint-initdb.d", read_only=True),
    ]
    container["readinessProbe"] = {
        "exec": {
            "command": [
                "/bin/sh",
                "-ec",
                'test "$(PGPASSWORD="$POSTGRES_PASSWORD" psql -h 127.0.0.1 '
                '-tA -U "$POSTGRES_USER" -d "$POSTGRES_DB" '
                '-c "SELECT extname FROM pg_extension WHERE extname = \'vector\'")" = vector',
            ]
        },
        "periodSeconds": 5,
        "timeoutSeconds": 4,
    }
    volumes = [
        {"name": "config", "configMap": {"name": run.name("db-init")}},
        _volume("data", storage),
    ]
    return deployment(run.name("db"), run.labels("candidate"), container, volumes)


def config_map(name: str, labels: dict, data: dict) -> dict:
    return {
        "apiVersion": "v1",
        "kind": "ConfigMap",
        "metadata": _meta(name, labels),
        "immutable": True,
        "data": data,
    }
