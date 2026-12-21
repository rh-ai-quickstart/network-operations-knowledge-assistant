"""Resolve the release configuration without putting credentials in Helm values."""

from __future__ import annotations

import json
import re
import shlex
from collections.abc import Callable
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from pathlib import Path
from secrets import token_hex
from urllib.parse import urlsplit

from common.evaluation_policy import RAGAS_METRICS, REQUIRED_RAGAS_METRICS, RUBRICS
from common.k8s import RUN_LOCAL_EMBEDDING
from common.telecom_gate import DEFAULT_DEMO_MIN_CORRECT, validate_demo_min_correct
from dotenv.parser import parse_stream
from noka_pipeline.compile import deep_merge, load_values

MODES = ("gpu", "cpu", "cpu-dev", "compose")
OVERLAYS = {"gpu": "values-gpu.yaml", "cpu-dev": "values-dev.yaml"}
GPU_PROFILES = {
    "a100-80gb": "NVIDIA-A100-SXM4-80GB",
    "a100-40gb": "NVIDIA-A100-SXM4-40GB",
    "l40s-48gb": "NVIDIA-L40S",
    "custom": "",
}
A100_80GB_OSFT_NODES = 4
A100_80GB_OSFT_MEMORY = "80Gi"
GPU_PRODUCT_LABEL = "nvidia.com/gpu.product"
GPU_TAINT_KEY = "nvidia.com/gpu"
S4_SECRET = "s4-credentials"
PGVECTOR_SECRET = "pgvector"
S4_CREDENTIAL_KEYS = ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY")
HF_TOKEN_SECRET = "hf-token"
JUDGE_SECRET = "eval-judge-key"
TEACHER_SECRET = "sdg-teacher-key"
OGX_SECRET = "ogx-client"
DEMO_CPU_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
# OpenAI Responses file_search caps max_num_results at 50; OGX follows.
FILE_SEARCH_MAX_RESULTS_LIMIT = 50
W03_COMPOSITE_FLOOR = Decimal("0.70")
K8S_NAME = re.compile(r"[a-z0-9](?:[-a-z0-9]*[a-z0-9])?")
HF_MODEL_ID = re.compile(r"[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)?")
DOTENV_KEY = re.compile(r"[A-Z][A-Z0-9_]*")
SHA256 = re.compile(r"[0-9a-fA-F]{64}")
COMMIT_SHA = re.compile(r"[0-9a-f]{40}")
RUN_UUID = re.compile(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}")
PINNED_IMAGE = re.compile(r"[^\s]+@sha256:[0-9a-f]{64}")
TAGGED_IMAGE = re.compile(r"[A-Za-z0-9._:-]+(?:/[A-Za-z0-9._-]+)+:[A-Za-z0-9._-]+")
STORAGE_QUANTITY = re.compile(r"[1-9][0-9]*(?:Ki|Mi|Gi|Ti)")
ROUTE_TIMEOUT = re.compile(r"[1-9][0-9]*(?:s|m|h)")
EVAL_IMAGES = {
    "bootstrap": "EVAL_BOOTSTRAP_IMAGE",
    "trainer": "EVAL_TRAINER_IMAGE",
    "evals": "EVAL_RUNNER_IMAGE",
    "bff": "EVAL_BFF_IMAGE",
    "vllm": "EVAL_VLLM_IMAGE",
}


@dataclass(frozen=True)
class Config:
    namespace: str
    release: str
    mode: str
    values: dict
    secrets: tuple[dict, ...] = field(repr=False)
    required_secrets: tuple[str, ...]
    run_finetune: bool
    checkpoint_uri: str
    allow_serving_downtime: bool
    gpu_profile: str
    gpu_taint_key: str
    teacher_mode: str
    corpus_custom_dir: Path | None
    dataset_s3_key: str
    judge_revision: str
    corpus_manifest_uri: str
    corpus_manifest_sha256: str
    kfp_ca_file: Path | None
    context: str
    pgvector_fields: dict[str, str] = field(repr=False)
    helm_extra_args: tuple[str, ...] = ()


def parse_helm_extra_args(raw: str) -> tuple[str, ...]:
    text = raw.strip()
    if not text:
        return ()
    try:
        return tuple(shlex.split(text))
    except ValueError as error:
        raise ValueError(f"HELM_EXTRA_ARGS is invalid: {error}") from error


def read_env(path: Path) -> dict[str, str]:
    """Parse assignments without interpolation or executing shell syntax."""
    env: dict[str, str] = {}
    with path.open(encoding="utf-8-sig") as stream:
        for binding in parse_stream(stream):
            if binding.error:
                raise ValueError(f"invalid .env assignment at line {binding.original.line}")
            if binding.key is None:
                continue
            if not DOTENV_KEY.fullmatch(binding.key) or binding.value is None:
                raise ValueError(f"expected a KEY=value assignment at line {binding.original.line}")
            if binding.key in env:
                raise ValueError(f"{binding.key} is defined more than once in .env")
            env[binding.key] = binding.value
    return env


def alias(env: dict[str, str], name: str, legacy: str, default: str = "") -> str:
    preferred, previous = env.get(name), env.get(legacy)
    if preferred is not None and previous is not None and preferred != previous:
        raise ValueError(f"{name} and its alias {legacy} must agree")
    return preferred if preferred is not None else env.get(legacy, default)


def choice(name: str, value: str, allowed: tuple[str, ...]) -> str:
    if value not in allowed:
        raise ValueError(f"{name} must be one of {', '.join(allowed)}")
    return value


def boolean(env: dict[str, str], name: str, default: bool) -> bool:
    if name not in env:
        return default
    return choice(name, env[name].lower(), ("true", "false")) == "true"


def integer(
    env: dict[str, str], name: str, default: int, minimum: int = 1, maximum: int | None = None
) -> int:
    try:
        value = int(env.get(name, default))
    except ValueError:
        raise ValueError(f"{name} must be an integer") from None
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    if maximum is not None and value > maximum:
        raise ValueError(f"{name} must be at most {maximum}")
    return value


def fraction(env: dict[str, str], name: str, default: float) -> float:
    value = env.get(name) or default
    try:
        parsed = float(value)
    except ValueError:
        raise ValueError(f"{name} must be a fraction in (0, 1]") from None
    if not 0 < parsed <= 1:
        raise ValueError(f"{name} must be a fraction in (0, 1]")
    return parsed


def executor_tolerations(env: dict[str, str]) -> list[dict]:
    """``PIPELINE_EXECUTOR_TOLERATIONS``: JSON list of toleration objects
    for the lightweight KFP executor pods (chart
    pipelines.executorTolerations). Empty/unset keeps the chart default
    ([]). Shape is validated again at compile; here we only fail loudly on
    malformed JSON so the env typo cannot silently degrade to no
    tolerations."""
    raw = (env.get("PIPELINE_EXECUTOR_TOLERATIONS") or "").strip()
    if not raw:
        return []
    try:
        entries = json.loads(raw)
    except json.JSONDecodeError as error:
        raise ValueError(f"PIPELINE_EXECUTOR_TOLERATIONS must be a JSON list: {error}") from error
    if not isinstance(entries, list):
        raise ValueError("PIPELINE_EXECUTOR_TOLERATIONS must be a JSON list")
    return entries


def metric_subset(env: dict[str, str], name: str, default: str) -> list[str]:
    """A comma-separated subset of the supported RAGAS metrics, in the
    canonical order; empty or unset means every supported metric. The
    required metrics (faithfulness — the promotion policy indexes them
    unconditionally) cannot be dropped."""
    raw = (env.get(name) or "").strip() or default
    names = [part.strip() for part in raw.split(",") if part.strip()]
    if not names:
        return []
    if set(names) - set(RAGAS_METRICS) or len(set(names)) != len(names):
        raise ValueError(f"{name} must be a subset of: {', '.join(RAGAS_METRICS)}")
    if not set(REQUIRED_RAGAS_METRICS) <= set(names):
        raise ValueError(
            f"{name} must keep the required metrics: {', '.join(REQUIRED_RAGAS_METRICS)}"
        )
    return [metric for metric in RAGAS_METRICS if metric in set(names)]


def name_for_cluster(env: dict[str, str], variable: str, max_length: int) -> str:
    name = env.get(variable, "noka")
    if len(name) > max_length or not K8S_NAME.fullmatch(name):
        raise ValueError(f"{variable} must be a DNS label up to {max_length} characters")
    return name


def public_url(env: dict[str, str], name: str, default: str = "") -> str:
    url = env.get(name) or default
    if not url:
        return ""
    parts = urlsplit(url)
    if (
        parts.scheme not in {"https", "http"}
        or not parts.hostname
        or parts.username is not None
        or parts.password is not None
        or parts.query
        or parts.fragment
    ):
        raise ValueError(
            f"{name} must be an HTTP(S) URL without inline credentials, query or fragment"
        )
    return url


def local_path(base: Path, env: dict[str, str], name: str, *, directory: bool) -> Path | None:
    if not env.get(name):
        return None
    path = (base / Path(env[name]).expanduser()).resolve()
    if not (path.is_dir() if directory else path.is_file()):
        raise ValueError(f"{name} must point to an existing {'directory' if directory else 'file'}")
    return path


def validate_s3_uri(name: str, uri: str) -> None:
    if not uri:
        return
    parts = urlsplit(uri)
    if (
        parts.scheme != "s3"
        or not re.fullmatch(r"[a-z0-9][a-z0-9.-]*", parts.netloc)
        or not parts.path.strip("/")
        or any(segment in {".", ".."} for segment in parts.path.split("/"))
        or parts.query
        or parts.fragment
        or any(character.isspace() for character in uri)
    ):
        raise ValueError(f"{name} must be an s3:// URI with a bucket and object path")


def sync_s4_values(values: dict) -> None:
    values["aws-compatible-storage"]["s3"].update(
        existingSecret=S4_SECRET, accessKeyId="", secretAccessKey=""
    )


def configure_pgvector(values: dict, env: dict[str, str]) -> dict[str, str]:
    settings = values["pgvector"]
    metadata = {
        key: str(settings["secret"].get(key, default))
        for key, default in (
            ("user", "postgres"),
            ("host", "pgvector"),
            ("port", "5432"),
            ("dbname", "rag_blueprint"),
        )
    }
    for key, option in (
        ("user", "PGVECTOR_USER"),
        ("host", "PGVECTOR_HOST"),
        ("dbname", "PGVECTOR_DATABASE"),
    ):
        metadata[key] = env.get(option) or metadata[key]
    port = integer(env, "PGVECTOR_PORT", int(metadata["port"]))
    if port > 65535:
        raise ValueError("PGVECTOR_PORT must be at most 65535")
    metadata["port"] = str(port)
    if "PGVECTOR_HOST" in env and metadata["host"] != settings["secret"].get("host", "pgvector"):
        settings["enabled"] = False
    if settings["enabled"] and port != 5432:
        raise ValueError("PGVECTOR_PORT overrides require an external PGVECTOR_HOST")
    for option, image_key in (
        ("PGVECTOR_IMAGE_REPOSITORY", "repository"),
        ("PGVECTOR_IMAGE_TAG", "tag"),
    ):
        if env.get(option):
            settings.setdefault("image", {})[image_key] = env[option]
    settings["secret"].update(create=False, user="", password="", dbname="")
    return metadata


def secret_manifest(namespace: str, name: str, fields: dict[str, str]) -> dict:
    return {
        "apiVersion": "v1",
        "kind": "Secret",
        "type": "Opaque",
        "metadata": {"name": name, "namespace": namespace},
        "stringData": fields,
    }


def configured_secrets(
    env: dict[str, str], namespace: str, pgvector_fields: dict[str, str]
) -> tuple[dict, ...]:
    contents = {}
    s4_key, s4_secret = env.get("S4_ACCESS_KEY"), env.get("S4_SECRET_KEY")
    if bool(s4_key) != bool(s4_secret):
        raise ValueError("S4_ACCESS_KEY and S4_SECRET_KEY must be supplied together")
    if s4_key and s4_secret:
        contents[S4_SECRET] = dict(zip(S4_CREDENTIAL_KEYS, (s4_key, s4_secret), strict=True))
    if value := env.get("PGVECTOR_PASSWORD"):
        contents[PGVECTOR_SECRET] = {**pgvector_fields, "password": value}
    for name, key in (
        (HF_TOKEN_SECRET, "HF_TOKEN"),
        (JUDGE_SECRET, "EVAL_JUDGE_API_KEY"),
        (TEACHER_SECRET, "TEACHER_API_KEY"),
        (OGX_SECRET, "OGX_API_KEY"),
    ):
        if value := env.get(key):
            contents[name] = {key: value}
    return tuple(secret_manifest(namespace, name, fields) for name, fields in contents.items())


def new_secret(config: Config, name: str) -> dict | None:
    """Make local backing-service credentials after the caller verifies absence."""
    if name == S4_SECRET and config.values["aws-compatible-storage"]["enabled"]:
        fields = dict(zip(S4_CREDENTIAL_KEYS, (token_hex(12), token_hex(24)), strict=True))
    elif name == PGVECTOR_SECRET and config.values["pgvector"]["enabled"]:
        fields = {**config.pgvector_fields, "password": token_hex(24)}
    else:
        return None
    return secret_manifest(config.namespace, name, fields)


def apply_gpu_taint(values: dict, key: str) -> None:
    """Add a discovered or explicit GPU taint to workloads using the profile."""
    if not key:
        return
    model = model_dns_name(values["serving"]["modelId"])
    workloads = (
        values["llm-service"]["models"][model],
        values["osft"],
        values["sdg"]["teacher"],
        values["embedding"]["vllm"],
    )
    for workload in workloads:
        tolerations = workload.setdefault("tolerations", [])
        if any(toleration.get("key") == key for toleration in tolerations):
            continue
        tolerations.append({"key": key, "operator": "Exists", "effect": "NoSchedule"})


def configure_gpu(values: dict, env: dict[str, str], profile: str) -> None:
    product = env.get("GPU_PRODUCT") or GPU_PROFILES[profile]
    # OSFT_GPU_PRODUCT (default: the profile product) lets the trainer
    # shard across other free GPU nodes while serving, the teacher, and
    # the embeddings stay pinned to the profile card. "any" unpins the
    # trainer; rank placement (OSFT_RANK0_MIN_NODE_MEMORY_GIB) still
    # lands rank0 on a node with enough memory.
    osft_product = env.get("OSFT_GPU_PRODUCT") or product
    if product:
        selector = {GPU_PRODUCT_LABEL: product}
        values["serving"]["promotedNodeSelector"] = selector.copy()
        values["llm-service"]["models"][model_dns_name(values["serving"]["modelId"])][
            "nodeSelector"
        ] = selector.copy()
        values["sdg"]["teacher"]["nodeSelector"] = selector.copy()
        values["embedding"]["vllm"]["nodeSelector"] = selector.copy()
    if osft_product and osft_product != "any":
        values["osft"]["nodeSelector"] = {GPU_PRODUCT_LABEL: osft_product}
    else:
        values["osft"]["nodeSelector"] = {}
    osft = values["osft"]
    if profile == "a100-80gb":
        osft["numNodes"] = A100_80GB_OSFT_NODES
        for allocation in ("requests", "limits"):
            osft["resources"][allocation]["memory"] = A100_80GB_OSFT_MEMORY
    configure_osft_resources(osft, env)
    apply_gpu_taint(values, GPU_TAINT_KEY)
    apply_gpu_taint(values, env.get("GPU_TAINT_KEY", ""))


def configure_osft_resources(osft: dict, env: dict[str, str]) -> None:
    osft["numNodes"] = integer(env, "OSFT_NUM_NODES", osft["numNodes"])
    osft["epochs"] = integer(env, "OSFT_EPOCHS", osft["epochs"])
    osft["effectiveBatchSize"] = integer(
        env, "OSFT_EFFECTIVE_BATCH_SIZE", osft["effectiveBatchSize"]
    )
    for resource in ("cpu", "memory"):
        for allocation, suffix in (("requests", "REQUEST"), ("limits", "LIMIT")):
            override = env.get(f"OSFT_{resource.upper()}_{suffix}")
            if override:
                osft["resources"][allocation][resource] = override
    osft["maxSeqLen"] = integer(env, "OSFT_MAX_SEQ_LEN", osft["maxSeqLen"], minimum=2)
    osft["maxTokensPerGpu"] = integer(
        env, "OSFT_MAX_TOKENS_PER_GPU", osft["maxTokensPerGpu"], minimum=osft["maxSeqLen"]
    )
    ratio = env.get("OSFT_UNFREEZE_RANK_RATIO", osft["unfreezeRankRatio"])
    try:
        if not Decimal(0) < Decimal(ratio) <= Decimal(1):
            raise ValueError("OSFT_UNFREEZE_RANK_RATIO must be in (0, 1]")
    except InvalidOperation:
        raise ValueError("OSFT_UNFREEZE_RANK_RATIO must be in (0, 1]") from None
    osft["unfreezeRankRatio"] = ratio
    osft["cudaAllocConf"] = env.get("OSFT_CUDA_ALLOC_CONF", osft["cudaAllocConf"])
    osft["freezeNonTargets"] = boolean(
        env, "OSFT_FREEZE_NON_TARGETS", osft.get("freezeNonTargets", False)
    )
    osft["reshardAllBlocks"] = boolean(
        env, "OSFT_RESHARD_ALL_BLOCKS", osft.get("reshardAllBlocks", False)
    )
    if rank0_memory := env.get("OSFT_RANK0_MIN_NODE_MEMORY_GIB"):
        try:
            parsed_gib = Decimal(rank0_memory)
        except InvalidOperation:
            raise ValueError("OSFT_RANK0_MIN_NODE_MEMORY_GIB must be a positive number") from None
        if not parsed_gib.is_finite() or parsed_gib <= 0:
            raise ValueError("OSFT_RANK0_MIN_NODE_MEMORY_GIB must be a positive number")
        osft["rank0MinNodeMemoryGib"] = rank0_memory
    if coord_timeout := env.get("OSFT_RANK_COORD_TIMEOUT_SECONDS"):
        try:
            parsed_timeout = Decimal(coord_timeout)
        except InvalidOperation:
            raise ValueError("OSFT_RANK_COORD_TIMEOUT_SECONDS must be a positive number") from None
        if not parsed_timeout.is_finite() or parsed_timeout <= 0:
            raise ValueError("OSFT_RANK_COORD_TIMEOUT_SECONDS must be a positive number")
        osft["rankCoordTimeoutSeconds"] = coord_timeout
    if coord_port := env.get("OSFT_RANK_COORD_PORT"):
        try:
            parsed_port = int(coord_port)
        except ValueError:
            raise ValueError("OSFT_RANK_COORD_PORT must be a valid TCP port") from None
        if not 1 <= parsed_port <= 65535:
            raise ValueError("OSFT_RANK_COORD_PORT must be a valid TCP port")
        osft["rankCoordPort"] = coord_port
    if launch_barrier := env.get("OSFT_LAUNCH_BARRIER"):
        parsed_barrier = launch_barrier.strip().lower()
        if parsed_barrier not in ("true", "false"):
            raise ValueError("OSFT_LAUNCH_BARRIER must be true or false")
        osft["launchBarrier"] = parsed_barrier
    if nccl_env := env.get("OSFT_NCCL_ENV"):
        parsed_nccl: dict[str, str] = {}
        for entry in nccl_env.split(","):
            name, separator, value = entry.strip().partition("=")
            if not separator or not name or not value:
                raise ValueError("OSFT_NCCL_ENV entries must be NAME=VALUE pairs")
            if not re.fullmatch(r"(NCCL|CUDA|TORCH)_[A-Z0-9_]+", name):
                raise ValueError(
                    f"OSFT_NCCL_ENV name {name!r} is not an NCCL_/CUDA_/TORCH_ variable"
                )
            parsed_nccl[name] = value
        osft["ncclEnv"] = parsed_nccl
    if jobset_restarts := env.get("OSFT_FAILURE_POLICY_MAX_RESTARTS"):
        try:
            parsed_restarts = int(jobset_restarts)
        except ValueError:
            raise ValueError(
                "OSFT_FAILURE_POLICY_MAX_RESTARTS must be a positive integer"
            ) from None
        if parsed_restarts < 1:
            raise ValueError("OSFT_FAILURE_POLICY_MAX_RESTARTS must be a positive integer")
        osft["failurePolicyMaxRestarts"] = parsed_restarts
    if job_backoff := env.get("OSFT_JOB_BACKOFF_LIMIT"):
        try:
            parsed_backoff = int(job_backoff)
        except ValueError:
            raise ValueError("OSFT_JOB_BACKOFF_LIMIT must be a non-negative integer") from None
        if parsed_backoff < 0:
            raise ValueError("OSFT_JOB_BACKOFF_LIMIT must be a non-negative integer")
        osft["jobBackoffLimit"] = parsed_backoff
    if target_patterns := env.get("OSFT_TARGET_PATTERNS"):
        parsed_patterns = [pattern.strip() for pattern in target_patterns.split(",")]
        parsed_patterns = [pattern for pattern in parsed_patterns if pattern]
        if not parsed_patterns or any(
            not re.fullmatch(r"[A-Za-z0-9_]+\.[A-Za-z0-9_]+", pattern)
            for pattern in parsed_patterns
        ):
            raise ValueError("OSFT_TARGET_PATTERNS must be comma-separated module.weight names")
        osft["targetPatterns"] = ",".join(parsed_patterns)
    if sync_chunk := env.get("OSFT_SYNC_CHUNK_GIB"):
        try:
            parsed_chunk = Decimal(sync_chunk)
        except InvalidOperation:
            raise ValueError("OSFT_SYNC_CHUNK_GIB must be a positive number") from None
        if not parsed_chunk.is_finite() or parsed_chunk <= 0:
            raise ValueError("OSFT_SYNC_CHUNK_GIB must be a positive number")
        osft["syncChunkGib"] = sync_chunk
    if learning_rate := env.get("OSFT_LEARNING_RATE"):
        try:
            parsed_rate = Decimal(learning_rate)
        except InvalidOperation as error:
            raise ValueError("OSFT_LEARNING_RATE must be a positive finite number") from error
        if not parsed_rate.is_finite() or parsed_rate <= 0:
            raise ValueError("OSFT_LEARNING_RATE must be a positive finite number")
        osft["learningRate"] = learning_rate


def model_dns_name(model_id: str) -> str:
    return model_id.rsplit("/", 1)[-1].lower().replace(".", "-")


def raw_checkpoint_prefix(values: dict) -> str:
    model = values["serving"]["modelId"].replace("/", "_")
    return f"{values['osft']['checkpointS3Prefix']}/{model}/"


def configure_model(
    values: dict, env: dict[str, str], mode: str, checkpoint: str, *, run_finetune: bool = False
) -> None:
    serving = values["serving"]
    original = serving["modelId"]
    student = alias(env, "STUDENT_MODEL", "MODEL_ID", original)
    if not HF_MODEL_ID.fullmatch(student) or any(
        part in {".", ".."} for part in student.split("/")
    ):
        raise ValueError("STUDENT_MODEL must be a Hugging Face repository ID")
    model_name = (
        model_dns_name(student) if mode in {"cpu", "gpu"} else student.rsplit("/", 1)[-1].lower()
    )
    if mode in {"cpu", "gpu"} and (len(model_name) > 48 or not K8S_NAME.fullmatch(model_name)):
        raise ValueError("STUDENT_MODEL's short name must be a DNS label up to 48 characters")
    models = values["llm-service"]["models"]
    original_name = original.rsplit("/", 1)[-1].lower()
    require_promoted = mode == "gpu" and (run_finetune or bool(checkpoint))
    models[original_name]["enabled"] = False
    models[model_name] = {**models[original_name], "id": student, "enabled": not require_promoted}
    if mode in {"cpu", "gpu"}:
        configure_vllm_args(models[model_name], env)
    if (temp := _serving_temperature(env)) is not None:
        values["bff"]["ogxTemperature"] = str(temp)
    if env.get("SERVING_MAX_MODEL_LEN"):
        max_len = integer(env, "SERVING_MAX_MODEL_LEN", int(serving["promotedMaxModelLen"]))
        serving["promotedMaxModelLen"] = max_len
        values["ogx-ai"]["models"]["noka-llm"]["maxTokens"] = max_len
        if mode in {"cpu", "gpu"}:
            _set_cli_flag(models[model_name]["args"], "--max-model-len", str(max_len))
    serving.update(
        modelId=student,
        promotedCheckpointUri=checkpoint,
        requirePromotedCheckpoint=require_promoted,
    )
    if checkpoint:
        prefix = f"/models/{student}/osft/"
        destination = urlsplit(checkpoint).path.rstrip("/")
        if not env.get("PROMOTED_CHECKPOINT_URI") and destination.startswith(
            "/" + raw_checkpoint_prefix(values)
        ):
            prefix = "/" + raw_checkpoint_prefix(values)
        if (
            not destination.startswith(prefix)
            or not destination[len(prefix) :]
            or "/" in destination[len(prefix) :]
        ):
            raise ValueError(
                "PROMOTED_CHECKPOINT_URI must select one models/<student>/osft/<checkpoint> prefix"
            )
        serving["promotedCheckpointUri"] = checkpoint.rstrip("/")
    if mode in {"cpu", "gpu"}:
        values["ogx-ai"]["models"]["noka-llm"]["url"] = f"http://{model_name}-vllm:80/v1"


def _set_cli_flag(args: list[str], flag: str, value: str) -> None:
    if flag in args:
        args[args.index(flag) + 1] = value
    else:
        args.extend((flag, value))


def _merge_generation_config(args: list[str], updates: dict[str, object]) -> None:
    if "--override-generation-config" in args:
        index = args.index("--override-generation-config")
        try:
            existing = json.loads(args[index + 1])
        except json.JSONDecodeError:
            raise ValueError(
                "chart values carry an unparseable --override-generation-config"
            ) from None
        if not isinstance(existing, dict):
            raise ValueError("--override-generation-config must be a JSON object")
        existing.update(updates)
        args[index + 1] = json.dumps(existing)
    else:
        args.extend(("--override-generation-config", json.dumps(updates)))


def _serving_temperature(env: dict[str, str]) -> float | None:
    temperature = env.get("SERVING_TEMPERATURE")
    if not temperature:
        return None
    try:
        temp_val = Decimal(temperature)
    except InvalidOperation:
        raise ValueError("SERVING_TEMPERATURE must be numeric") from None
    if not temp_val.is_finite() or not 0 <= temp_val <= 2:
        raise ValueError("SERVING_TEMPERATURE must be between 0 and 2")
    return float(temp_val)


def configure_vllm_args(model: dict, env: dict[str, str]) -> None:
    parser = env.get("SERVING_TOOL_CALL_PARSER")
    penalty = env.get("SERVING_REPETITION_PENALTY")
    temperature = _serving_temperature(env)
    gpu_mem = env.get("SERVING_GPU_MEMORY_UTILIZATION")
    disable_thinking = boolean(env, "SERVING_DISABLE_THINKING", False)
    if not (parser or penalty or temperature is not None or gpu_mem or disable_thinking):
        return
    args = list(model["args"])
    if parser:
        _set_cli_flag(args, "--tool-call-parser", parser)
    if gpu_mem:
        parsed_mem = fraction(env, "SERVING_GPU_MEMORY_UTILIZATION", 0.9)
        _set_cli_flag(args, "--gpu-memory-utilization", str(parsed_mem))
    if disable_thinking:
        args.extend(("--default-chat-template-kwargs", json.dumps({"enable_thinking": False})))
    gen_updates: dict[str, object] = {}
    if temperature is not None:
        gen_updates["temperature"] = temperature
    if penalty:
        try:
            value = Decimal(penalty)
        except InvalidOperation:
            raise ValueError("SERVING_REPETITION_PENALTY must be numeric") from None
        if not value.is_finite() or not 0 < value <= 2:
            raise ValueError("SERVING_REPETITION_PENALTY must be greater than 0 and at most 2")
        gen_updates["repetition_penalty"] = float(value)
    if gen_updates:
        _merge_generation_config(args, gen_updates)
    model["args"] = args


def configure_cpu_dev(values: dict, env: dict[str, str], chart: Path, release: str) -> None:
    serving = values["serving"]
    cpu = serving["cpu"]
    source = public_url(env, "MODEL_URL")
    if source:
        filename = Path(urlsplit(source).path).name
        if not filename.lower().endswith(".gguf"):
            raise ValueError("MODEL_URL must name a GGUF file for cpu-dev")
        cpu.update(modelUrl=source, modelPath=f"/artifacts/models/{filename}")
        cpu["modelRegistry"]["modelName"] = env.get("MODEL_NAME") or Path(filename).stem
    elif not (env.get("STUDENT_MODEL") or env.get("MODEL_ID")):
        demo = load_values([chart / "values-ci.yaml"])["serving"]["cpu"]
        serving["modelId"] = DEMO_CPU_MODEL
        serving["cpu"] = cpu = deep_merge(cpu, demo)
    cpu["ctxSize"] = integer(env, "CTX_SIZE", cpu["ctxSize"])
    service = (
        f"{release}-llama-server" if values["global"]["prefixedServiceNames"] else "llama-server"
    )
    model = values["ogx-ai"]["models"]["noka-llm"]
    model["url"] = f"http://{service}:8080/v1"
    model["maxTokens"] = min(model["maxTokens"], cpu["ctxSize"])


def configure_corpus(values: dict, env: dict[str, str]) -> None:
    corpus = values["corpus"]
    gsma = corpus["gsma"]
    enabled = alias(env, "ENABLE_GSMA", "GSMA_ENABLED", str(gsma["enabled"]).lower())
    gsma["enabled"] = choice("ENABLE_GSMA", enabled.lower(), ("true", "false")) == "true"
    gsma["sources"] = env.get("GSMA_SOURCES") or gsma["sources"]
    gsma["perSource"] = integer(env, "GSMA_PER_SOURCE", gsma["perSource"])
    gsma["threeGppRelease"] = env.get("GSMA_3GPP_RELEASE") or gsma["threeGppRelease"]
    corpus["ogxWaitSeconds"] = integer(env, "OGX_WAIT_SECONDS", corpus["ogxWaitSeconds"])
    bff = values["bff"]
    bff["ogxVectorStoreName"] = env.get("OGX_VECTOR_STORE_NAME") or bff["ogxVectorStoreName"]
    if env.get("BFF_PROMOTED_MAX_OUTPUT_TOKENS"):
        budget = integer(env, "BFF_PROMOTED_MAX_OUTPUT_TOKENS", bff["promotedMaxOutputTokens"])
        if budget >= int(values["serving"]["promotedMaxModelLen"]):
            raise ValueError("BFF_PROMOTED_MAX_OUTPUT_TOKENS must leave room for model input")
        bff["promotedMaxOutputTokens"] = budget
    bff["maxFileSearchCalls"] = str(
        integer(env, "BFF_MAX_FILE_SEARCH_CALLS", int(bff.get("maxFileSearchCalls", 1)))
    )
    embedding = values["embedding"]
    providers = {"inline-cpu": "inline", "vllm-pooling-gpu": "vllm"}
    embedding_mode = choice(
        "EMBEDDING_MODE", env.get("EMBEDDING_MODE", "inline-cpu"), tuple(providers)
    )
    embedding["provider"] = providers[embedding_mode]
    embedding["modelId"] = env.get("EMBEDDING_MODEL") or embedding["modelId"]
    embedding["dimension"] = integer(env, "EMBEDDING_DIMENSION", embedding["dimension"])


def configure_training(
    values: dict, env: dict[str, str], run: bool, mode: str, dataset: str
) -> str:
    teacher_mode = choice(
        "TEACHER_MODE", env.get("TEACHER_MODE", "external"), ("external", "in-cluster")
    )
    external = public_url(env, "TEACHER_API_URL")
    if run and not dataset and teacher_mode == "external" and not external:
        raise ValueError(
            "set TEACHER_API_URL, select TEACHER_MODE=in-cluster, or set DATASET_S3_KEY"
        )
    if teacher_mode == "in-cluster" and external:
        raise ValueError("TEACHER_API_URL requires TEACHER_MODE=external")
    sdg = values["sdg"]
    sdg["enabled"] = False
    sdg["teacher"]["enabled"] = run and not dataset and teacher_mode == "in-cluster"
    sdg["teacherUrl"] = external or sdg["teacherUrl"]
    sdg["teacherModel"] = env.get("TEACHER_MODEL") or sdg["teacherModel"]
    sdg["teacherContextTokens"] = integer(
        env, "SDG_TEACHER_CONTEXT_TOKENS", sdg["teacherContextTokens"], minimum=0
    )
    sdg["teacherTokenBudget"] = integer(
        env, "SDG_TEACHER_TOKEN_BUDGET", sdg["teacherTokenBudget"], minimum=0
    )
    sdg["compactTeacher"] = boolean(env, "SDG_COMPACT_TEACHER", sdg["compactTeacher"])
    sdg["toolConversations"] = boolean(env, "SDG_TOOL_CONVERSATIONS", sdg["toolConversations"])
    sdg["compactTeacherMaxCompletionTokens"] = integer(
        env, "SDG_COMPACT_MAX_COMPLETION_TOKENS", sdg["compactTeacherMaxCompletionTokens"]
    )
    sdg["compactTeacherReasoningEffort"] = choice(
        "SDG_COMPACT_REASONING_EFFORT",
        env.get("SDG_COMPACT_REASONING_EFFORT", sdg["compactTeacherReasoningEffort"]),
        ("", "low", "medium", "high"),
    )
    sdg["compactTeacherResponseFormat"] = choice(
        "SDG_COMPACT_RESPONSE_FORMAT",
        env.get("SDG_COMPACT_RESPONSE_FORMAT", sdg["compactTeacherResponseFormat"]),
        ("json_schema", "json_object"),
    )
    sdg["compactTeacherInstructions"] = env.get(
        "SDG_COMPACT_INSTRUCTIONS", sdg["compactTeacherInstructions"]
    )
    sdg["teacherSecret"] = TEACHER_SECRET if env.get("TEACHER_API_KEY") else ""
    if env.get("TEACHER_GPU_COUNT"):
        teacher_gpus = integer(env, "TEACHER_GPU_COUNT", 2)
        for scope in ("requests", "limits"):
            sdg["teacher"]["resources"][scope]["nvidia.com/gpu"] = str(teacher_gpus)
        sdg["teacher"]["args"] = list(sdg["teacher"]["args"])
        _set_cli_flag(sdg["teacher"]["args"], "--tensor-parallel-size", str(teacher_gpus))
    if teacher_cache := _typed(env, "TEACHER_CACHE_SIZE", STORAGE_QUANTITY):
        sdg["teacher"]["cacheSize"] = teacher_cache
    osft = values["osft"]
    osft["enabled"] = False
    osft["trainJob"]["enabled"] = False
    osft["baseModel"] = values["serving"]["modelId"]
    if reuse := _typed(env, "OSFT_REUSE_CHECKPOINT_RUN_ID", RUN_UUID):
        if not (run and dataset) or osft.get("resumeFromCheckpoint"):
            raise ValueError(
                "OSFT_REUSE_CHECKPOINT_RUN_ID requires fine-tuning with DATASET_S3_KEY and no training resume"
            )
        osft["reuseCheckpointRunId"] = reuse
        # Retry cycles evaluate the reused checkpoint where it lives instead of
        # paying the 12.84 GiB copy (and its S4 headroom) on every attempt.
        if boolean(env, "OSFT_REUSE_CHECKPOINT_IN_PLACE", False):
            osft["reuseCheckpointInPlace"] = True
    if run and dataset:
        osft["trainDataS3Key"] = dataset
    pipelines = values["pipelines"]
    pipelines["enabled"] = run
    pipelines["sdgMaxCompletionsPerPrompt"] = integer(
        env, "SDG_MAX_COMPLETIONS_PER_PROMPT", pipelines["sdgMaxCompletionsPerPrompt"], minimum=0
    )
    if entries := executor_tolerations(env):
        pipelines["executorTolerations"] = entries
    values["mlflow"]["enabled"] = boolean(env, "ENABLE_MLFLOW", run)
    create_rbac = boolean(env, "MLFLOW_CREATE_RBAC", True)
    values["mlflow"]["rbac"]["create"] = create_rbac
    pipelines["rbac"]["create"] = create_rbac
    values["mlflow"]["trackingUrl"] = public_url(
        env, "MLFLOW_TRACKING_URI", values["mlflow"]["trackingUrl"]
    )
    if run and not values["mlflow"]["enabled"]:
        raise ValueError("automatic promotion requires an authorized MLflow registry")
    values["guardrails"]["enabled"] = boolean(env, "ENABLE_GUARDRAILS", True)
    return teacher_mode


def configure_evaluation(
    values: dict, env: dict[str, str], run: bool, lookup: Callable | None = None
) -> None:
    job = values["evals"]["job"]
    job["enabled"] = False
    judge = job["judge"]
    judge["url"] = public_url(env, "EVAL_JUDGE_URL")
    judge["model"] = env.get("EVAL_JUDGE_MODEL", "")
    judge["revision"] = env.get("EVAL_JUDGE_REVISION", "")
    judge["secretName"] = JUDGE_SECRET if env.get("EVAL_JUDGE_API_KEY") else ""
    if run and lookup and not all(judge[field] for field in ("url", "model", "revision")):
        discovered = lookup(job["experimentName"], judge)
        for field, value in discovered.items():
            if not judge[field]:
                judge[field] = value
                if field != "secretName":
                    print(f"Resolved EVAL_JUDGE_{field.upper()}={value}", flush=True)
    if bool(judge["url"]) != bool(judge["model"]):
        raise ValueError("EVAL_JUDGE_URL and EVAL_JUDGE_MODEL must be supplied together")
    if run and not (judge["url"] and judge["model"] and judge["revision"]):
        raise ValueError(
            "fine-tuning requires EVAL_JUDGE_URL, EVAL_JUDGE_MODEL and EVAL_JUDGE_REVISION"
        )
    if (
        run
        and judge["model"].rsplit("/", 1)[-1].lower()
        == values["serving"]["modelId"].rsplit("/", 1)[-1].lower()
    ):
        raise ValueError("the fine-tuning judge must be independent of the student")
    values["pipelines"]["ragasJudge"].update(url=judge["url"], model=judge["model"])


def _typed(env: dict[str, str], option: str, pattern: re.Pattern) -> str:
    value = env.get(option) or ""
    if value and not pattern.fullmatch(value):
        raise ValueError(f"Invalid value for {option}")
    return value


def _eval_image(env: dict[str, str], option: str) -> str:
    image = env.get(option) or ""
    if image and not (PINNED_IMAGE.fullmatch(image) or TAGGED_IMAGE.fullmatch(image)):
        raise ValueError(f"Invalid image reference for {option}")
    return image


def configure_gate(values: dict, env: dict[str, str], namespace: str, *, run: bool = False) -> bool:
    gate = values["pipelines"].setdefault("gate", {})
    url = public_url(env, "EVAL_HUB_URL", gate.get("url", ""))
    provider = env.get("EVAL_HUB_PROVIDER_ID") or gate.get("providerId", "")
    # EvalHub is part of fine-tuning. EVAL_HUB_CREATE defaults to true for
    # that run when no URL is set, and is ignored otherwise, so a normal
    # deploy never provisions an instance.
    requested = boolean(env, "EVAL_HUB_CREATE", True)
    create = requested and run and not url and not provider
    if not url and not provider and not create:
        return False
    if bool(url) != bool(provider):
        raise ValueError("Supply EVAL_HUB_URL and EVAL_HUB_PROVIDER_ID together")
    if url and not url.startswith("https://"):
        raise ValueError("EVAL_HUB_URL must use HTTPS")
    tenant = env.get("EVAL_HUB_NAMESPACE") or gate.get("namespace") or namespace
    name_for_cluster({"EVAL_HUB_NAMESPACE": tenant}, "EVAL_HUB_NAMESPACE", 63)
    mode = choice(
        "PIPELINE_GATE_MODE",
        env.get("PIPELINE_GATE_MODE") or gate.get("mode", "enforce"),
        ("report", "enforce"),
    )
    demo_minimum = integer(
        env,
        "PIPELINE_DEMO_MIN_CORRECT",
        validate_demo_min_correct(gate.get("demoMinCorrect", DEFAULT_DEMO_MIN_CORRECT)),
        minimum=0,
    )
    if not url:
        gate["create"] = True
    gate.update(
        url=url,
        providerId=provider,
        namespace=tenant,
        mode=mode,
        demoMinCorrect=validate_demo_min_correct(demo_minimum),
    )
    return True


def configure_comparison_profile(values: dict, env: dict[str, str]) -> None:
    pipelines = values["pipelines"]
    pipelines["evalQualityProfile"] = choice(
        "EVAL_QUALITY_PROFILE", env.get("EVAL_QUALITY_PROFILE", "strict"), tuple(RUBRICS)
    )
    # Score/gate-only retry path (2026-12-12): reuse another run's three
    # comparison collections instead of re-serving both models on GPU.
    # Pin only a run whose collect-path config (checkpoint, fixtures,
    # collect images) matches — score validates the checkpoint manifest
    # digest and the fixture-answer coverage, but cannot see image drift.
    if reuse_collections := _typed(env, "EVAL_REUSE_COLLECTIONS_RUN_ID", RUN_UUID):
        pipelines["evalReuseCollectionsRunId"] = reuse_collections
    ragas_judge = pipelines.setdefault("ragasJudge", {})
    ragas_judge["maxWorkers"] = integer(
        env, "EVAL_RAGAS_MAX_WORKERS", ragas_judge.get("maxWorkers", 2)
    )
    ragas_judge["strictness"] = integer(
        env, "EVAL_RAGAS_STRICTNESS", ragas_judge.get("strictness", 3)
    )
    # Manifest-frozen partial-evidence floor (2026-12-12): preflight
    # freezes it into inputs.json and the gate rejects a RAGAS metric
    # whose coverage falls below it. Default 1.0 = full evidence.
    ragas_judge["minCoverage"] = fraction(
        env, "EVAL_RAGAS_MIN_COVERAGE", ragas_judge.get("minCoverage", 1.0)
    )
    # Manifest-frozen metric set (2026-12-13): the deployment scores
    # exactly these metrics and the gate accepts evidence for no others.
    # Empty/unset = every supported metric; dropping one is an explicit,
    # auditable acceptance that the judge endpoint cannot produce it.
    ragas_judge["metrics"] = metric_subset(
        env,
        "EVAL_RAGAS_METRICS",
        ",".join(ragas_judge.get("metrics") or []),
    )
    values["osft"]["baseRevision"] = _typed(env, "OSFT_BASE_REVISION", COMMIT_SHA)
    pipelines["evalMcqRevision"] = _typed(env, "EVAL_MCQ_REVISION", COMMIT_SHA)
    pipelines["evalImages"] = {
        key: image for key, option in EVAL_IMAGES.items() if (image := _eval_image(env, option))
    }
    if vllm := pipelines["evalImages"].get("vllm"):
        pipelines["evalVllmImage"] = vllm
    embedding_url = env.get("EVAL_EMBEDDING_URL") or RUN_LOCAL_EMBEDDING
    pipelines.setdefault("evalEmbedding", {}).update(
        url=(
            RUN_LOCAL_EMBEDDING
            if embedding_url == RUN_LOCAL_EMBEDDING
            else public_url(env, "EVAL_EMBEDDING_URL")
        ),
        revision=env.get("EVAL_EMBEDDING_REVISION", ""),
        keySecret=env.get("EVAL_EMBEDDING_SECRET_NAME", ""),
        allowSharedIngress=boolean(
            env,
            "EVAL_ALLOW_SHARED_EMBEDDING_INGRESS",
            (pipelines.get("evalEmbedding") or {}).get("allowSharedIngress", False),
        ),
    )
    rag = pipelines["evalRag"]
    defaults = values["orchestration"]["evalDefaults"]
    rag.update(
        ogxImage=_eval_image(env, "EVAL_OGX_IMAGE"),
        databaseImage=_eval_image(env, "EVAL_PGVECTOR_IMAGE"),
        ogxStorage=_typed(env, "EVAL_OGX_STORAGE", STORAGE_QUANTITY)
        or rag["ogxStorage"]
        or defaults["ogxStorage"],
        databaseStorage=_typed(env, "EVAL_PGVECTOR_STORAGE", STORAGE_QUANTITY)
        or rag["databaseStorage"]
        or defaults["databaseStorage"],
        retrievalProbeQuery=env.get("EVAL_RETRIEVAL_PROBE_QUERY")
        or rag["retrievalProbeQuery"]
        or defaults["retrievalProbeQuery"],
    )
    _configure_eval_gpu_storage(values, env)


def _configure_eval_gpu_storage(values: dict, env: dict[str, str]) -> None:
    base = _typed(env, "EVAL_BASE_GPU_STORAGE", STORAGE_QUANTITY)
    if not base and values["serving"]["device"] == "gpu":
        base = values["orchestration"]["evalDefaults"]["baseGpuStorage"]
    candidate = _typed(env, "EVAL_CANDIDATE_GPU_STORAGE", STORAGE_QUANTITY)
    if not (base or candidate):
        return
    model = model_dns_name(values["serving"]["modelId"])
    base_resources = values["llm-service"]["models"][model]["resources"]
    candidate_resources = deep_merge(base_resources, {})
    for scope in ("requests", "limits"):
        if base:
            base_resources[scope]["ephemeral-storage"] = base
        candidate_resources[scope]["ephemeral-storage"] = candidate or base
    values["pipelines"]["evalCandidateResources"] = candidate_resources


def validate_comparison_profile(values: dict) -> None:
    pipeline = values["pipelines"]
    rag = pipeline["evalRag"]
    required = {
        "OSFT_BASE_REVISION": values["osft"]["baseRevision"],
        "EVAL_MCQ_REVISION": pipeline["evalMcqRevision"],
        "EVAL_EMBEDDING_URL": pipeline["evalEmbedding"]["url"],
        "EVAL_EMBEDDING_REVISION": pipeline["evalEmbedding"]["revision"],
        "EVAL_OGX_IMAGE": rag["ogxImage"],
        "EVAL_PGVECTOR_IMAGE": rag["databaseImage"],
        "EVAL_OGX_STORAGE": rag["ogxStorage"],
        "EVAL_PGVECTOR_STORAGE": rag["databaseStorage"],
        "EVAL_RETRIEVAL_PROBE_QUERY": rag["retrievalProbeQuery"],
    }
    required.update(
        {option: pipeline["evalImages"].get(key) for key, option in EVAL_IMAGES.items()}
    )
    model = model_dns_name(values["serving"]["modelId"])
    base = values["llm-service"]["models"][model]["resources"]
    required["EVAL_BASE_GPU_STORAGE"] = base.get("requests", {}).get("ephemeral-storage")
    if missing := [option for option, value in required.items() if not value]:
        raise ValueError(f"W-03 evaluation profile requires: {', '.join(missing)}")


def validate_evaluation_policy(values: dict, env: dict[str, str], run: bool) -> None:
    try:
        threshold = Decimal(env.get("GATE_COMPOSITE_THRESHOLD") or W03_COMPOSITE_FLOOR)
    except InvalidOperation:
        raise ValueError("GATE_COMPOSITE_THRESHOLD must be numeric") from None
    if threshold != W03_COMPOSITE_FLOOR:
        raise ValueError("GATE_COMPOSITE_THRESHOLD is fixed at 0.70 by noka-three-way-v1")
    if run and values["embedding"]["provider"] != "inline":
        raise ValueError("noka-three-way-v1 fine-tuning uses EMBEDDING_MODE=inline-cpu")
    if run and not values["guardrails"]["enabled"]:
        raise ValueError("noka-three-way-v1 fine-tuning requires guarded RAG evaluation")


def prepare_values(
    chart: Path,
    env: dict[str, str],
    mode: str,
    release: str,
    checkpoint: str,
    *,
    run_finetune: bool = False,
) -> dict:
    paths = [chart / "values.yaml"]
    if mode in OVERLAYS:
        paths.append(chart / OVERLAYS[mode])
    values = load_values(paths)
    global_values = values["global"]
    global_values["imageRegistry"] = env.get("IMAGE_REGISTRY") or global_values["imageRegistry"]
    global_values["imageTag"] = env.get("IMAGE_TAG") or global_values["imageTag"]
    global_values["prefixedServiceNames"] = boolean(
        env, "PREFIXED_SERVICE_NAMES", global_values["prefixedServiceNames"]
    )
    serving = values["serving"]
    serving["hfTokenSecret"] = HF_TOKEN_SECRET
    serving["kserveDeploymentMode"] = choice(
        "KSERVE_DEPLOYMENT_MODE",
        env.get("KSERVE_DEPLOYMENT_MODE", "Standard" if mode == "gpu" else "RawDeployment"),
        ("Standard", "RawDeployment"),
    )
    values.setdefault("orchestration", {})["enabled"] = True
    # OAuth is the default posture: a reconcile used to build its own values
    # and silently deploy the chatbot without per-user barriers. The route
    # host and cluster prerequisites are resolved in checks.configure_auth,
    # which runs against the cluster before any render.
    values["auth"]["enabled"] = boolean(env, "AUTH_ENABLED", True)
    values["auth"]["clientId"] = env.get("AUTH_CLIENT_ID") or "noka"
    if secret_name := env.get("AUTH_SECRET_NAME"):
        values["auth"]["secretName"] = secret_name
    values["ui"]["route"]["enabled"] = boolean(
        env, "UI_ROUTE_ENABLED", values["ui"]["route"]["enabled"]
    )
    if route_host := env.get("UI_ROUTE_HOST"):
        values["ui"]["route"]["host"] = route_host
    if route_timeout := _typed(env, "UI_ROUTE_TIMEOUT", ROUTE_TIMEOUT):
        values["ui"]["route"]["timeout"] = route_timeout
    if env.get("BFF_MODEL_TIMEOUT_SECONDS"):
        values["bff"]["modelTimeoutSeconds"] = str(
            integer(env, "BFF_MODEL_TIMEOUT_SECONDS", int(values["bff"]["modelTimeoutSeconds"]))
        )
    if "BFF_REASONING_EFFORT" in env:
        values["bff"]["ogxReasoningEffort"] = choice(
            "BFF_REASONING_EFFORT",
            env["BFF_REASONING_EFFORT"],
            ("", "low", "medium", "high"),
        )
    if "BFF_VERBOSITY" in env:
        values["bff"]["ogxVerbosity"] = choice(
            "BFF_VERBOSITY",
            env["BFF_VERBOSITY"],
            ("", "low", "medium", "high"),
        )
    if "BFF_EMPTY_COMPLETION_FALLBACK" in env:
        values["bff"]["emptyCompletionFallback"] = choice(
            "BFF_EMPTY_COMPLETION_FALLBACK",
            env["BFF_EMPTY_COMPLETION_FALLBACK"],
            ("", "tools_disabled"),
        )
    if "BFF_CHAT_SYSTEM_PROMPT" in env:
        values["bff"]["chatSystemPrompt"] = env["BFF_CHAT_SYSTEM_PROMPT"]
    if env.get("BFF_MAX_FILE_SEARCH_RESULTS"):
        values["bff"]["maxFileSearchResults"] = str(
            integer(
                env,
                "BFF_MAX_FILE_SEARCH_RESULTS",
                1,
                maximum=FILE_SEARCH_MAX_RESULTS_LIMIT,
            )
        )
    if env.get("BFF_MIN_RELEVANCE"):
        try:
            min_relevance = float(env["BFF_MIN_RELEVANCE"])
        except ValueError:
            raise ValueError("BFF_MIN_RELEVANCE must be a fraction in (0, 1)") from None
        if not 0 < min_relevance < 1:
            raise ValueError("BFF_MIN_RELEVANCE must be a fraction in (0, 1)")
        values["bff"]["minRelevance"] = str(min_relevance)
    if s4_size := _typed(env, "S4_STORAGE_SIZE", STORAGE_QUANTITY):
        values["aws-compatible-storage"]["storage"]["data"]["size"] = s4_size
    if cache_size := _typed(env, "MODEL_CACHE_SIZE", STORAGE_QUANTITY):
        values["llm-service"]["modelCache"]["size"] = cache_size
    values["ogx-ai"]["models"]["noka-llm"]["enabled"] = False
    values["bootstrap"]["bucket"] = env.get("S4_BUCKET") or values["bootstrap"]["bucket"]
    configure_model(values, env, mode, checkpoint, run_finetune=run_finetune)
    if mode == "cpu-dev":
        configure_cpu_dev(values, env, chart, release)
    sync_s4_values(values)
    configure_corpus(values, env)
    return values


def validate_inputs(env: dict[str, str], mode: str, run: bool, checkpoint: str) -> tuple[str, str]:
    if mode != "gpu" and (checkpoint or run):
        raise ValueError("GPU mode is required for fine-tuning or promoted checkpoint serving")
    if mode == "gpu" and checkpoint and run:
        raise ValueError("use either RUN_FINETUNE_PIPELINE or PROMOTED_CHECKPOINT_URI")
    manifest_uri = env.get("CORPUS_MANIFEST_URI", "")
    manifest_sha256 = env.get("CORPUS_MANIFEST_SHA256", "")
    if bool(manifest_uri) != bool(manifest_sha256):
        raise ValueError("supply CORPUS_MANIFEST_URI and CORPUS_MANIFEST_SHA256 together")
    if manifest_sha256 and not SHA256.fullmatch(manifest_sha256):
        raise ValueError("CORPUS_MANIFEST_SHA256 must be a SHA-256 hex digest")
    validate_s3_uri("CORPUS_MANIFEST_URI", manifest_uri)
    validate_s3_uri("PROMOTED_CHECKPOINT_URI", checkpoint)
    return manifest_uri, manifest_sha256.lower()


def resolve(
    root: Path,
    env_file: Path,
    *,
    namespace_override: str | None = None,
    helm_extra_args_override: str | None = None,
    judge_lookup: Callable | None = None,
) -> Config:
    if not env_file.exists() and env_file == Path(".env"):
        env: dict[str, str] = {}
    else:
        env = read_env(env_file)
    if namespace_override is not None:
        env["NAMESPACE"] = namespace_override
    chart = root / "chart"
    mode = choice("DEPLOYMENT_MODE", alias(env, "DEPLOYMENT_MODE", "SERVING_DEVICE", "gpu"), MODES)
    namespace = name_for_cluster(env, "NAMESPACE", 63)
    release = name_for_cluster(env, "HELM_RELEASE", 53)
    run = boolean(env, "RUN_FINETUNE_PIPELINE", False)
    checkpoint = alias(env, "PROMOTED_CHECKPOINT_URI", "SERVING_CHECKPOINT_URI")
    manifest_uri, manifest_sha256 = validate_inputs(env, mode, run, checkpoint)
    dataset = alias(env, "DATASET_S3_KEY", "OSFT_TRAIN_DATA_S3_KEY")
    values = prepare_values(chart, env, mode, release, checkpoint, run_finetune=run)
    profile = choice("GPU_PROFILE", env.get("GPU_PROFILE") or "custom", tuple(GPU_PROFILES))
    if mode == "gpu":
        configure_gpu(values, env, profile)
    teacher_mode = configure_training(values, env, run, mode, dataset)
    lookup = (
        (
            lambda experiment, judge: judge_lookup(
                namespace, env.get("KUBE_CONTEXT", ""), experiment, judge
            )
        )
        if judge_lookup
        else None
    )
    split_gate = configure_gate(values, env, namespace, run=run)
    configure_evaluation(values, env, run and not split_gate, lookup)
    configure_comparison_profile(values, env)
    validate_evaluation_policy(values, env, run and not split_gate)
    pgvector_fields = configure_pgvector(values, env)
    raw_extra_args = (
        env.get("HELM_EXTRA_ARGS", "")
        if helm_extra_args_override is None
        else helm_extra_args_override
    )
    helm_extra_args = parse_helm_extra_args(raw_extra_args)
    return Config(
        namespace=namespace,
        release=release,
        mode=mode,
        values=values,
        secrets=configured_secrets(env, namespace, pgvector_fields),
        required_secrets=() if mode == "compose" else (S4_SECRET, PGVECTOR_SECRET),
        run_finetune=run,
        checkpoint_uri=values["serving"]["promotedCheckpointUri"],
        allow_serving_downtime=boolean(env, "ALLOW_SERVING_DOWNTIME", False),
        gpu_profile=profile,
        gpu_taint_key=env.get("GPU_TAINT_KEY", ""),
        teacher_mode=teacher_mode,
        corpus_custom_dir=local_path(env_file.parent, env, "CORPUS_CUSTOM_DIR", directory=True),
        dataset_s3_key=dataset,
        judge_revision=values["evals"]["job"]["judge"]["revision"],
        corpus_manifest_uri=manifest_uri,
        corpus_manifest_sha256=manifest_sha256,
        kfp_ca_file=local_path(env_file.parent, env, "KFP_CA_FILE", directory=False),
        context=env.get("KUBE_CONTEXT", ""),
        pgvector_fields=pgvector_fields,
        helm_extra_args=helm_extra_args,
    )
