import json
from pathlib import Path

import pytest
import yaml
from noka_cli.config import new_secret, resolve
from noka_pipeline.compile import config_from_values

ROOT = Path(__file__).resolve().parents[3]


def resolve_env(tmp_path: Path, content: str):
    env_file = tmp_path / ".env"
    env_file.write_text(content, encoding="utf-8")
    return resolve(ROOT, env_file)


def test_resolves_gpu_snapshot_with_secret_references(tmp_path):
    config = resolve_env(
        tmp_path,
        """\
DEPLOYMENT_MODE=gpu
STUDENT_MODEL=org/new-student
IMAGE_TAG=testing
GPU_TAINT_KEY=compute.example/gpu
OSFT_LEARNING_RATE=3e-5
OSFT_EPOCHS=6
OSFT_EFFECTIVE_BATCH_SIZE=8
BFF_PROMOTED_MAX_OUTPUT_TOKENS=8192
ENABLE_GSMA=true
GSMA_PER_SOURCE=7
HF_TOKEN='a#token${NOT_EXPANDED}'
S4_ACCESS_KEY=a-specific-access-key
S4_SECRET_KEY=a-specific-secret-key
PGVECTOR_PASSWORD=a-specific-password
""",
    )
    values = config.values
    assert values["global"]["imageTag"] == "testing"
    assert values["osft"]["numNodes"] == 8
    assert values["osft"]["learningRate"] == "3e-5"
    assert values["osft"]["epochs"] == 6
    assert values["osft"]["effectiveBatchSize"] == 8
    assert values["bff"]["promotedMaxOutputTokens"] == 8192
    assert config_from_values(values).rag_profile["bff_max_output_tokens"] == 8192
    assert values["osft"]["baseModel"] == "org/new-student"
    assert values["serving"]["kserveDeploymentMode"] == "Standard"
    assert values["llm-service"]["models"]["new-student"]["enabled"] is True
    assert values["llm-service"]["models"]["gpt-oss-20b"]["enabled"] is False
    assert values["serving"]["requirePromotedCheckpoint"] is False
    assert values["corpus"]["gsma"]["perSource"] == 7
    assert values["corpus"]["gsma"]["enabled"] is True
    assert any(taint["key"] == "compute.example/gpu" for taint in values["osft"]["tolerations"])
    assert values["serving"]["hfTokenSecret"] == "hf-token"
    serialized = yaml.safe_dump(values)
    assert "a-specific" not in serialized
    assert "rag_password" not in serialized
    assert "s4secret" not in serialized
    secrets = {secret["metadata"]["name"]: secret["stringData"] for secret in config.secrets}
    assert secrets["hf-token"]["HF_TOKEN"] == "a#token${NOT_EXPANDED}"
    assert secrets["s4-credentials"]["AWS_ACCESS_KEY_ID"] == "a-specific-access-key"
    assert secrets["pgvector"]["password"] == "a-specific-password"


def test_explicit_uri_uses_exact_model_prefix(tmp_path):
    config = resolve_env(
        tmp_path,
        """\
SERVING_DEVICE=gpu
SERVING_CHECKPOINT_URI=s3://noka-artifacts/models/openai/gpt-oss-20b/osft/previous/
""",
    )
    assert config.checkpoint_uri.endswith("/previous")
    assert not config.run_finetune
    with pytest.raises(ValueError, match="models/<student>/osft/"):
        resolve_env(
            tmp_path,
            "SERVING_DEVICE=gpu\nSERVING_CHECKPOINT_URI=s3://noka-artifacts/models/wrong/osft/old\n",
        )


def test_dotted_student_name_keeps_model_id_and_uses_dns_label(tmp_path):
    config = resolve_env(tmp_path, "DEPLOYMENT_MODE=gpu\nSTUDENT_MODEL=Qwen/Qwen3-1.7B\n")
    values = config.values
    assert values["llm-service"]["models"]["qwen3-1-7b"]["id"] == "Qwen/Qwen3-1.7B"
    assert values["ogx-ai"]["models"]["noka-llm"]["url"] == "http://qwen3-1-7b-vllm:80/v1"
    assert config_from_values(values).base_model == "Qwen/Qwen3-1.7B"


def test_configured_repetition_penalty_reaches_serving_and_evaluation(tmp_path):
    config = resolve_env(
        tmp_path,
        "DEPLOYMENT_MODE=gpu\nSERVING_REPETITION_PENALTY=1.1\nSERVING_DISABLE_THINKING=true\n",
    )
    serving = config.values["llm-service"]["models"]["gpt-oss-20b"]["args"]
    evaluation = config_from_values(config.values).vllm_args
    for args in (serving, evaluation):
        assert args.count("--override-generation-config") == 1
        override = args[args.index("--override-generation-config") + 1]
        assert json.loads(override) == {"temperature": 0, "repetition_penalty": 1.1}
        template = args[args.index("--default-chat-template-kwargs") + 1]
        assert json.loads(template) == {"enable_thinking": False}


@pytest.mark.parametrize(
    ("env", "error"),
    [
        ("HF_TOKEN=x\nHF_TOKEN=y\n", "defined more than once"),
        ("HF_TOKEN='unterminated", "invalid .env assignment"),
        ("DEPLOYMENT_MODE=gpu\nSERVING_DEVICE=cpu\n", "must agree"),
        ("S4_ACCESS_KEY=one\n", "must be supplied together"),
        ("CORPUS_MANIFEST_URI=s3://bucket/object\n", "together"),
        ("EVAL_JUDGE_URL=https://judge.invalid/?token=one\n", "without inline credentials"),
        ("SERVING_REPETITION_PENALTY=nan\n", "SERVING_REPETITION_PENALTY"),
        ("DEPLOYMENT_MODE=gpu\nOSFT_LEARNING_RATE=0\n", "OSFT_LEARNING_RATE"),
    ],
)
def test_invalid_env_fails_without_echoing_value(tmp_path, env, error):
    with pytest.raises(ValueError, match=error):
        resolve_env(tmp_path, env)


def test_cpu_dev_defaults_to_existing_small_gguf(tmp_path):
    config = resolve_env(tmp_path, "DEPLOYMENT_MODE=cpu-dev\n")
    assert not config.values["serving"]["requirePromotedCheckpoint"]
    assert not config.values["mlflow"]["enabled"]
    assert config.values["serving"]["cpu"]["modelUrl"].endswith(".gguf")
    assert not config.values["llm-service"]["enabled"]
    assert config.values["embedding"]["provider"] == "inline"


def test_auth_is_the_default_posture_and_opt_out_with_one_flag(tmp_path):
    config = resolve_env(tmp_path, "DEPLOYMENT_MODE=gpu\n")
    assert config.values["auth"]["enabled"] is True
    assert config.values["auth"]["clientId"] == "noka"

    custom = resolve_env(tmp_path, "DEPLOYMENT_MODE=gpu\nAUTH_CLIENT_ID=noka-custom\n")
    assert custom.values["auth"]["clientId"] == "noka-custom"

    opted_out = resolve_env(tmp_path, "DEPLOYMENT_MODE=gpu\nAUTH_ENABLED=false\n")
    assert opted_out.values["auth"]["enabled"] is False


def test_backing_credentials_can_be_generated_only_for_bundled_services(tmp_path):
    config = resolve_env(tmp_path, "DEPLOYMENT_MODE=cpu-dev\n")
    assert not config.secrets
    first = new_secret(config, "s4-credentials")
    second = new_secret(config, "s4-credentials")
    assert (
        first["stringData"]["AWS_SECRET_ACCESS_KEY"]
        != second["stringData"]["AWS_SECRET_ACCESS_KEY"]
    )
    assert new_secret(config, "pgvector")["stringData"]["password"]
    assert new_secret(config, "unknown") is None
    external = resolve_env(tmp_path, "DEPLOYMENT_MODE=cpu-dev\nPGVECTOR_HOST=db.internal\n")
    assert not external.values["pgvector"]["enabled"]
    assert new_secret(external, "pgvector") is None


def test_reshard_all_blocks_is_opt_in(tmp_path):
    config = resolve_env(tmp_path, "DEPLOYMENT_MODE=gpu\n")
    assert config.values["osft"]["reshardAllBlocks"] is False
    config = resolve_env(tmp_path, "DEPLOYMENT_MODE=gpu\nOSFT_RESHARD_ALL_BLOCKS=true\n")
    assert config.values["osft"]["reshardAllBlocks"] is True


def test_rank0_memory_threshold_is_optional_and_validated(tmp_path):
    config = resolve_env(tmp_path, "DEPLOYMENT_MODE=gpu\n")
    assert (
        "rank0MinNodeMemoryGib" not in config.values["osft"]
        or not config.values["osft"]["rank0MinNodeMemoryGib"]
    )
    config = resolve_env(
        tmp_path,
        "DEPLOYMENT_MODE=gpu\nOSFT_RANK0_MIN_NODE_MEMORY_GIB=45\n",
    )
    assert config.values["osft"]["rank0MinNodeMemoryGib"] == "45"
    with pytest.raises(ValueError, match="OSFT_RANK0_MIN_NODE_MEMORY_GIB"):
        resolve_env(tmp_path, "DEPLOYMENT_MODE=gpu\nOSFT_RANK0_MIN_NODE_MEMORY_GIB=zero\n")
    with pytest.raises(ValueError, match="OSFT_RANK0_MIN_NODE_MEMORY_GIB"):
        resolve_env(tmp_path, "DEPLOYMENT_MODE=gpu\nOSFT_RANK0_MIN_NODE_MEMORY_GIB=0\n")


def test_rank_coordination_knobs_are_optional_and_validated(tmp_path):
    config = resolve_env(tmp_path, "DEPLOYMENT_MODE=gpu\n")
    osft = config.values["osft"]
    assert not osft.get("rankCoordTimeoutSeconds")
    assert not osft.get("rankCoordPort")
    assert osft["launchBarrier"] is True
    config = resolve_env(
        tmp_path,
        """\
DEPLOYMENT_MODE=gpu
OSFT_RANK_COORD_TIMEOUT_SECONDS=900
OSFT_RANK_COORD_PORT=29601
OSFT_LAUNCH_BARRIER=false
""",
    )
    osft = config.values["osft"]
    assert osft["rankCoordTimeoutSeconds"] == "900"
    assert osft["rankCoordPort"] == "29601"
    assert osft["launchBarrier"] == "false"
    for bad in ("zero", "0"):
        with pytest.raises(ValueError, match="OSFT_RANK_COORD_TIMEOUT_SECONDS"):
            resolve_env(tmp_path, f"DEPLOYMENT_MODE=gpu\nOSFT_RANK_COORD_TIMEOUT_SECONDS={bad}\n")
    with pytest.raises(ValueError, match="OSFT_RANK_COORD_PORT"):
        resolve_env(tmp_path, "DEPLOYMENT_MODE=gpu\nOSFT_RANK_COORD_PORT=99999\n")
    with pytest.raises(ValueError, match="OSFT_LAUNCH_BARRIER"):
        resolve_env(tmp_path, "DEPLOYMENT_MODE=gpu\nOSFT_LAUNCH_BARRIER=maybe\n")


def test_nccl_env_passthrough_is_validated(tmp_path):
    config = resolve_env(tmp_path, "DEPLOYMENT_MODE=gpu\n")
    assert not config.values["osft"].get("ncclEnv")
    config = resolve_env(
        tmp_path,
        "DEPLOYMENT_MODE=gpu\nOSFT_NCCL_ENV=NCCL_SOCKET_RETRY_CNT=600, CUDA_MODULE_LOADING=LAZY\n",
    )
    assert config.values["osft"]["ncclEnv"] == {
        "NCCL_SOCKET_RETRY_CNT": "600",
        "CUDA_MODULE_LOADING": "LAZY",
    }
    for bad in ("NCCL_SOCKET_RETRY_CNT", "SOME_OTHER_ENV=1", "NCCL_X=,NCCL_Y=2"):
        with pytest.raises(ValueError, match="OSFT_NCCL_ENV"):
            resolve_env(tmp_path, f"DEPLOYMENT_MODE=gpu\nOSFT_NCCL_ENV={bad}\n")


def test_failure_policy_restarts_are_optional_and_validated(tmp_path):
    config = resolve_env(tmp_path, "DEPLOYMENT_MODE=gpu\n")
    assert not config.values["osft"].get("failurePolicyMaxRestarts")
    assert not config.values["osft"].get("jobBackoffLimit")
    config = resolve_env(
        tmp_path,
        "DEPLOYMENT_MODE=gpu\nOSFT_FAILURE_POLICY_MAX_RESTARTS=3\nOSFT_JOB_BACKOFF_LIMIT=0\n",
    )
    assert config.values["osft"]["failurePolicyMaxRestarts"] == 3
    assert config.values["osft"]["jobBackoffLimit"] == 0
    for bad in ("zero", "0", "-1"):
        with pytest.raises(ValueError, match="OSFT_FAILURE_POLICY_MAX_RESTARTS"):
            resolve_env(tmp_path, f"DEPLOYMENT_MODE=gpu\nOSFT_FAILURE_POLICY_MAX_RESTARTS={bad}\n")
    with pytest.raises(ValueError, match="OSFT_JOB_BACKOFF_LIMIT"):
        resolve_env(tmp_path, "DEPLOYMENT_MODE=gpu\nOSFT_JOB_BACKOFF_LIMIT=-1\n")


def test_target_patterns_are_optional_and_validated(tmp_path):
    config = resolve_env(tmp_path, "DEPLOYMENT_MODE=gpu\n")
    assert not config.values["osft"].get("targetPatterns")
    config = resolve_env(
        tmp_path,
        "DEPLOYMENT_MODE=gpu\nOSFT_TARGET_PATTERNS=self_attn.q_proj, self_attn.v_proj\n",
    )
    assert config.values["osft"]["targetPatterns"] == "self_attn.q_proj,self_attn.v_proj"
    for bad in ("q_proj", "self_attn..q_proj", ","):
        with pytest.raises(ValueError, match="OSFT_TARGET_PATTERNS"):
            resolve_env(tmp_path, f"DEPLOYMENT_MODE=gpu\nOSFT_TARGET_PATTERNS={bad}\n")


def test_sync_chunk_gib_is_optional_and_validated(tmp_path):
    config = resolve_env(tmp_path, "DEPLOYMENT_MODE=gpu\n")
    assert not config.values["osft"].get("syncChunkGib")
    config = resolve_env(tmp_path, "DEPLOYMENT_MODE=gpu\nOSFT_SYNC_CHUNK_GIB=2\n")
    assert config.values["osft"]["syncChunkGib"] == "2"
    for bad in ("zero", "0", "-1"):
        with pytest.raises(ValueError, match="OSFT_SYNC_CHUNK_GIB"):
            resolve_env(tmp_path, f"DEPLOYMENT_MODE=gpu\nOSFT_SYNC_CHUNK_GIB={bad}\n")


@pytest.mark.parametrize(
    ("overrides", "nodes", "memory_request", "memory_limit"),
    [
        ("", 8, "52Gi", "56Gi"),
        ("GPU_PROFILE=a100-80gb\n", 4, "80Gi", "80Gi"),
        ("OSFT_NUM_NODES=1\nOSFT_MEMORY_REQUEST=24Gi\nOSFT_MEMORY_LIMIT=32Gi\n", 1, "24Gi", "32Gi"),
    ],
)
def test_osft_defaults_and_overrides(tmp_path, overrides, nodes, memory_request, memory_limit):
    osft = resolve_env(tmp_path, f"SERVING_DEVICE=gpu\n{overrides}").values["osft"]
    assert osft["numNodes"] == nodes
    assert osft["resources"]["requests"]["memory"] == memory_request
    assert osft["resources"]["limits"]["memory"] == memory_limit


def test_eval_and_rbac_defaults(tmp_path):
    values = resolve_env(tmp_path, "SERVING_DEVICE=gpu\n").values
    pipeline = values["pipelines"]
    compiled = config_from_values(values)
    assert compiled.embedding_url == "run-local"
    assert pipeline["evalQualityProfile"] == "strict"
    assert pipeline["sdgMaxCompletionsPerPrompt"] == 0
    assert pipeline["evalRag"]["ogxStorage"] == pipeline["evalRag"]["databaseStorage"] == "10Gi"
    assert pipeline["evalRag"]["retrievalProbeQuery"]
    assert compiled.vllm_resources["requests"]["ephemeral-storage"] == "40Gi"
    assert compiled.candidate_resources["limits"]["ephemeral-storage"] == "40Gi"
    assert pipeline["rbac"]["create"]
    assert values["mlflow"]["rbac"]["create"]

    values = resolve_env(
        tmp_path, "SERVING_DEVICE=gpu\nMLFLOW_CREATE_RBAC=false\nSDG_MAX_COMPLETIONS_PER_PROMPT=2\n"
    ).values
    assert not values["pipelines"]["rbac"]["create"]
    assert not values["mlflow"]["rbac"]["create"]
    assert values["pipelines"]["sdgMaxCompletionsPerPrompt"] == 2


def test_example_defaults_and_overrides():
    config = resolve(ROOT, ROOT / ".env.example", namespace_override="override")
    assert config.namespace == "override"
    assert config.mode == "gpu"
    assert config.gpu_profile == "custom"
    assert not config.run_finetune
    assert config.values["serving"]["requirePromotedCheckpoint"] is False
    assert config.values["llm-service"]["models"]["gpt-oss-20b"]["enabled"] is True
    assert config.values["auth"]["enabled"] is True
    assert config.values["guardrails"]["enabled"] is True
    assert config.values["mlflow"]["rbac"]["create"] is True
    assert config.values["pipelines"]["rbac"]["create"] is True
    assert config.values["osft"]["nodeSelector"] == {}
    assert config.helm_extra_args == ()
    assert not config.values["pipelines"].get("gate", {}).get("create")


def test_quickstart_defaults_without_env_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = resolve(ROOT, Path(".env"))
    assert config.mode == "gpu"
    assert config.gpu_profile == "custom"
    assert config.values["auth"]["enabled"] is True
    assert config.values["guardrails"]["enabled"] is True
    assert config.values["mlflow"]["rbac"]["create"] is True
    assert config.values["serving"]["requirePromotedCheckpoint"] is False
    assert config.values["llm-service"]["models"]["gpt-oss-20b"]["enabled"] is True
    assert not config.values["pipelines"].get("gate", {}).get("create")


def test_gpu_checkpoint_and_finetune_require_promoted_checkpoint(tmp_path):
    ckpt = resolve_env(
        tmp_path,
        "SERVING_DEVICE=gpu\nSERVING_CHECKPOINT_URI=s3://noka-artifacts/models/openai/gpt-oss-20b/osft/c1\n",
    )
    assert ckpt.values["serving"]["requirePromotedCheckpoint"] is True
    assert ckpt.values["llm-service"]["models"]["gpt-oss-20b"]["enabled"] is False

    ft = resolve_env(
        tmp_path,
        "SERVING_DEVICE=gpu\nRUN_FINETUNE_PIPELINE=true\nDATASET_S3_KEY=sdg/data.jsonl\n",
    )
    assert ft.values["serving"]["requirePromotedCheckpoint"] is True
    assert ft.values["llm-service"]["models"]["gpt-oss-20b"]["enabled"] is False
    assert ft.values["pipelines"]["gate"]["create"] is True


def test_eval_hub_create_does_not_provision_without_finetune(tmp_path):
    config = resolve_env(tmp_path, "SERVING_DEVICE=gpu\nEVAL_HUB_CREATE=true\n")
    assert not config.values["pipelines"].get("gate", {}).get("create")


def test_guardrails_enabled_by_default_across_cluster_modes(tmp_path):
    for mode in ("gpu", "cpu", "cpu-dev"):
        config = resolve_env(tmp_path, f"SERVING_DEVICE={mode}\n")
        assert config.values["guardrails"]["enabled"] is True
    disabled = resolve_env(tmp_path, "SERVING_DEVICE=cpu\nENABLE_GUARDRAILS=false\n")
    assert disabled.values["guardrails"]["enabled"] is False


def test_helm_extra_args_from_env_and_cli_override(tmp_path):
    config = resolve_env(
        tmp_path,
        'HELM_EXTRA_ARGS="--set ui.replicas=2 --set bff.ogxReasoningEffort=low"\n',
    )
    assert config.helm_extra_args == (
        "--set",
        "ui.replicas=2",
        "--set",
        "bff.ogxReasoningEffort=low",
    )

    env_file = tmp_path / ".env"
    overridden = resolve(ROOT, env_file, helm_extra_args_override="--set ui.replicas=3")
    assert overridden.helm_extra_args == ("--set", "ui.replicas=3")

    with pytest.raises(ValueError, match="HELM_EXTRA_ARGS"):
        resolve_env(tmp_path, 'HELM_EXTRA_ARGS="--set ui.replicas=\'2"\n')


def test_additional_env_overrides(tmp_path):
    config = resolve_env(
        tmp_path,
        """\
AUTH_SECRET_NAME=custom-oauth-secret
UI_ROUTE_HOST=noka.apps.example.com
UI_ROUTE_ENABLED=false
UI_ROUTE_TIMEOUT=30m
BFF_MODEL_TIMEOUT_SECONDS=1200
BFF_REASONING_EFFORT=low
BFF_VERBOSITY=high
BFF_EMPTY_COMPLETION_FALLBACK=
BFF_CHAT_SYSTEM_PROMPT="Custom NOC prompt."
BFF_MAX_FILE_SEARCH_RESULTS=20
BFF_MIN_RELEVANCE=0.7
SERVING_MAX_MODEL_LEN=16384
SERVING_GPU_MEMORY_UTILIZATION=0.85
SERVING_TEMPERATURE=0.2
S4_STORAGE_SIZE=100Gi
MODEL_CACHE_SIZE=80Gi
TEACHER_GPU_COUNT=4
TEACHER_CACHE_SIZE=120Gi
""",
    )
    values = config.values
    assert values["auth"]["secretName"] == "custom-oauth-secret"
    assert values["ui"]["route"]["host"] == "noka.apps.example.com"
    assert values["ui"]["route"]["enabled"] is False
    assert values["ui"]["route"]["timeout"] == "30m"
    assert values["bff"]["modelTimeoutSeconds"] == "1200"
    assert values["bff"]["ogxReasoningEffort"] == "low"
    assert values["bff"]["ogxVerbosity"] == "high"
    assert values["bff"]["emptyCompletionFallback"] == ""
    assert values["bff"]["chatSystemPrompt"] == "Custom NOC prompt."
    assert values["bff"]["maxFileSearchResults"] == "20"
    assert values["bff"]["minRelevance"] == "0.7"
    assert values["bff"]["ogxTemperature"] == "0.2"
    assert values["serving"]["promotedMaxModelLen"] == 16384
    assert values["ogx-ai"]["models"]["noka-llm"]["maxTokens"] == 16384
    model_args = values["llm-service"]["models"]["gpt-oss-20b"]["args"]
    assert model_args[model_args.index("--max-model-len") + 1] == "16384"
    assert model_args[model_args.index("--gpu-memory-utilization") + 1] == "0.85"
    override = model_args[model_args.index("--override-generation-config") + 1]
    base_values = yaml.safe_load((ROOT / "chart" / "values.yaml").read_text(encoding="utf-8"))
    base_args = base_values["llm-service"]["models"]["gpt-oss-20b"]["args"]
    expected_override = json.loads(base_args[base_args.index("--override-generation-config") + 1])
    expected_override["temperature"] = 0.2
    assert json.loads(override) == expected_override
    assert values["aws-compatible-storage"]["storage"]["data"]["size"] == "100Gi"
    assert values["llm-service"]["modelCache"]["size"] == "80Gi"
    teacher = values["sdg"]["teacher"]
    assert teacher["resources"]["requests"]["nvidia.com/gpu"] == "4"
    assert teacher["resources"]["limits"]["nvidia.com/gpu"] == "4"
    assert teacher["args"][teacher["args"].index("--tensor-parallel-size") + 1] == "4"
    assert teacher["cacheSize"] == "120Gi"

    with pytest.raises(ValueError, match="SERVING_TEMPERATURE"):
        resolve_env(tmp_path, "SERVING_TEMPERATURE=3\n")
    with pytest.raises(ValueError, match="SERVING_GPU_MEMORY_UTILIZATION"):
        resolve_env(tmp_path, "SERVING_GPU_MEMORY_UTILIZATION=1.5\n")
    with pytest.raises(ValueError, match="BFF_REASONING_EFFORT"):
        resolve_env(tmp_path, "BFF_REASONING_EFFORT=extreme\n")
    with pytest.raises(ValueError, match="BFF_VERBOSITY"):
        resolve_env(tmp_path, "BFF_VERBOSITY=extreme\n")
    with pytest.raises(ValueError, match="BFF_EMPTY_COMPLETION_FALLBACK"):
        resolve_env(tmp_path, "BFF_EMPTY_COMPLETION_FALLBACK=invalid\n")
    with pytest.raises(ValueError, match="BFF_MAX_FILE_SEARCH_RESULTS"):
        resolve_env(tmp_path, "BFF_MAX_FILE_SEARCH_RESULTS=many\n")
    with pytest.raises(ValueError, match="BFF_MAX_FILE_SEARCH_RESULTS"):
        resolve_env(tmp_path, "BFF_MAX_FILE_SEARCH_RESULTS=0\n")
    with pytest.raises(ValueError, match="BFF_MIN_RELEVANCE"):
        resolve_env(tmp_path, "BFF_MIN_RELEVANCE=not-a-number\n")
    with pytest.raises(ValueError, match="BFF_MIN_RELEVANCE"):
        resolve_env(tmp_path, "BFF_MIN_RELEVANCE=1.5\n")
    with pytest.raises(ValueError, match="BFF_MAX_FILE_SEARCH_RESULTS"):
        resolve_env(tmp_path, "BFF_MAX_FILE_SEARCH_RESULTS=51\n")
    with pytest.raises(ValueError, match="UI_ROUTE_TIMEOUT"):
        resolve_env(tmp_path, "UI_ROUTE_TIMEOUT=forever\n")
    with pytest.raises(ValueError, match="S4_STORAGE_SIZE"):
        resolve_env(tmp_path, "S4_STORAGE_SIZE=big\n")
