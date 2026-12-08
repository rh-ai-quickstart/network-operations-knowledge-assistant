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
    assert values["osft"]["numNodes"] == 1
    assert values["osft"]["learningRate"] == "3e-5"
    assert values["osft"]["epochs"] == 6
    assert values["osft"]["effectiveBatchSize"] == 8
    assert values["bff"]["promotedMaxOutputTokens"] == 8192
    assert config_from_values(values).rag_profile["bff_max_output_tokens"] == 8192
    assert values["osft"]["baseModel"] == "org/new-student"
    assert values["serving"]["kserveDeploymentMode"] == "Standard"
    assert values["llm-service"]["models"]["new-student"]["enabled"] is False
    assert values["llm-service"]["models"]["gpt-oss-20b"]["enabled"] is False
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
        override = args[args.index("--override-generation-config") + 1]
        assert json.loads(override) == {"repetition_penalty": 1.1}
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
