import json
from pathlib import Path
from unittest.mock import Mock

import pytest
from noka_cli.cluster import UpError
from noka_cli.config import resolve
from noka_cli.judge_discovery import GATEWAY_ENDPOINT_GET, _gateway_identity

ROOT = Path(__file__).resolve().parents[3]
GATEWAY = "https://rh-ai.example.test"
MODEL = "llama-scout-17b"
JUDGE_URL = f"{GATEWAY}/mlflow/gateway/mlflow/v1"
JUDGE_REVISION = "mlflow-gateway:judge-id:1234"


def test_gateway_identity_uses_the_registered_correctness_model():
    client = Mock()
    client._request.side_effect = [
        {
            "scorers": [
                {
                    "scorer_name": "correctness",
                    "serialized_scorer": json.dumps(
                        {"builtin_scorer_pydantic_data": {"model": f"openai:/{MODEL}"}}
                    ),
                }
            ],
        },
        {"endpoint": {"name": MODEL, "endpoint_id": "judge-id", "last_updated_at": 1234}},
    ]

    assert _gateway_identity(
        client, GATEWAY, "noka-evals", {"url": "", "model": "", "revision": ""}
    ) == {"url": JUDGE_URL, "model": MODEL, "revision": JUDGE_REVISION}
    client._request.assert_called_with("GET", GATEWAY_ENDPOINT_GET, params={"name": MODEL})


def test_endpoint_metadata_is_required():
    client = Mock()
    client._request.return_value = {"endpoint": {"name": MODEL}}
    with pytest.raises(UpError, match="no versioned endpoint"):
        _gateway_identity(
            client, GATEWAY, "noka-evals", {"url": "", "model": MODEL, "revision": ""}
        )


def test_preflight_config_preserves_explicit_judge_fields(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text(
        f"DEPLOYMENT_MODE=gpu\nRUN_FINETUNE_PIPELINE=true\nEVAL_HUB_CREATE=false\n"
        f"DATASET_S3_KEY=dataset.jsonl\n"
        f"EVAL_JUDGE_MODEL={MODEL}\nEVAL_JUDGE_REVISION=explicit-revision\n"
    )
    lookup = Mock(
        return_value={
            "url": JUDGE_URL,
            "model": "unused",
            "revision": JUDGE_REVISION,
            "secretName": "eval-judge-key",
        }
    )
    config = resolve(ROOT, env_file, judge_lookup=lookup)
    judge = config.values["evals"]["job"]["judge"]
    assert judge["url"] == JUDGE_URL
    assert judge["model"] == MODEL
    assert judge["revision"] == config.judge_revision == "explicit-revision"
    assert judge["secretName"] == "eval-judge-key"

    with env_file.open("a") as stream:
        stream.write(f"EVAL_JUDGE_URL={JUDGE_URL}\n")
    lookup.reset_mock()
    resolve(ROOT, env_file, judge_lookup=lookup)
    lookup.assert_not_called()
