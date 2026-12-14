from unittest.mock import Mock

import pytest
from botocore.exceptions import ClientError
from common.telecom_gate import BENCHMARK_ID, SAMPLE_COUNT
from evals import base_score_cache


def test_cache_key_includes_adapter_and_serving_configuration():
    candidate = {"base_model": "foundation", "base_revision": "revision"}
    provider = {
        "resource": {"id": "provider"},
        "benchmarks": [{"id": BENCHMARK_ID}],
        "runtime": {"k8s": {"image": f"adapter@sha256:{'a' * 64}"}},
    }
    serving = {"image": "vllm:1", "args": ["--max-model-len", "1024"]}

    key = base_score_cache.cache_key(candidate, provider, serving)

    assert key == base_score_cache.cache_key(
        candidate, provider, {"args": serving["args"], "image": serving["image"]}
    )
    assert key != base_score_cache.cache_key(candidate, provider, {**serving, "image": "vllm:2"})
    assert key != base_score_cache.cache_key(candidate, provider, {**serving, "args": []})
    provider["runtime"]["k8s"]["image"] = "adapter:latest"
    with pytest.raises(ValueError, match="digest-pinned"):
        base_score_cache.cache_key(candidate, provider, serving)


def test_save_base_reuses_score_that_won_conditional_write(monkeypatch):
    client = Mock()
    settings = Mock(bucket="artifacts")
    monkeypatch.setattr(base_score_cache, "S4Settings", Mock(from_env=Mock(return_value=settings)))
    monkeypatch.setattr(base_score_cache, "s4_client", Mock(return_value=client))
    client.put_object.side_effect = ClientError({"Error": {"Code": "412"}}, "PutObject")
    score = {
        "job_id": "attempt",
        "phase": "base",
        "correct_count": 0,
        "sample_count": SAMPLE_COUNT,
        "accuracy": 0,
    }
    winner = {**score, "job_id": "winner", "cache_key": "base.json"}
    read_score = Mock(return_value=winner)
    monkeypatch.setattr(base_score_cache, "read_score", read_score)

    assert base_score_cache.save_base(score, "base.json") == winner
    assert client.put_object.call_args.kwargs["IfNoneMatch"] == "*"
    read_score.assert_called_once_with(client, "artifacts", "base.json")
