"""Operator-facing failure reporting across the evals entrypoints.

A failed eval step must be debuggable from the pod logs alone: the
``main()`` handlers print the (redacted) exception message instead of only
the exception type, and the redaction keeps credentials out of those logs.
"""

import json
from uuid import uuid4

from evals import collect, pipeline_inputs, score
from evals.pipeline_inputs import sanitized_error_message

VALID_BUDGET = {"nvidia.com/gpu": 1, "ephemeral-storage": "32Gi"}
RAG_PROFILE = {
    "database_image": "db",
    "ogx_image": "ogx",
    "guardrails_url": "http://guardrails",
    "guardrails_config_id": "cfg",
    "embedding_model": "sentence-transformers/x",
    "ogx_storage": "10Gi",
    "database_storage": "10Gi",
    "database_secret": "secret",
    "retrieval_probe_query": "probe",
    "bff_resources": {"cpu": "1"},
    "ogx_resources": {"cpu": "1"},
    "database_resources": {"cpu": "1"},
    "embedding_dimension": 384,
    "bff_model_timeout_seconds": 60,
    "bff_max_output_tokens": 512,
    "bff_max_tool_calls": "1",
}


def test_sanitized_error_message_redacts_credentials():
    error = RuntimeError(
        "GET http://judge/v1 failed\n api_key=sk-abc123def456ghi789 "
        'Authorization: Bearer AbCdEf123456 token="hunter-two"'
    )

    message = sanitized_error_message(error)

    assert "sk-abc123def456ghi789" not in message
    assert "AbCdEf123456" not in message
    assert "hunter-two" not in message
    assert "GET http://judge/v1 failed" in message
    assert "\n" not in message


def test_sanitized_error_message_is_length_capped():
    assert (
        len(sanitized_error_message(ValueError("boom " * 1000)))
        <= pipeline_inputs.ERROR_MESSAGE_LIMIT
    )


def test_collect_failure_includes_the_exception_message(capsys, tmp_path):
    missing = tmp_path / "missing.json"

    code = collect.main(
        [
            "--leg",
            "base",
            "--inputs",
            str(missing),
            "--endpoints",
            str(missing),
            "--output-dir",
            str(tmp_path / "out"),
        ]
    )

    assert code == 1
    captured = capsys.readouterr().err
    assert "Collection failed for base (FileNotFoundError)" in captured
    assert "missing.json" in captured


def test_score_failure_includes_the_exception_message(capsys, tmp_path):
    missing = tmp_path / "missing.json"

    code = score.main(
        [
            "--inputs",
            str(missing),
            "--candidate",
            str(missing),
            "--base",
            str(missing),
            "--osft",
            str(missing),
            "--osft-rag",
            str(missing),
            "--output-dir",
            str(tmp_path / "out"),
        ]
    )

    assert code == 1
    captured = capsys.readouterr().err
    assert "Scoring failed (FileNotFoundError)" in captured
    assert "missing.json" in captured


def test_preflight_failure_includes_the_exception_message(monkeypatch, capsys, tmp_path):
    monkeypatch.setenv("EVAL_MCQ_REVISION", "a" * 40)
    monkeypatch.setenv("EVAL_IMAGE_DIGESTS_JSON", json.dumps({"evals": "sha256:" + "b" * 64}))
    resources = {
        "base": {"requests": VALID_BUDGET, "limits": VALID_BUDGET},
        "candidate": {"requests": VALID_BUDGET, "limits": VALID_BUDGET},
    }

    code = pipeline_inputs.main(
        [
            "--run-id",
            str(uuid4()),
            "--base-model",
            "some/model",
            "--base-revision",
            "c" * 40,
            "--corpus-manifest-uri",
            "s3://bucket/manifest.json",
            "--corpus-manifest-sha256",
            "d" * 64,
            "--serving-resources-json",
            json.dumps(resources),
            "--rag-profile-json",
            json.dumps(RAG_PROFILE),
            "--fixtures-dir",
            str(tmp_path / "missing-fixtures"),
            "--output",
            str(tmp_path / "manifest"),
            "--evaluate-output",
            str(tmp_path / "evaluate"),
        ]
    )

    assert code == 1
    captured = capsys.readouterr().err
    assert "Evaluation preflight failed (FileNotFoundError)" in captured
    assert "missing-fixtures" in captured
