"""Regression coverage for artifact preflight and comparison evidence."""

import json
from types import SimpleNamespace
from uuid import uuid4

import httpx
import pytest
from evals import collect, pipeline_inputs
from evals.collect import EVAL_REQUEST_HEADER, _collect_answers, _parse_rag_events, _rag_chat
from evals.composite import RAGAS_METRICS
from evals.score import RAGAS_METRIC_RETRIES, _retry_missing_metric, _score_rag

DIRECT_ENDPOINTS = {"model_url": "http://model", "model_name": "gpt-oss-20b"}


def _completion_response(finish_reason: str, content: str, model: str = "gpt-oss-20b"):
    return httpx.Response(
        200,
        json={
            "id": "chatcmpl-test",
            "model": model,
            "choices": [
                {
                    "finish_reason": finish_reason,
                    "message": {"role": "assistant", "content": content},
                }
            ],
        },
    )


def test_scoring_embedding_uses_address_of_its_private_run_service(monkeypatch):
    run_id = "8da24666-feb3-411a-b354-fa9333a78670"
    monkeypatch.setenv("EVAL_EMBEDDING_API_URL", "run-local")
    monkeypatch.setenv("EVAL_EMBEDDING_MODEL", "test-embedding")
    monkeypatch.setenv("EVAL_EMBEDDING_REVISION", "test-revision")

    assert pipeline_inputs.configured_embedding(run_id) == {
        "url": "http://noka-eval-ogx-8da24666feb3411ab354fa9333a78670:8321/v1",
        "model": "test-embedding",
        "revision": "test-revision",
    }


@pytest.mark.parametrize("phase", ["base", "candidate"])
def test_direct_legs_use_the_same_frozen_prompt_without_retrieval(tmp_path, monkeypatch, phase):
    seen_prompts = []

    def direct_chat(client, endpoints, prompt, question):
        seen_prompts.append(prompt)
        return {"request_id": "synthetic", "answer": "Check whether the peer is reachable."}

    monkeypatch.setattr("evals.collect._direct_chat", direct_chat)
    _collect_answers(
        {
            "system_prompt": pipeline_inputs.DEFAULT_SYSTEM_PROMPT,
            "direct_system_prompt": pipeline_inputs.DIRECT_SYSTEM_PROMPT,
        },
        {"phase": phase},
        {"noc": [{"id": "synthetic", "question": "What should I check for a down peer?"}]},
        tmp_path / "responses.jsonl",
    )

    assert seen_prompts == [pipeline_inputs.DIRECT_SYSTEM_PROMPT]


def test_direct_answer_completing_normally_is_returned():
    def respond(request):
        return _completion_response("stop", "Check the peer.")

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        answer = collect._direct_chat(client, DIRECT_ENDPOINTS, "prompt", "What failed?")

    assert answer == {
        "request_id": "chatcmpl-test",
        "status": "ok",
        "answer": "Check the peer.",
        "retrieved_contexts": None,
    }


def test_direct_answer_hitting_the_token_cap_is_graded_not_raised(capsys):
    seen_requests = []

    def respond(request):
        seen_requests.append(json.loads(request.content))
        return _completion_response("length", "Partially formed answer")

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        answer = collect._direct_chat(client, DIRECT_ENDPOINTS, "prompt", "What failed?")

    assert answer["answer"] == "Partially formed answer"
    assert answer["status"] == "ok"
    assert seen_requests[0]["max_tokens"] == collect.DEFAULT_DIRECT_ANSWER_TOKENS
    assert "token cap" in capsys.readouterr().err


def test_direct_answer_token_cap_is_configurable(monkeypatch):
    monkeypatch.setenv("EVAL_DIRECT_ANSWER_TOKENS", "4096")
    seen_requests = []

    def respond(request):
        seen_requests.append(json.loads(request.content))
        return _completion_response("stop", "Check the peer.")

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        collect._direct_chat(client, DIRECT_ENDPOINTS, "prompt", "What failed?")

    assert seen_requests[0]["max_tokens"] == 4096


@pytest.mark.parametrize("raw", ["many", "0", "-1"])
def test_direct_answer_token_cap_rejects_invalid_values(monkeypatch, raw):
    monkeypatch.setenv("EVAL_DIRECT_ANSWER_TOKENS", raw)
    with pytest.raises(ValueError, match="EVAL_DIRECT_ANSWER_TOKENS"):
        collect._direct_answer_token_cap()


def test_direct_answer_empty_at_the_token_cap_still_raises():
    def respond(request):
        return _completion_response("length", "   ")

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        with pytest.raises(ValueError, match="without producing text"):
            collect._direct_chat(client, DIRECT_ENDPOINTS, "prompt", "What failed?")


@pytest.mark.parametrize(
    ("finish_reason", "model", "message"),
    [
        ("content_filter", "gpt-oss-20b", "finished unexpectedly"),
        ("stop", "other/model", "identity mismatch"),
    ],
)
def test_direct_answer_rejects_bad_completions(finish_reason, model, message):
    def respond(request):
        return _completion_response(finish_reason, "Check the peer.", model=model)

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        with pytest.raises(ValueError, match=message):
            collect._direct_chat(client, DIRECT_ENDPOINTS, "prompt", "What failed?")


def test_mcq_run_failure_prints_the_stderr_tail(monkeypatch, capsys, tmp_path):
    inputs = {
        "mcq": {
            "revision": "a" * 40,
            "sample_counts": dict.fromkeys(
                pipeline_inputs.MCQ_TASKS, pipeline_inputs.MCQ_SAMPLE_COUNT
            ),
        }
    }

    def fail_run(command, **kwargs):
        # A failed benchmark must not be swallowed: output is captured so the
        # stderr tail can reach the pod logs.
        assert kwargs["capture_output"] and kwargs["text"]
        return SimpleNamespace(
            returncode=3, stderr="warning: dataset slow\nboom: dataset missing\n", stdout=""
        )

    monkeypatch.setattr(collect.subprocess, "run", fail_run)
    with pytest.raises(RuntimeError, match="MCQ benchmark run failed"):
        collect._run_mcq(inputs, DIRECT_ENDPOINTS, tmp_path / "results.json")

    captured = capsys.readouterr().err
    assert "exited with code 3" in captured
    assert "boom: dataset missing" in captured


def test_training_only_preflight_omits_comparison_prerequisites(tmp_path):
    inputs, evaluate = tmp_path / "manifest", tmp_path / "evaluate"
    run_id = str(uuid4())
    assert (
        pipeline_inputs.main(
            [
                "--run-id",
                run_id,
                "--base-model",
                "some/model",
                "--dataset-s3-key",
                "datasets/completed.jsonl",
                "--output",
                str(inputs),
                "--evaluate-output",
                str(evaluate),
            ]
        )
        == 0
    )
    assert evaluate.read_text() == "false"
    assert json.loads(inputs.read_text())["run_id"] == run_id


def test_preflight_reports_missing_candidate_scratch_before_judge_probe(tmp_path, capsys):
    valid_budget = {"nvidia.com/gpu": 1, "ephemeral-storage": "32Gi"}
    resources = {
        "base": {"requests": valid_budget, "limits": valid_budget},
        "candidate": {"requests": valid_budget, "limits": {"nvidia.com/gpu": 1}},
    }
    assert (
        pipeline_inputs.main(
            [
                "--run-id",
                str(uuid4()),
                "--base-model",
                "some/model",
                "--serving-resources-json",
                json.dumps(resources),
                "--output",
                str(tmp_path / "manifest"),
                "--evaluate-output",
                str(tmp_path / "evaluate"),
            ]
        )
        == 1
    )
    assert "candidate.limits.ephemeral-storage" in capsys.readouterr().err


@pytest.mark.parametrize("evidence_id", [None, "another-request"])
def test_rag_requires_matching_completed_retrieval_evidence(evidence_id):
    request_id = str(uuid4())
    events = [{"type": "delta", "text": "Check the peer"}]
    if evidence_id is not None:
        events.append(
            {"type": "eval_evidence", "request_id": evidence_id, "retrieved_contexts": []}
        )
    events.append(
        {"type": "done", "request_id": request_id, "deps": {"status": "ok"}, "eval_status": "ok"}
    )
    with pytest.raises(ValueError, match="evidence"):
        _parse_rag_events((f"data: {json.dumps(event)}" for event in events), request_id)


def test_rag_retries_degraded_response_without_mixing_evidence():
    request_ids = []

    def respond(request):
        request_id = request.headers[EVAL_REQUEST_HEADER]
        request_ids.append(request_id)
        if len(request_ids) == 1:
            events = [
                {"type": "delta", "text": "Discard this draft"},
                {
                    "type": "done",
                    "request_id": request_id,
                    "deps": {"status": "degraded"},
                    "eval_status": "error",
                },
            ]
        else:
            events = [
                {"type": "delta", "text": "Check the peer"},
                {
                    "type": "eval_evidence",
                    "request_id": request_id,
                    "retrieved_contexts": ["Monitor BGP stability"],
                },
                {
                    "type": "done",
                    "request_id": request_id,
                    "deps": {"status": "ok"},
                    "eval_status": "ok",
                },
            ]
        return httpx.Response(
            200, text="".join(f"data: {json.dumps(event)}\n\n" for event in events)
        )

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        answer = _rag_chat(client, {"bff_url": "http://private-bff"}, "What failed?", "noc-001")
    assert len(set(request_ids)) == 2
    assert answer == {
        "request_id": request_ids[-1],
        "status": "ok",
        "answer": "Check the peer",
        "retrieved_contexts": ["Monitor BGP stability"],
    }


def test_ragas_preserves_empty_contexts_in_denominator(monkeypatch):
    monkeypatch.setattr(
        "evals.score._ragas_evaluate",
        lambda records, judge, embedding: [dict.fromkeys(RAGAS_METRICS, 1.0)],
    )
    fixtures = [
        {"id": fixture_id, "question": "Q", "ground_truth": "A", "unanswerable": False}
        for fixture_id in ("answered", "missed")
    ]
    answers = {
        ("noc", "answered"): {"answer": "A", "status": "ok", "retrieved_contexts": ["C"]},
        ("noc", "missed"): {"answer": "Nothing found", "status": "ok", "retrieved_contexts": []},
    }
    evidence = _score_rag(fixtures, answers, {}, {})
    assert evidence["means"] == dict.fromkeys(RAGAS_METRICS, 0.5)
    assert evidence["scored_counts"] == dict.fromkeys(RAGAS_METRICS, 2)


@pytest.mark.parametrize("recovers", [True, False])
def test_ragas_retries_only_missing_metric_values(recovers):
    metric = SimpleNamespace(name="faithfulness")
    records = [{"question": "completed"}, {"question": "retry"}]
    scores = [{"faithfulness": 0.6}, {"faithfulness": float("nan")}]
    calls = []

    def score_rows(subset, selected_metrics):
        assert subset == records[1:] and selected_metrics == [metric]
        calls.append(subset)
        return [{"faithfulness": 0.8 if recovers else float("nan")}]

    if recovers:
        _retry_missing_metric(records, scores, metric, score_rows)
        assert scores == [{"faithfulness": 0.6}, {"faithfulness": 0.8}]
        assert len(calls) == 1
    else:
        with pytest.raises(ValueError, match="faithfulness is incomplete"):
            _retry_missing_metric(records, scores, metric, score_rows)
        assert scores[0] == {"faithfulness": 0.6}
        assert len(calls) == RAGAS_METRIC_RETRIES


def test_judge_cannot_resolve_to_candidate_service():
    judge = {"url": "http://candidate.namespace.svc:80/v1", "model": "other/model"}
    with pytest.raises(ValueError, match="independent"):
        pipeline_inputs.verify_independent_judge(
            judge,
            "student/model",
            ["http://candidate"],
            ["student/model"],
        )
