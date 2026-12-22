"""Regression coverage for artifact preflight and comparison evidence."""

import json
import math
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

    def direct_chat(client, endpoints, prompt, question, fixture_id):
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
    seen_requests = []

    def respond(request):
        seen_requests.append(json.loads(request.content))
        return _completion_response("stop", "Check the peer.")

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        answer = collect._direct_chat(
            client, DIRECT_ENDPOINTS, "prompt", "What failed?", "noc-test"
        )

    assert seen_requests[0]["reasoning_effort"] == "low"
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
        answer = collect._direct_chat(
            client, DIRECT_ENDPOINTS, "prompt", "What failed?", "noc-test"
        )

    assert answer["answer"] == "Partially formed answer"
    assert answer["status"] == "ok"
    assert seen_requests[0]["max_tokens"] == collect.DEFAULT_DIRECT_ANSWER_TOKENS
    assert "token cap" in capsys.readouterr().err


def test_direct_answer_reasoning_effort_is_configurable(monkeypatch):
    monkeypatch.setenv("EVAL_DIRECT_ANSWER_REASONING_EFFORT", "medium")
    seen_requests = []

    def respond(request):
        seen_requests.append(json.loads(request.content))
        return _completion_response("stop", "Check the peer.")

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        collect._direct_chat(client, DIRECT_ENDPOINTS, "prompt", "What failed?", "noc-test")

    assert seen_requests[0]["reasoning_effort"] == "medium"


def test_direct_answer_reasoning_effort_empty_defers_to_model_default(monkeypatch):
    monkeypatch.setenv("EVAL_DIRECT_ANSWER_REASONING_EFFORT", "")
    seen_requests = []

    def respond(request):
        seen_requests.append(json.loads(request.content))
        return _completion_response("stop", "Check the peer.")

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        collect._direct_chat(client, DIRECT_ENDPOINTS, "prompt", "What failed?", "noc-test")

    assert "reasoning_effort" not in seen_requests[0]


@pytest.mark.parametrize("raw", ["max", "LOWER ", "1"])
def test_direct_answer_reasoning_effort_rejects_invalid_values(monkeypatch, raw):
    monkeypatch.setenv("EVAL_DIRECT_ANSWER_REASONING_EFFORT", raw)
    with pytest.raises(ValueError, match="EVAL_DIRECT_ANSWER_REASONING_EFFORT"):
        collect._reasoning_effort()


def test_direct_answer_reasoning_effort_defaults_to_low():
    assert collect._reasoning_effort() == "low"


def test_direct_answer_token_cap_is_configurable(monkeypatch):
    monkeypatch.setenv("EVAL_DIRECT_ANSWER_TOKENS", "4096")
    seen_requests = []

    def respond(request):
        seen_requests.append(json.loads(request.content))
        return _completion_response("stop", "Check the peer.")

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        collect._direct_chat(client, DIRECT_ENDPOINTS, "prompt", "What failed?", "noc-test")

    assert seen_requests[0]["max_tokens"] == 4096


@pytest.mark.parametrize("raw", ["many", "0", "-1"])
def test_direct_answer_token_cap_rejects_invalid_values(monkeypatch, raw):
    monkeypatch.setenv("EVAL_DIRECT_ANSWER_TOKENS", raw)
    with pytest.raises(ValueError, match="EVAL_DIRECT_ANSWER_TOKENS"):
        collect._direct_answer_token_cap()


def test_direct_answer_empty_at_the_token_cap_still_raises(capsys):
    def respond(request):
        return _completion_response("length", "   ")

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        with pytest.raises(ValueError, match="direct fixture noc-007:"):
            collect._direct_chat(client, DIRECT_ENDPOINTS, "prompt", "What failed?", "noc-007")

    # Every draw is reported with its fixture before the leg gives up.
    stderr = capsys.readouterr().err
    assert "Direct fixture noc-007 retry after attempt 1" in stderr
    assert "Direct fixture noc-007 retry after attempt 2" in stderr


def test_direct_answer_empty_at_the_token_cap_escalates_to_a_sampled_draw(capsys):
    seen_requests = []

    def respond(request):
        seen_requests.append(json.loads(request.content))
        if len(seen_requests) < 3:
            return _completion_response("length", "   ")
        return _completion_response("stop", "Check the peer.")

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        answer = collect._direct_chat(client, DIRECT_ENDPOINTS, "prompt", "What failed?", "noc-007")

    assert answer["answer"] == "Check the peer."
    # Two deterministic re-rolls, then one sampled draw to break a stable loop.
    assert [request["temperature"] for request in seen_requests] == [
        0,
        0,
        collect.DIRECT_SAMPLING_TEMPERATURE,
    ]
    assert "seed" not in seen_requests[0]
    assert seen_requests[2]["seed"] == collect.DIRECT_SAMPLING_SEED
    stderr = capsys.readouterr().err
    assert "Direct fixture noc-007 retry after attempt 1" in stderr
    assert "Direct fixture noc-007 retry after attempt 2" in stderr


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
            collect._direct_chat(client, DIRECT_ENDPOINTS, "prompt", "What failed?", "noc-test")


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


@pytest.mark.parametrize("raw, expected", [("0.6", 0.6), ("1", 1.0), ("0.001", 0.001)])
def test_ragas_min_coverage_accepts_fractions_only(monkeypatch, raw, expected):
    monkeypatch.setenv("EVAL_RAGAS_MIN_COVERAGE", raw)
    assert pipeline_inputs.configured_ragas_min_coverage() == expected


@pytest.mark.parametrize("raw", ["0", "1.2", "-0.5", "mostly", "NaN"])
def test_ragas_min_coverage_rejects_values_outside_the_unit_interval(monkeypatch, raw):
    monkeypatch.setenv("EVAL_RAGAS_MIN_COVERAGE", raw)
    with pytest.raises(pipeline_inputs.PreflightError, match="fraction in"):
        pipeline_inputs.configured_ragas_min_coverage()


def test_ragas_min_coverage_defaults_to_full_evidence(monkeypatch):
    monkeypatch.delenv("EVAL_RAGAS_MIN_COVERAGE", raising=False)
    assert pipeline_inputs.configured_ragas_min_coverage() == 1.0


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("faithfulness", ("faithfulness",)),
        ("context_recall, faithfulness ", ("faithfulness", "context_recall")),
        (
            "faithfulness,answer_relevancy,context_precision,context_recall",
            RAGAS_METRICS,
        ),
        ("  ", RAGAS_METRICS),
    ],
)
def test_ragas_metric_subset_accepts_supported_names_in_canonical_order(monkeypatch, raw, expected):
    monkeypatch.setenv("EVAL_RAGAS_METRICS", raw)
    assert pipeline_inputs.configured_ragas_metrics() == expected


@pytest.mark.parametrize("raw", ["faithfulness,faithfulness", "relevance", "bogus,faithfulness"])
def test_ragas_metric_subset_rejects_unknown_and_duplicate_names(monkeypatch, raw):
    monkeypatch.setenv("EVAL_RAGAS_METRICS", raw)
    with pytest.raises(pipeline_inputs.PreflightError, match="subset of"):
        pipeline_inputs.configured_ragas_metrics()


def test_ragas_metrics_default_to_every_supported_metric(monkeypatch):
    monkeypatch.delenv("EVAL_RAGAS_METRICS", raising=False)
    assert pipeline_inputs.configured_ragas_metrics() == RAGAS_METRICS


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


@pytest.mark.parametrize(
    ("evidence", "expected_contexts"),
    [
        (None, []),
        (["Monitor BGP stability"], ["Monitor BGP stability"]),
    ],
)
def test_rag_refusal_is_a_scored_outcome_with_or_without_evidence(evidence, expected_contexts):
    """A policy_refusal terminal with deps ok completes the request: the row
    records the refusal (answer text from the BFF) plus any retrieved
    passages the model refused on, so the quality gate scores the outcome."""
    request_id = str(uuid4())
    events = [{"type": "delta", "text": "I could not produce a grounded answer"}]
    if evidence is not None:
        events.append(
            {"type": "eval_evidence", "request_id": request_id, "retrieved_contexts": evidence}
        )
    events.append(
        {
            "type": "done",
            "request_id": request_id,
            "deps": {"status": "ok"},
            "eval_status": "policy_refusal",
        }
    )
    parsed = _parse_rag_events((f"data: {json.dumps(event)}" for event in events), request_id)
    assert parsed["status"] == "policy_refusal"
    assert parsed["retrieved_contexts"] == expected_contexts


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
        lambda records, judge, embedding, metric_names: [dict.fromkeys(RAGAS_METRICS, 1.0)],
    )
    fixtures = [
        {"id": fixture_id, "question": "Q", "ground_truth": "A", "unanswerable": False}
        for fixture_id in ("answered", "missed", "correctness-only")
    ]
    fixtures[-1]["requires_retrieval"] = False
    answers = {
        ("noc", "answered"): {"answer": "A", "status": "ok", "retrieved_contexts": ["C"]},
        ("noc", "missed"): {"answer": "Nothing found", "status": "ok", "retrieved_contexts": []},
    }
    evidence = _score_rag(fixtures, answers, {}, {})
    assert evidence["means"] == dict.fromkeys(RAGAS_METRICS, 0.5)
    assert evidence["scored_counts"] == dict.fromkeys(RAGAS_METRICS, 2)
    assert evidence["expected_counts"] == dict.fromkeys(RAGAS_METRICS, 2)


def test_score_rag_records_sparse_metrics_honestly(monkeypatch):
    # Partial evidence (2026-12-12): a judge endpoint that cannot grade a
    # row for one metric must not poison that metric's mean — the row is
    # dropped from the metric, and the scored/expected counts say so.
    monkeypatch.setattr(
        "evals.score._ragas_evaluate",
        lambda records, judge, embedding, metric_names: [
            dict.fromkeys(RAGAS_METRICS, 1.0) if index == 0 else {"faithfulness": 0.5}
            for index, _ in enumerate(records)
        ],
    )
    fixtures = [
        {"id": fixture_id, "question": "Q", "ground_truth": "A", "unanswerable": False}
        for fixture_id in ("graded", "degraded")
    ]
    answers = {
        ("noc", fixture_id): {"answer": "A", "status": "ok", "retrieved_contexts": ["C"]}
        for fixture_id in ("graded", "degraded")
    }
    evidence = _score_rag(fixtures, answers, {}, {})
    assert evidence["means"]["faithfulness"] == 0.75
    assert evidence["means"] == {
        "faithfulness": 0.75,
        "answer_relevancy": 1.0,
        "context_precision": 1.0,
        "context_recall": 1.0,
    }
    assert evidence["scored_counts"]["faithfulness"] == 2
    assert evidence["scored_counts"]["answer_relevancy"] == 1
    assert evidence["expected_counts"] == dict.fromkeys(RAGAS_METRICS, 2)
    degraded = next(row for row in evidence["details"] if row["id"] == "degraded")
    assert degraded["values"] == {"faithfulness": 0.5}


def test_score_rag_reports_exactly_the_frozen_metric_subset(monkeypatch):
    # Frozen subset (EVAL_RAGAS_METRICS): the report carries only the
    # frozen metrics — and values the judge produced for dropped metrics
    # are ignored, so the gate binds the evidence to this exact set.
    monkeypatch.setenv("EVAL_RAGAS_METRICS", "context_recall, faithfulness")
    requested = []

    def fake_evaluate(records, judge, embedding, metric_names):
        requested.extend(metric_names)
        return [dict.fromkeys(RAGAS_METRICS, 1.0) for _ in records]

    monkeypatch.setattr("evals.score._ragas_evaluate", fake_evaluate)
    fixtures = [
        {"id": fixture_id, "question": "Q", "ground_truth": "A", "unanswerable": False}
        for fixture_id in ("answered", "refused")
    ]
    answers = {
        ("noc", "answered"): {"answer": "A", "status": "ok", "retrieved_contexts": ["C"]},
        ("noc", "refused"): {
            "answer": "Outside my scope",
            "status": "policy_refusal",
            "retrieved_contexts": ["C"],
        },
    }
    evidence = _score_rag(fixtures, answers, {}, {})
    # Canonical order regardless of the env string's order.
    assert requested == ["faithfulness", "context_recall"]
    # The refusal row is zero-filled and scored (0.0), so the means
    # average it in — exactly the semantics the gate enforces.
    assert evidence["means"] == {"faithfulness": 0.5, "context_recall": 0.5}
    assert evidence["scored_counts"] == {"faithfulness": 2, "context_recall": 2}
    assert evidence["expected_counts"] == {"faithfulness": 2, "context_recall": 2}
    refused = next(row for row in evidence["details"] if row["id"] == "refused")
    assert refused["values"] == {"faithfulness": 0.0, "context_recall": 0.0}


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
        # Partial evidence (2026-12-12): rows that stay non-finite after
        # the bounded retry rounds are kept and recorded as unscored, not
        # a hard failure — the gate enforces the coverage floor.
        _retry_missing_metric(records, scores, metric, score_rows)
        assert scores[0] == {"faithfulness": 0.6}
        assert math.isnan(scores[1]["faithfulness"])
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


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("https://judge.example/v1", "https://judge.example/v1"),
        ("https://judge.example/v1/", "https://judge.example/v1"),
        (
            "https://generativelanguage.googleapis.com/v1beta/openai/",
            "https://generativelanguage.googleapis.com/v1beta/openai",
        ),
        ("https://gateway.example/openai", "https://gateway.example/openai"),
    ],
)
def test_service_url_accepts_openai_compat_paths(raw, expected):
    assert pipeline_inputs.service_url(raw, openai_base=True) == expected


@pytest.mark.parametrize(
    ("raw", "openai_base"),
    [
        ("https://judge.example/other", True),
        ("https://judge.example/v1/../v1", True),
        ("https://judge.example//v1", True),
        ("https://bff.example/v1", False),
    ],
)
def test_service_url_rejects_unexpected_paths(raw, openai_base):
    with pytest.raises(ValueError, match="expected path"):
        pipeline_inputs.service_url(raw, openai_base=openai_base)


PRIOR_RUN_ID = "ef870282-cac2-4f47-b250-d37fa6bee62a"
ARTIFACT_ROOT = "pipelines/noka-fine-tuning"


class _FakeBody:
    def __init__(self, payload: bytes):
        self._payload = payload

    def read(self) -> bytes:
        return self._payload

    def close(self) -> None:
        pass


class _FakeS3:
    """boto3 stand-in: an in-memory key->bytes object store."""

    def __init__(self, objects: dict[str, bytes]):
        self.objects = objects

    def get_paginator(self, operation: str):
        assert operation == "list_objects_v2"
        return self

    def paginate(self, Bucket, Prefix):
        yield {
            "Contents": [
                {"Key": key} for key in sorted(self.objects) if key.startswith(f"{Prefix}")
            ]
        }

    def get_object(self, Bucket, Key):
        return {"Body": _FakeBody(self.objects[Key])}


def _prior_leg_objects(
    leg: str, responses: bytes, extra: bytes | None = None, component: str = "eval-collect"
) -> dict[str, bytes]:
    files = {"responses.jsonl": responses}
    if extra is not None:
        files["results.json"] = extra
    digests = {name: _digest_of(payload) for name, payload in files.items()}
    leg_json = json.dumps(
        {
            "schema_version": 1,
            "run_id": PRIOR_RUN_ID,
            "leg": leg,
            "inputs_sha256": "0" * 64,
            "predictor": {"url": "http://candidate", "model": "gpt-oss-20b"},
            "candidate_manifest_sha256": None if leg == "base" else "1" * 64,
            "files": digests,
        }
    ).encode()
    keys = {
        f"{ARTIFACT_ROOT}/{PRIOR_RUN_ID}/{component}/execution-1/responses/leg.json": leg_json,
        **{
            f"{ARTIFACT_ROOT}/{PRIOR_RUN_ID}/{component}/execution-1/responses/{name}": payload
            for name, payload in files.items()
        },
    }
    return keys


def _digest_of(payload: bytes) -> str:
    import hashlib

    return hashlib.sha256(payload).hexdigest()


def _reuse_args(tmp_path, objects: dict[str, bytes], prior: str = PRIOR_RUN_ID):
    inputs_path = tmp_path / "inputs.json"
    collect.write_json(
        inputs_path,
        {"schema_version": 1, "run_id": str(uuid4()), "collection_reuse_run_id": prior},
    )
    return (
        SimpleNamespace(
            leg="base",
            inputs=inputs_path,
            output_dir=tmp_path / "responses",
            reuse_prior=PRIOR_RUN_ID,
            artifact_root=ARTIFACT_ROOT,
        ),
        _FakeS3(objects),
        SimpleNamespace(bucket="noka-artifacts"),
    )


def test_training_only_preflight_with_a_reuse_pin_fails_loudly(tmp_path, capsys):
    inputs, evaluate = tmp_path / "manifest", tmp_path / "evaluate"
    assert (
        pipeline_inputs.main(
            [
                "--run-id",
                str(uuid4()),
                "--base-model",
                "some/model",
                "--dataset-s3-key",
                "datasets/completed.jsonl",
                "--collection-reuse-run-id",
                PRIOR_RUN_ID,
                "--output",
                str(inputs),
                "--evaluate-output",
                str(evaluate),
            ]
        )
        == 1
    )
    assert "collection reuse requires the evaluation legs" in capsys.readouterr().err


def test_reuse_copies_the_pinned_prior_collection(tmp_path):
    args, client, settings = _reuse_args(
        tmp_path,
        _prior_leg_objects("base", b'{"id": "noc-001", "answer": "x", "request_id": "r"}\n', b"{}"),
    )
    collect._copy_prior_collection(args, client, settings)
    copied = {path.name: path.read_bytes() for path in args.output_dir.iterdir()}
    assert set(copied) == {"responses.jsonl", "results.json", "leg.json"}
    assert b"noc-001" in copied["responses.jsonl"]
    assert json.loads(copied["leg.json"])["run_id"] == PRIOR_RUN_ID


def test_reuse_rejects_a_pin_that_disagrees_with_the_manifest(tmp_path):
    args, client, settings = _reuse_args(
        tmp_path, _prior_leg_objects("base", b"{}", None), prior=str(uuid4())
    )
    with pytest.raises(ValueError, match="disagrees with the frozen inputs manifest"):
        collect._copy_prior_collection(args, client, settings)


def test_reuse_rejects_a_missing_or_ambiguous_prior_leg(tmp_path):
    args, client, settings = _reuse_args(tmp_path, _prior_leg_objects("osft", b"{}", None))
    with pytest.raises(ValueError, match="expected exactly one prior base collection"):
        collect._copy_prior_collection(args, client, settings)
    duplicate = _prior_leg_objects("base", b"{}", None)
    duplicate.update(_prior_leg_objects("base", b"{}", None, component="eval-collect-2"))
    args, client, settings = _reuse_args(tmp_path, duplicate)
    with pytest.raises(ValueError, match="found 2"):
        collect._copy_prior_collection(args, client, settings)


def test_reuse_rejects_payload_that_breaks_its_recorded_digest(tmp_path):
    objects = _prior_leg_objects("base", b"{}", None)
    key = f"{ARTIFACT_ROOT}/{PRIOR_RUN_ID}/eval-collect/execution-1/responses/responses.jsonl"
    objects[key] = b"tampered payload"
    args, client, settings = _reuse_args(tmp_path, objects)
    with pytest.raises(ValueError, match="does not match its recorded digest"):
        collect._copy_prior_collection(args, client, settings)


def test_score_validation_exempts_exactly_the_pinned_run_identity(tmp_path):
    from evals import score

    leg = tmp_path / "base"
    leg.mkdir()
    (leg / "responses.jsonl").write_text('{"id": "noc-001"}\n', encoding="utf-8")
    (leg / "results.json").write_text("{}", encoding="utf-8")
    metadata = {
        "schema_version": 1,
        "run_id": PRIOR_RUN_ID,
        "leg": "base",
        "inputs_sha256": "0" * 64,  # the PRIOR manifest's hash — unreproducible
        "predictor": {"url": "http://base", "model": "gpt-oss-20b"},
        "candidate_manifest_sha256": None,
        "files": {
            path.name: _digest_of(path.read_bytes() * 0 or path.read_bytes())
            for path in sorted(leg.iterdir())
        },
    }
    collect.write_json(leg / "leg.json", metadata)
    pinned = {
        "run_id": str(uuid4()),
        "collection_reuse_run_id": PRIOR_RUN_ID,
        "base_model": "gpt-oss-20b",
    }
    scored = score._validate_collection(
        leg, "base", pinned, inputs_hash="1" * 64, candidate_hash=""
    )
    assert scored["run_id"] == PRIOR_RUN_ID
    unpinned = {"run_id": pinned["run_id"], "base_model": "gpt-oss-20b"}
    with pytest.raises(ValueError, match="does not belong to the input manifest"):
        score._validate_collection(leg, "base", unpinned, inputs_hash="1" * 64, candidate_hash="")
