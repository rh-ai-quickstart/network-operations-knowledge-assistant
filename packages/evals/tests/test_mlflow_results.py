"""Tests for the MLflow results reader (promotion gate, MLflow input mode)."""

import json

import httpx
import pytest
from evals.composite import RAGAS_METRICS
from evals.mlflow_results import (
    MlflowEvalsClient,
    MlflowResultsError,
    gate_inputs_from_metrics,
)

EXPERIMENT_ID = "7"
BASE_URL = "https://mlflow.example.svc:8443/mlflow"


def make_client(handler) -> MlflowEvalsClient:
    return MlflowEvalsClient(
        BASE_URL,
        workspace="noka",
        token="test-token",
        transport=httpx.MockTransport(handler),
    )


def search_response(runs: list[dict]) -> httpx.Response:
    return httpx.Response(200, json={"runs": runs})


def finished_run(metrics: dict[str, float], start_time: int = 1) -> dict:
    return {
        "info": {"run_id": f"run-{start_time}", "status": "FINISHED", "start_time": start_time},
        "data": {"metrics": metrics},
    }


def test_latest_run_metrics_returns_latest_finished_run():
    seen_requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_requests.append(request)
        if request.url.path.endswith("/experiments/get-by-name"):
            assert json.loads(request.content) == {"experiment_name": "noka-evals"}
            return httpx.Response(200, json={"experiment": {"experiment_id": EXPERIMENT_ID}})
        body = json.loads(request.content)
        assert body["experiment_ids"] == [EXPERIMENT_ID]
        assert body["order_by"] == ["attributes.start_time DESC"]
        return search_response(
            [
                {"info": {"status": "FAILED", "start_time": 3}, "data": {"metrics": {}}},
                finished_run({"acc": 0.4, **{m: 0.5 for m in RAGAS_METRICS}}, start_time=2),
                finished_run({"acc": 0.9, **{m: 0.9 for m in RAGAS_METRICS}}, start_time=1),
            ]
        )

    metrics = make_client(handler).latest_run_metrics("noka-evals")
    assert metrics["acc"] == pytest.approx(0.4)
    # Every request carries the platform-MLflow auth protocol.
    for request in seen_requests:
        assert request.headers["Authorization"] == "Bearer test-token"
        assert request.headers["X-MLFLOW-WORKSPACE"] == "noka"


def test_latest_run_metrics_requires_finished_run():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/experiments/get-by-name"):
            return httpx.Response(200, json={"experiment": {"experiment_id": EXPERIMENT_ID}})
        return search_response([{"info": {"status": "FAILED", "start_time": 1}, "data": {}}])

    with pytest.raises(MlflowResultsError, match="no finished run"):
        make_client(handler).latest_run_metrics("noka-evals")


def test_latest_run_metrics_requires_experiment():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={})

    with pytest.raises(MlflowResultsError, match="not found"):
        make_client(handler).latest_run_metrics("missing")


def test_latest_run_metrics_raises_on_http_error():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(403, text="forbidden")

    with pytest.raises(MlflowResultsError, match="HTTP 403"):
        make_client(handler).latest_run_metrics("noka-evals")


def test_gate_inputs_from_metrics_strips_prefixes():
    accuracy, ragas = gate_inputs_from_metrics(
        {
            "telecom_qa/acc,none": 0.4,
            "oranbench_qa/acc,none": 0.6,
            "ragas/faithfulness": 0.8,
            "ragas/answer_relevancy": 0.6,
        }
    )
    # Two lm-eval tasks reporting acc,none are averaged.
    assert accuracy == pytest.approx(0.5)
    assert ragas == {"faithfulness": 0.8, "answer_relevancy": 0.6}


def test_gate_inputs_from_metrics_accepts_bare_names():
    accuracy, ragas = gate_inputs_from_metrics(
        {"acc": 0.7, **{name: 1.0 for name in RAGAS_METRICS}}
    )
    assert accuracy == pytest.approx(0.7)
    assert ragas == {name: 1.0 for name in RAGAS_METRICS}


def test_gate_inputs_from_metrics_requires_accuracy():
    with pytest.raises(MlflowResultsError, match="no MCQ accuracy"):
        gate_inputs_from_metrics({name: 1.0 for name in RAGAS_METRICS})


def test_gate_inputs_from_metrics_requires_ragas():
    with pytest.raises(MlflowResultsError, match="no RAGAS scores"):
        gate_inputs_from_metrics({"acc": 1.0})
