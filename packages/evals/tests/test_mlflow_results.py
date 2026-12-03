"""Tests for the MLflow results reader (promotion gate, MLflow input mode)."""

import json
import ssl
from pathlib import Path

import httpx
import pytest
from evals import mlflow_results
from evals.composite import RAGAS_METRICS
from evals.mlflow_results import (
    MlflowEvalsClient,
    MlflowResultsError,
    gate_inputs_from_metrics,
)

EXPERIMENT_ID = "7"
BASE_URL = "https://mlflow.example.svc:8443/mlflow"


def make_client(handler, token: str | None = "test-token") -> MlflowEvalsClient:
    return MlflowEvalsClient(
        BASE_URL,
        workspace="noka",
        token=token,
        transport=httpx.MockTransport(handler),
    )


def test_register_judges_reuses_matching_versions_and_registers_missing_ones():
    definitions = {"correctness": {"model": "test-model"}, "refusal": {"model": "test-model"}}
    registered = {"correctness": definitions["correctness"]}
    writes = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/experiments/get-by-name"):
            return httpx.Response(200, json={"experiment": {"experiment_id": EXPERIMENT_ID}})
        if request.url.path.endswith("/api/3.0/mlflow/scorers/list"):
            assert request.method == "GET"
            assert dict(request.url.params) == {"experiment_id": EXPERIMENT_ID}
            return httpx.Response(
                200,
                json={
                    "scorers": [
                        {"scorer_name": name, "serialized_scorer": json.dumps(definition)}
                        for name, definition in registered.items()
                    ]
                },
            )
        assert request.url.path.endswith("/api/3.0/mlflow/scorers/register")
        assert request.method == "POST"
        body = json.loads(request.content)
        assert body["experiment_id"] == EXPERIMENT_ID
        writes.append(body["name"])
        registered[body["name"]] = json.loads(body["serialized_scorer"])
        return httpx.Response(200, json={"version": 1})

    with make_client(handler) as client:
        client.register_judges("noka-evals", definitions)
        client.register_judges("noka-evals", definitions)
    assert writes == ["refusal"]
    assert registered == definitions


def experiment_handler(runs_for_search):
    """Handler answering get-by-name then runs/search, recording requests."""

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/experiments/get-by-name"):
            # get-by-name is GET-only; the name travels as a query parameter.
            assert request.method == "GET"
            assert dict(request.url.params) == {"experiment_name": "noka-evals"}
            return httpx.Response(200, json={"experiment": {"experiment_id": EXPERIMENT_ID}})
        return search_response(runs_for_search)

    return handler


def search_response(runs: list[dict]) -> httpx.Response:
    return httpx.Response(200, json={"runs": runs})


def finished_run(
    metrics: dict[str, float], start_time: int = 1, run_name: str | None = None
) -> dict:
    """A FINISHED run in the documented ``runs/search`` REST shape.

    ``data.metrics`` is a list of ``{key, value, …}`` Metric objects
    (MLflow ``service.proto``: ``repeated Metric metrics``); tags are the
    same ``{key, value}`` list shape the write side sends.
    """
    tags = [{"key": "mlflow.runName", "value": run_name}] if run_name else []
    return {
        "info": {"run_id": f"run-{start_time}", "status": "FINISHED", "start_time": start_time},
        "data": {
            "metrics": [
                {"key": key, "value": value, "timestamp": 0, "step": 0}
                for key, value in metrics.items()
            ],
            "tags": tags,
        },
    }


def test_latest_run_metrics_returns_latest_finished_run():
    seen_requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_requests.append(request)
        if request.url.path.endswith("/experiments/get-by-name"):
            assert request.method == "GET"
            return httpx.Response(200, json={"experiment": {"experiment_id": EXPERIMENT_ID}})
        body = json.loads(request.content)
        assert body["experiment_ids"] == [EXPERIMENT_ID]
        assert body["order_by"] == ["attributes.start_time DESC"]
        # The FINISHED predicate is server-side, so the result window cannot
        # fill with (and truncate at) non-finished runs.
        assert body["filter"] == "attributes.status = 'FINISHED'"
        return search_response(
            [
                {"info": {"status": "FAILED", "start_time": 3}, "data": {"metrics": []}},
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


def test_latest_run_metrics_ignores_non_finished_run_despite_filter():
    # Defense in depth: even if the server ignored the status filter.
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/experiments/get-by-name"):
            return httpx.Response(200, json={"experiment": {"experiment_id": EXPERIMENT_ID}})
        return search_response([{"info": {"status": "FAILED", "start_time": 1}, "data": {}}])

    with pytest.raises(MlflowResultsError, match="no finished run"):
        make_client(handler).latest_run_metrics("noka-evals")


def test_latest_run_metrics_with_run_name_scores_the_named_run():
    # A newer, differently-named FINISHED run must not be scored instead.
    runs = [
        finished_run({"acc": 0.9}, start_time=3, run_name="evals-someone-else"),
        finished_run({"acc": 0.4}, start_time=2, run_name="evals-20261201095900"),
        finished_run({"acc": 0.6}, start_time=1),
    ]
    metrics = make_client(experiment_handler(runs)).latest_run_metrics(
        "noka-evals", run_name="evals-20261201095900"
    )
    assert metrics == {"acc": pytest.approx(0.4)}


def test_latest_run_metrics_with_run_name_requires_named_run():
    runs = [finished_run({"acc": 0.9}, start_time=2, run_name="evals-someone-else")]
    with pytest.raises(MlflowResultsError, match="no finished run named 'evals-missing'"):
        make_client(experiment_handler(runs)).latest_run_metrics(
            "noka-evals", run_name="evals-missing"
        )


def test_latest_run_metrics_with_run_name_follows_search_pages():
    # The run-name filter is client-side, so the named run can sit beyond
    # the first search page under newer finished runs.
    def paged_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/experiments/get-by-name"):
            return httpx.Response(200, json={"experiment": {"experiment_id": EXPERIMENT_ID}})
        body = json.loads(request.content)
        if "page_token" not in body:
            newer = [finished_run({"acc": 0.9}, start_time=t) for t in range(100, 50, -1)]
            return httpx.Response(200, json={"runs": newer, "next_page_token": "page-2"})
        assert body["page_token"] == "page-2"
        return search_response([finished_run({"acc": 0.4}, start_time=2, run_name="evals-old")])

    metrics = make_client(paged_handler).latest_run_metrics("noka-evals", run_name="evals-old")
    assert metrics == {"acc": pytest.approx(0.4)}


def test_latest_run_metrics_requires_finished_run():
    with pytest.raises(MlflowResultsError, match="no finished run"):
        make_client(experiment_handler([])).latest_run_metrics("noka-evals")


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


def test_latest_run_metrics_wraps_transport_errors():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    with pytest.raises(MlflowResultsError, match="request failed"):
        make_client(handler).latest_run_metrics("noka-evals")


def test_latest_run_metrics_wraps_non_json_body():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="<html>gateway</html>")

    with pytest.raises(MlflowResultsError, match="non-JSON"):
        make_client(handler).latest_run_metrics("noka-evals")


def test_latest_run_metrics_rejects_non_object_200_body():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=[1, 2, 3])

    with pytest.raises(MlflowResultsError, match="non-object"):
        make_client(handler).latest_run_metrics("noka-evals")


def test_latest_run_metrics_rejects_non_list_runs_value():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/experiments/get-by-name"):
            return httpx.Response(200, json={"experiment": {"experiment_id": EXPERIMENT_ID}})
        return httpx.Response(200, json={"runs": {"run-1": {}}})

    with pytest.raises(MlflowResultsError, match="non-list 'runs'"):
        make_client(handler).latest_run_metrics("noka-evals")


def test_latest_run_metrics_rejects_non_object_run_entry():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/experiments/get-by-name"):
            return httpx.Response(200, json={"experiment": {"experiment_id": EXPERIMENT_ID}})
        return httpx.Response(200, json={"runs": ["ok"]})

    with pytest.raises(MlflowResultsError, match="non-object run entry"):
        make_client(handler).latest_run_metrics("noka-evals")


def test_latest_run_metrics_rejects_non_object_info_section():
    run = {"info": "FINISHED", "data": []}
    with pytest.raises(MlflowResultsError, match="'info' is not an object"):
        make_client(experiment_handler([run])).latest_run_metrics("noka-evals")


def test_latest_run_metrics_rejects_non_object_data_section():
    run = {"info": {"status": "FINISHED", "start_time": 1}, "data": []}
    with pytest.raises(MlflowResultsError, match="'data' is not an object"):
        make_client(experiment_handler([run])).latest_run_metrics("noka-evals")


def test_latest_run_metrics_with_run_name_rejects_non_object_data_section():
    # The --run-name path reads data.tags before any metric is touched.
    run = {"info": {"status": "FINISHED", "start_time": 1}, "data": "tags"}
    with pytest.raises(MlflowResultsError, match="'data' is not an object"):
        make_client(experiment_handler([run])).latest_run_metrics("noka-evals", run_name="evals-x")


@pytest.mark.parametrize("tags", ["abc", 5])
def test_latest_run_metrics_with_run_name_rejects_non_list_tags_value(tags):
    run = {"info": {"status": "FINISHED", "start_time": 1}, "data": {"tags": tags}}
    with pytest.raises(MlflowResultsError, match="'tags' value is not a list"):
        make_client(experiment_handler([run])).latest_run_metrics("noka-evals", run_name="evals-x")


def test_latest_run_metrics_with_run_name_rejects_non_object_tag_entry():
    run = {"info": {"status": "FINISHED", "start_time": 1}, "data": {"tags": [42]}}
    with pytest.raises(MlflowResultsError, match="non-object tag entry"):
        make_client(experiment_handler([run])).latest_run_metrics("noka-evals", run_name="evals-x")


def test_latest_run_metrics_rejects_non_string_page_token():
    # A front echoing a non-string token forever would spin the pagination
    # loop — a hang, worse than a traceback.
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/experiments/get-by-name"):
            return httpx.Response(200, json={"experiment": {"experiment_id": EXPERIMENT_ID}})
        return httpx.Response(200, json={"runs": [], "next_page_token": 5})

    with pytest.raises(MlflowResultsError, match="non-string next_page_token"):
        make_client(handler).latest_run_metrics("noka-evals")


def test_latest_run_metrics_rejects_non_string_metric_key():
    # Valid JSON, key present, value coerces — but the key must be a
    # string, else it escapes as AttributeError at the '/'-split later.
    run = {
        "info": {"status": "FINISHED", "start_time": 1},
        "data": {"metrics": [{"key": 5, "value": 0.8}]},
    }
    with pytest.raises(MlflowResultsError, match="is not a string"):
        make_client(experiment_handler([run])).latest_run_metrics("noka-evals")


def test_latest_run_metrics_rejects_boolean_metric_value():
    # float(True) == 1.0 — a JSON true must not gate as a perfect score.
    run = {
        "info": {"status": "FINISHED", "start_time": 1},
        "data": {"metrics": [{"key": "judge/correctness", "value": True}]},
    }
    with pytest.raises(MlflowResultsError, match="boolean value"):
        make_client(experiment_handler([run])).latest_run_metrics("noka-evals")


def test_from_env_requires_both_env_vars(monkeypatch):
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    monkeypatch.setenv("MLFLOW_WORKSPACE", "noka")
    monkeypatch.setenv("MLFLOW_TRACKING_TOKEN", "test-token")
    with pytest.raises(MlflowResultsError, match="MLFLOW_TRACKING_URI and MLFLOW_WORKSPACE"):
        MlflowEvalsClient.from_env()


def test_from_env_requires_a_token(monkeypatch):
    # A missing token must fail fast here, not as an opaque HTTP 401.
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "https://mlflow.example.svc:8443")
    monkeypatch.setenv("MLFLOW_WORKSPACE", "noka")
    monkeypatch.delenv("MLFLOW_TRACKING_TOKEN", raising=False)
    monkeypatch.setattr(mlflow_results, "SA_TOKEN_FILE", Path("/nonexistent-serviceaccount-token"))
    with pytest.raises(MlflowResultsError, match="a token is required"):
        MlflowEvalsClient.from_env()


def test_from_env_appends_mlflow_prefix_and_reads_a_run(monkeypatch):
    # A tracking URI without the static /mlflow prefix gets it appended.
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "https://mlflow.example.svc:8443")
    monkeypatch.setenv("MLFLOW_WORKSPACE", "noka")
    monkeypatch.setenv("MLFLOW_TRACKING_TOKEN", "test-token")

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.startswith("/mlflow/api/2.0/mlflow/")
        return experiment_handler([finished_run({"acc": 0.7})])(request)

    with MlflowEvalsClient.from_env(transport=httpx.MockTransport(handler)) as client:
        assert client.latest_run_metrics("noka-evals") == {"acc": pytest.approx(0.7)}


def test_token_loaded_from_sa_file_and_stripped(monkeypatch, tmp_path):
    monkeypatch.delenv("MLFLOW_TRACKING_TOKEN", raising=False)
    token_file = tmp_path / "token"
    token_file.write_text("  sa-jwt\n")
    monkeypatch.setattr(mlflow_results, "SA_TOKEN_FILE", token_file)

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == "Bearer sa-jwt"
        return experiment_handler([finished_run({"acc": 0.7})])(request)

    assert make_client(handler, token=None).latest_run_metrics("noka-evals")


def test_token_env_overrides_sa_file(monkeypatch, tmp_path):
    monkeypatch.setenv("MLFLOW_TRACKING_TOKEN", "env-jwt")
    token_file = tmp_path / "token"
    token_file.write_text("sa-jwt")
    monkeypatch.setattr(mlflow_results, "SA_TOKEN_FILE", token_file)

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == "Bearer env-jwt"
        return experiment_handler([finished_run({"acc": 0.7})])(request)

    assert make_client(handler, token=None).latest_run_metrics("noka-evals")


def test_latest_run_metrics_tolerates_dict_shaped_metrics():
    # Alternate shape: data.metrics as a plain name→value dict.
    run = {
        "info": {"status": "FINISHED", "start_time": 1},
        "data": {"metrics": {"acc": 0.6, "faithfulness": 0.8}},
    }
    assert make_client(experiment_handler([run])).latest_run_metrics("noka-evals") == {
        "acc": pytest.approx(0.6),
        "faithfulness": pytest.approx(0.8),
    }


def test_latest_run_metrics_wraps_malformed_metric_entries():
    run = {
        "info": {"status": "FINISHED", "start_time": 1},
        "data": {"metrics": [{"key": "acc"}]},
    }
    with pytest.raises(MlflowResultsError, match="malformed metric entry"):
        make_client(experiment_handler([run])).latest_run_metrics("noka-evals")


def test_ssl_context_uses_ca_file(tmp_path, monkeypatch):
    # MLFLOW_CA_FILE must produce a CA-specific context (never
    # SSL_CERT_FILE, which would poison every other TLS client).
    ca_file = tmp_path / "ca.pem"
    ca_file.write_text("dummy")  # never parsed: create_default_context is stubbed
    seen = {}
    sentinel = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)

    def fake_create_default_context(*, cafile=None):
        seen["cafile"] = cafile
        return sentinel

    monkeypatch.setattr(mlflow_results.ssl, "create_default_context", fake_create_default_context)
    assert mlflow_results._ssl_context(str(ca_file)) is sentinel
    assert seen["cafile"] == str(ca_file)
    with MlflowEvalsClient(BASE_URL, workspace="noka", token="t", ca_file=str(ca_file)):
        pass


def test_from_env_passes_ca_file(monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "https://mlflow.example.svc:8443")
    monkeypatch.setenv("MLFLOW_WORKSPACE", "noka")
    monkeypatch.setenv("MLFLOW_TRACKING_TOKEN", "test-token")
    monkeypatch.setenv("MLFLOW_CA_FILE", "/tmp/custom-ca.pem")
    seen = {}

    def fake_ssl_context(ca_file):
        seen["ca_file"] = ca_file
        return True

    monkeypatch.setattr(mlflow_results, "_ssl_context", fake_ssl_context)
    MlflowEvalsClient.from_env()
    assert seen["ca_file"] == "/tmp/custom-ca.pem"


def test_ssl_context_defaults_to_builtin_verification():
    assert mlflow_results._ssl_context(None) is True


JUDGE_METRICS = {"judge/correctness": 0.9, "judge/refusal": 0.95, "judge/contrast": 0.8}


def test_gate_inputs_from_metrics_rejects_non_finite_metric():
    # Bare NaN/Infinity literals survive JSON parsing: Infinity would gate
    # passed=True; NaN writes an invalid-strict-JSON report.
    with pytest.raises(MlflowResultsError, match="not finite"):
        gate_inputs_from_metrics(
            {"acc": float("inf"), **{name: 1.0 for name in RAGAS_METRICS}, **JUDGE_METRICS}
        )


def test_gate_inputs_from_metrics_strips_prefixes():
    accuracy, ragas, judge = gate_inputs_from_metrics(
        {
            "telecom_qa/acc,none": 0.4,
            "oranbench_qa/acc,none": 0.6,
            "ragas/faithfulness": 0.8,
            "ragas/answer_relevancy": 0.6,
            **JUDGE_METRICS,
        }
    )
    # Two lm-eval tasks reporting acc,none are averaged.
    assert accuracy == pytest.approx(0.5)
    assert ragas == {"faithfulness": 0.8, "answer_relevancy": 0.6}
    assert judge == {"correctness": 0.9, "refusal": 0.95, "contrast": 0.8}


def test_gate_inputs_from_metrics_merges_acc_key_families():
    # File-mode semantics: a mixed run averages every task's accuracy,
    # regardless of which lm-eval key family each task reports.
    accuracy, _, _ = gate_inputs_from_metrics(
        {
            "telecom_qa/acc,none": 0.4,
            "oranbench_qa/acc": 0.6,
            **{name: 1.0 for name in RAGAS_METRICS},
            **JUDGE_METRICS,
        }
    )
    assert accuracy == pytest.approx(0.5)


def test_gate_inputs_from_metrics_applies_key_precedence_per_task():
    # Within one task, acc,none wins over acc (file-mode key precedence).
    accuracy, _, _ = gate_inputs_from_metrics(
        {
            "telecom_qa/acc,none": 0.8,
            "telecom_qa/acc": 0.0,
            **{name: 1.0 for name in RAGAS_METRICS},
            **JUDGE_METRICS,
        }
    )
    assert accuracy == pytest.approx(0.8)


def test_gate_inputs_from_metrics_accepts_bare_names():
    accuracy, ragas, _ = gate_inputs_from_metrics(
        {"acc": 0.7, **{name: 1.0 for name in RAGAS_METRICS}, **JUDGE_METRICS}
    )
    assert accuracy == pytest.approx(0.7)
    assert ragas == {name: 1.0 for name in RAGAS_METRICS}


def test_gate_inputs_from_metrics_rejects_conflicting_ragas_duplicates():
    with pytest.raises(MlflowResultsError, match="conflicting values for RAGAS metric"):
        gate_inputs_from_metrics(
            {
                "acc": 0.7,
                "ragas/faithfulness": 0.8,
                "eval/faithfulness": 0.5,
                **JUDGE_METRICS,
            }
        )


def test_gate_inputs_from_metrics_accepts_agreeing_ragas_duplicates():
    accuracy, ragas, _ = gate_inputs_from_metrics(
        {"acc": 0.7, "ragas/faithfulness": 0.8, "faithfulness": 0.8, **JUDGE_METRICS}
    )
    assert ragas == {"faithfulness": 0.8}


def test_gate_inputs_from_metrics_requires_accuracy():
    with pytest.raises(MlflowResultsError, match="no MCQ accuracy"):
        gate_inputs_from_metrics({**{name: 1.0 for name in RAGAS_METRICS}, **JUDGE_METRICS})


def test_gate_inputs_from_metrics_requires_ragas():
    with pytest.raises(MlflowResultsError, match="no RAGAS scores"):
        gate_inputs_from_metrics({"acc": 1.0, **JUDGE_METRICS})


def test_gate_inputs_composite_not_required_reads_missing_legs_as_empty():
    # Judge-only run: absent composite metrics read back as None/{}.
    accuracy, ragas, judge = gate_inputs_from_metrics(JUDGE_METRICS, require_composite=False)
    assert accuracy is None
    assert ragas == {}
    assert judge == {"correctness": 0.9, "refusal": 0.95, "contrast": 0.8}


def test_gate_inputs_composite_not_required_still_reads_partial_legs():
    # Present legs still read through; the caller decides a partial
    # composite is not a verdict.
    accuracy, ragas, _ = gate_inputs_from_metrics(
        {"acc": 0.8, **JUDGE_METRICS}, require_composite=False
    )
    assert accuracy == 0.8
    assert ragas == {}


def test_gate_inputs_from_metrics_requires_judge_scores():
    with pytest.raises(MlflowResultsError, match="judge"):
        gate_inputs_from_metrics({"acc": 0.7, **{name: 1.0 for name in RAGAS_METRICS}})


def test_gate_inputs_from_metrics_requires_both_gating_judge_metrics():
    with pytest.raises(MlflowResultsError, match="judge"):
        gate_inputs_from_metrics(
            {
                "acc": 0.7,
                **{name: 1.0 for name in RAGAS_METRICS},
                "judge/correctness": 0.9,
                "judge/contrast": 0.8,
            }
        )


def test_gate_inputs_from_metrics_judge_contrast_is_optional():
    _, _, judge = gate_inputs_from_metrics(
        {
            "acc": 0.7,
            **{name: 1.0 for name in RAGAS_METRICS},
            "judge/correctness": 0.9,
            "judge/refusal": 0.95,
        }
    )
    assert judge == {"correctness": 0.9, "refusal": 0.95}


def test_gate_inputs_from_metrics_rejects_conflicting_judge_duplicates():
    with pytest.raises(MlflowResultsError, match="conflicting values for judge metric"):
        gate_inputs_from_metrics(
            {
                "acc": 0.7,
                **{name: 1.0 for name in RAGAS_METRICS},
                "judge/correctness": 0.9,
                "correctness": 0.5,
            }
        )


def test_gate_inputs_from_metrics_accepts_agreeing_judge_duplicates():
    _, _, judge = gate_inputs_from_metrics(
        {
            "acc": 0.7,
            **{name: 1.0 for name in RAGAS_METRICS},
            "judge/correctness": 0.9,
            "correctness": 0.9,
            "judge/refusal": 0.95,
        }
    )
    assert judge["correctness"] == 0.9


def test_gate_inputs_from_metrics_without_required_judge_returns_none():
    # The Job's judge toggle off: no judge metrics gates composite-only.
    accuracy, ragas, judge = gate_inputs_from_metrics(
        {"acc": 0.7, **{name: 1.0 for name in RAGAS_METRICS}},
        require_judge=False,
    )
    assert judge is None
    assert accuracy == pytest.approx(0.7)
    assert ragas == {name: 1.0 for name in RAGAS_METRICS}


def test_gate_inputs_from_metrics_without_required_judge_still_rejects_partial():
    # Half a judge leg is a broken run, not a disabled one.
    with pytest.raises(MlflowResultsError, match="judge"):
        gate_inputs_from_metrics(
            {
                "acc": 0.7,
                **{name: 1.0 for name in RAGAS_METRICS},
                "judge/correctness": 0.9,
            },
            require_judge=False,
        )


def test_gate_inputs_from_metrics_without_required_judge_still_reads_present_scores():
    # Judge metrics present gate normally even when absence was tolerated.
    _, _, judge = gate_inputs_from_metrics(
        {"acc": 0.7, **{name: 1.0 for name in RAGAS_METRICS}, **JUDGE_METRICS},
        require_judge=False,
    )
    assert judge == {"correctness": 0.9, "refusal": 0.95, "contrast": 0.8}
