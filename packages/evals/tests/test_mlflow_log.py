"""Tests for the MLflow results writer (in-cluster eval job, APPENG-7099)."""

import json

import httpx
import pytest
from evals import mlflow_log
from evals.composite import RAGAS_METRICS
from evals.mlflow_log import gate_metrics_from_files
from evals.mlflow_results import MlflowEvalsClient, MlflowResultsError, gate_inputs_from_metrics

EXPERIMENT_ID = "7"
RUN_ID = "run-42"
BASE_URL = "https://mlflow.example.svc:8443/mlflow"

METRICS = {
    "telecom_qa/acc": 0.8,
    "oranbench_qa/acc": 0.6,
    **{f"ragas/{name}": 0.75 for name in RAGAS_METRICS},
}


def write_result_files(tmp_path):
    lm_eval = tmp_path / "lm-eval.json"
    lm_eval.write_text(
        json.dumps({"results": {"telecom_qa": {"acc,none": 0.8}, "oranbench_qa": {"acc": 0.6}}})
    )
    ragas = tmp_path / "ragas.json"
    ragas.write_text(json.dumps({name: 0.75 for name in RAGAS_METRICS}))
    return lm_eval, ragas


@pytest.fixture
def result_files(tmp_path):
    return write_result_files(tmp_path)


def test_gate_metrics_from_files_mirrors_file_mode_inputs(result_files):
    lm_eval, ragas = result_files
    metrics = gate_metrics_from_files(str(lm_eval), str(ragas))
    assert metrics == METRICS
    # MLflow metric names must match [/\w.\- :] (server-side validation
    # on log-batch) — lm-eval's ",none" aggregation suffix is stripped.
    assert all("," not in name for name in metrics)
    # Round trip without judge metrics: the read side fails closed (a run
    # predating the judge leg must not gate as if it had passed it). The
    # full round trip including judge metrics is covered below.
    with pytest.raises(MlflowResultsError, match="judge"):
        gate_inputs_from_metrics(metrics)


def test_gate_metrics_from_files_includes_judge_metrics(result_files, tmp_path):
    lm_eval, ragas = result_files
    judge = tmp_path / "judge.json"
    judge.write_text(json.dumps({"correctness": 0.9, "refusal": 0.95, "contrast": 0.8}))
    metrics = gate_metrics_from_files(str(lm_eval), str(ragas), str(judge))
    assert metrics["judge/correctness"] == pytest.approx(0.9)
    assert metrics["judge/refusal"] == pytest.approx(0.95)
    assert metrics["judge/contrast"] == pytest.approx(0.8)
    assert all("," not in name for name in metrics)
    # Round trip: the judge block reads back through the MLflow seam.
    _, _, judge_scores = gate_inputs_from_metrics(metrics)
    assert judge_scores == {"correctness": 0.9, "refusal": 0.95, "contrast": 0.8}


def test_gate_metrics_from_files_judge_only(tmp_path):
    # A judge-only in-cluster run passes only the judge file (the MCQ and
    # RAGAS legs are disabled): the logged run carries judge metrics only.
    judge = tmp_path / "judge.json"
    judge.write_text(json.dumps({"correctness": 0.9, "refusal": 0.95, "contrast": 0.8}))
    metrics = gate_metrics_from_files(None, None, str(judge))
    assert metrics == {"judge/correctness": 0.9, "judge/refusal": 0.95, "judge/contrast": 0.8}
    # Round trip in the judge-only mode the gate uses for such runs.
    accuracy, ragas, judge_scores = gate_inputs_from_metrics(metrics, require_composite=False)
    assert accuracy is None
    assert ragas == {}
    assert judge_scores == {"correctness": 0.9, "refusal": 0.95, "contrast": 0.8}


def test_gate_metrics_from_files_requires_at_least_one_file():
    with pytest.raises(ValueError, match="at least one results file"):
        gate_metrics_from_files(None, None)


def test_gate_metrics_from_files_rejects_incomplete_judge_results(result_files, tmp_path):
    lm_eval, ragas = result_files
    judge = tmp_path / "judge.json"
    judge.write_text(json.dumps({"correctness": 0.9}))  # refusal missing
    with pytest.raises(ValueError, match="refusal"):
        gate_metrics_from_files(str(lm_eval), str(ragas), str(judge))


def test_gate_metrics_from_files_applies_acc_key_precedence(tmp_path):
    # lm-eval 0.4.x can emit both "acc,none" and "acc" for one task;
    # the LM_EVAL_ACC_KEYS order must win regardless of JSON key order.
    # (The round-trip test can't catch a precedence regression: both
    # sides of the round trip share that order.)
    lm_eval = tmp_path / "lm-eval.json"
    lm_eval.write_text(json.dumps({"results": {"telecom_qa": {"acc": 0.6, "acc,none": 0.8}}}))
    ragas = tmp_path / "ragas.json"
    ragas.write_text(json.dumps({name: 0.75 for name in RAGAS_METRICS}))
    metrics = gate_metrics_from_files(str(lm_eval), str(ragas))
    assert metrics["telecom_qa/acc"] == pytest.approx(0.8)


def test_gate_metrics_from_files_requires_task_accuracy(tmp_path):
    lm_eval = tmp_path / "lm-eval.json"
    lm_eval.write_text(json.dumps({"results": {"telecom_qa": {"f1": 0.5}}}))
    ragas = tmp_path / "ragas.json"
    ragas.write_text(json.dumps({name: 0.75 for name in RAGAS_METRICS}))
    with pytest.raises(ValueError, match="no accuracy metric"):
        gate_metrics_from_files(str(lm_eval), str(ragas))


def test_gate_metrics_from_files_requires_tasks(tmp_path):
    lm_eval = tmp_path / "lm-eval.json"
    lm_eval.write_text(json.dumps({"results": {}}))
    ragas = tmp_path / "ragas.json"
    ragas.write_text(json.dumps({name: 0.75 for name in RAGAS_METRICS}))
    with pytest.raises(ValueError, match="no tasks"):
        gate_metrics_from_files(str(lm_eval), str(ragas))


def make_client(handler) -> MlflowEvalsClient:
    return MlflowEvalsClient(
        BASE_URL,
        workspace="noka",
        token="test-token",
        transport=httpx.MockTransport(handler),
    )


def log_handler(seen, *, experiment_exists=True, not_found_dialect="http404"):
    """Handler answering the four write-side calls, recording requests."""

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        path = request.url.path
        if path.endswith("/experiments/get-by-name"):
            assert request.method == "GET"
            if experiment_exists:
                return httpx.Response(200, json={"experiment": {"experiment_id": EXPERIMENT_ID}})
            if not_found_dialect == "empty200":
                # Some MLflow fronts normalize 404s into 200 + empty body.
                return httpx.Response(200, json={})
            return httpx.Response(
                404, json={"error_code": "RESOURCE_DOES_NOT_EXIST", "message": "no such"}
            )
        if path.endswith("/experiments/create"):
            return httpx.Response(200, json={"experiment_id": "9"})
        if path.endswith("/runs/create"):
            return httpx.Response(200, json={"run": {"info": {"run_id": RUN_ID}}})
        if path.endswith("/runs/log-batch"):
            return httpx.Response(200, json={})
        if path.endswith("/runs/update"):
            return httpx.Response(200, json={})
        raise AssertionError(f"unexpected request: {request.method} {path}")

    return handler


def test_log_finished_run_creates_logs_and_finishes():
    seen: list[httpx.Request] = []
    run_id = make_client(log_handler(seen)).log_finished_run(
        "noka-evals", METRICS, run_name="noka-in-cluster"
    )
    assert run_id == RUN_ID
    by_path = {request.url.path.rsplit("/", 1)[-1]: request for request in seen}
    assert list(by_path) == ["get-by-name", "create", "log-batch", "update"]
    run_create = json.loads(by_path["create"].content)
    assert run_create["experiment_id"] == EXPERIMENT_ID
    assert run_create["tags"] == [{"key": "mlflow.runName", "value": "noka-in-cluster"}]
    log_batch = json.loads(by_path["log-batch"].content)
    assert log_batch["run_id"] == RUN_ID
    assert {metric["key"]: metric["value"] for metric in log_batch["metrics"]} == METRICS
    assert all(metric["step"] == 0 for metric in log_batch["metrics"])
    assert json.loads(by_path["update"].content) == {"run_id": RUN_ID, "status": "FINISHED"}
    # Every request carries the platform-MLflow auth protocol.
    for request in seen:
        assert request.headers["Authorization"] == "Bearer test-token"
        assert request.headers["X-MLFLOW-WORKSPACE"] == "noka"


@pytest.mark.parametrize("not_found_dialect", ["http404", "empty200"])
def test_log_finished_run_creates_missing_experiment(not_found_dialect):
    # Both not-found dialects _experiment_id handles — a structured 404 and
    # a 200 with no experiment body — must reach the create path.
    seen: list[httpx.Request] = []
    run_id = make_client(
        log_handler(seen, experiment_exists=False, not_found_dialect=not_found_dialect)
    ).log_finished_run("noka-evals", METRICS)
    assert run_id == RUN_ID
    create_experiment = [
        request for request in seen if request.url.path.endswith("/experiments/create")
    ]
    assert json.loads(create_experiment[0].content) == {"name": "noka-evals"}
    # The new experiment's id feeds the run creation.
    run_create = [
        json.loads(request.content) for request in seen if request.url.path.endswith("/runs/create")
    ][0]
    assert run_create["experiment_id"] == "9"


def test_log_finished_run_omits_run_name_tag_when_unnamed():
    seen: list[httpx.Request] = []
    make_client(log_handler(seen)).log_finished_run("noka-evals", METRICS)
    run_create = [
        json.loads(request.content) for request in seen if request.url.path.endswith("/runs/create")
    ][0]
    assert run_create["tags"] == []


def test_log_finished_run_surfaces_http_error_code():
    # Mid-flow RBAC failure: the experiment lookup succeeds, then run
    # creation is denied (the lookup-error test below fails on the first
    # call instead — the two cover different call sites).
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/experiments/get-by-name"):
            return httpx.Response(200, json={"experiment": {"experiment_id": EXPERIMENT_ID}})
        return httpx.Response(403, json={"error_code": "PERMISSION_DENIED", "message": "no"})

    with pytest.raises(MlflowResultsError) as excinfo:
        make_client(handler).log_finished_run("noka-evals", METRICS)
    assert excinfo.value.error_code == "PERMISSION_DENIED"


def test_log_finished_run_log_batch_failure_leaves_run_unfinished():
    # Crash-mid-log contract: a failed log-batch must surface as an error
    # and never fall through to runs/update — a run marked FINISHED with
    # partial metrics would silently feed the promotion gate. The read
    # side's FINISHED filter is the gate's only protection here.
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        path = request.url.path
        if path.endswith("/experiments/get-by-name"):
            return httpx.Response(200, json={"experiment": {"experiment_id": EXPERIMENT_ID}})
        if path.endswith("/runs/create"):
            return httpx.Response(200, json={"run": {"info": {"run_id": RUN_ID}}})
        if path.endswith("/runs/log-batch"):
            return httpx.Response(500, json={"error_code": "INTERNAL_ERROR", "message": "boom"})
        raise AssertionError(f"unexpected request: {request.url.path}")

    with pytest.raises(MlflowResultsError, match="log-batch") as excinfo:
        make_client(handler).log_finished_run("noka-evals", METRICS)
    assert excinfo.value.error_code == "INTERNAL_ERROR"
    # The run was never marked FINISHED: no runs/update request was sent.
    assert not any(request.url.path.endswith("/runs/update") for request in seen)


def test_log_finished_run_surfaces_missing_run_id():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/experiments/get-by-name"):
            return httpx.Response(200, json={"experiment": {"experiment_id": EXPERIMENT_ID}})
        if request.url.path.endswith("/runs/create"):
            return httpx.Response(200, json={"run": {"info": {}}})
        return httpx.Response(200, json={})

    with pytest.raises(MlflowResultsError, match="no run_id"):
        make_client(handler).log_finished_run("noka-evals", METRICS)


def test_log_finished_run_propagates_unrelated_lookup_errors():
    # A get-by-name failure that is NOT RESOURCE_DOES_NOT_EXIST (here:
    # a permission denial) must surface, not fall through to a create.
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(403, json={"error_code": "PERMISSION_DENIED", "message": "no"})

    with pytest.raises(MlflowResultsError, match="HTTP 403"):
        make_client(handler).log_finished_run("noka-evals", METRICS)


def test_log_finished_run_survives_experiment_create_race():
    # Two concurrent first-ever log_finished_run calls race on experiment
    # creation: the loser of experiments/create gets HTTP 400
    # RESOURCE_ALREADY_EXISTS (APPENG-7119). One lookup retry must
    # resolve the race — the winner's experiment exists by then.
    seen: list[httpx.Request] = []
    state = {"experiment_exists": False}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        path = request.url.path
        if path.endswith("/experiments/get-by-name"):
            if state["experiment_exists"]:
                return httpx.Response(200, json={"experiment": {"experiment_id": EXPERIMENT_ID}})
            # The other writer creates the experiment right after this
            # first (not-found) lookup returns.
            state["experiment_exists"] = True
            return httpx.Response(
                404, json={"error_code": "RESOURCE_DOES_NOT_EXIST", "message": "no such"}
            )
        if path.endswith("/experiments/create"):
            return httpx.Response(
                400, json={"error_code": "RESOURCE_ALREADY_EXISTS", "message": "already exists"}
            )
        if path.endswith("/runs/create"):
            return httpx.Response(200, json={"run": {"info": {"run_id": RUN_ID}}})
        return httpx.Response(200, json={})

    run_id = make_client(handler).log_finished_run("noka-evals", METRICS)
    assert run_id == RUN_ID
    # Exactly one lookup retry: get-by-name, create, get-by-name, then
    # the run flow. No retry loop hammering a genuinely broken server.
    lookups = [r for r in seen if r.url.path.endswith("/experiments/get-by-name")]
    assert len(lookups) == 2
    run_create = [json.loads(r.content) for r in seen if r.url.path.endswith("/runs/create")][0]
    assert run_create["experiment_id"] == EXPERIMENT_ID


def test_log_finished_run_race_retry_surfaces_persistent_absence():
    # The retry is exactly one: if the experiment still does not exist
    # after the RESOURCE_ALREADY_EXISTS, the not-found error surfaces
    # instead of retrying or creating again. MLflow reserves the names of
    # soft-deleted experiments, so this exact wire pattern (create says
    # the name is taken, lookup says it is free) is most often a
    # soft-deleted experiment holding the name — the error must say so,
    # not a bare "not found" right after an "already exists".
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        path = request.url.path
        if path.endswith("/experiments/get-by-name"):
            return httpx.Response(
                404, json={"error_code": "RESOURCE_DOES_NOT_EXIST", "message": "no such"}
            )
        if path.endswith("/experiments/create"):
            return httpx.Response(
                400, json={"error_code": "RESOURCE_ALREADY_EXISTS", "message": "already exists"}
            )
        raise AssertionError(f"unexpected request: {request.url.path}")

    with pytest.raises(MlflowResultsError, match="soft-deleted") as excinfo:
        make_client(handler).log_finished_run("noka-evals", METRICS)
    assert excinfo.value.error_code == "RESOURCE_DOES_NOT_EXIST"
    assert "restore" in str(excinfo.value)
    # Exactly one lookup retry before the error — no retry loop.
    lookups = [r for r in seen if r.url.path.endswith("/experiments/get-by-name")]
    assert len(lookups) == 2


def test_log_finished_run_propagates_unrelated_create_errors():
    # A create failure that is NOT RESOURCE_ALREADY_EXISTS (here: a
    # server error) must surface, not be mistaken for a lost race.
    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith("/experiments/get-by-name"):
            return httpx.Response(
                404, json={"error_code": "RESOURCE_DOES_NOT_EXIST", "message": "no such"}
            )
        if path.endswith("/experiments/create"):
            return httpx.Response(500, json={"error_code": "INTERNAL_ERROR", "message": "boom"})
        raise AssertionError(f"unexpected request: {request.url.path}")

    with pytest.raises(MlflowResultsError, match="HTTP 500"):
        make_client(handler).log_finished_run("noka-evals", METRICS)


def test_log_finished_run_requires_create_response_id():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/experiments/get-by-name"):
            return httpx.Response(
                404, json={"error_code": "RESOURCE_DOES_NOT_EXIST", "message": "no such"}
            )
        if request.url.path.endswith("/experiments/create"):
            return httpx.Response(200, json={})
        raise AssertionError(f"unexpected request: {request.url.path}")

    with pytest.raises(MlflowResultsError, match="no id"):
        make_client(handler).log_finished_run("noka-evals", METRICS)


def test_cli_logs_and_prints(result_files, monkeypatch, capsys):
    lm_eval, ragas = result_files

    class FakeClient:
        def __enter__(self):
            return self

        def __exit__(self, *exc_info):
            return None

        def log_finished_run(self, experiment_name, metrics, run_name=None):
            assert experiment_name == "noka-evals"
            assert metrics == METRICS
            assert run_name == "nightly"
            return RUN_ID

    monkeypatch.setattr(MlflowEvalsClient, "from_env", lambda transport=None: FakeClient())
    code = mlflow_log.main(
        [
            "--lm-eval",
            str(lm_eval),
            "--ragas",
            str(ragas),
            "--experiment",
            "noka-evals",
            "--run-name",
            "nightly",
        ]
    )
    assert code == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed == {"experiment": "noka-evals", "run_id": RUN_ID, "metrics": METRICS}


def test_cli_logs_judge_metrics(result_files, tmp_path, monkeypatch, capsys):
    lm_eval, ragas = result_files
    judge = tmp_path / "judge.json"
    judge.write_text(json.dumps({"correctness": 0.9, "refusal": 0.95, "contrast": 0.8}))

    class FakeClient:
        def __enter__(self):
            return self

        def __exit__(self, *exc_info):
            return None

        def log_finished_run(self, experiment_name, metrics, run_name=None):
            assert metrics["judge/correctness"] == pytest.approx(0.9)
            assert metrics["judge/refusal"] == pytest.approx(0.95)
            assert metrics["judge/contrast"] == pytest.approx(0.8)
            assert metrics["telecom_qa/acc"] == pytest.approx(0.8)
            return RUN_ID

    monkeypatch.setattr(MlflowEvalsClient, "from_env", lambda transport=None: FakeClient())
    code = mlflow_log.main(
        [
            "--lm-eval",
            str(lm_eval),
            "--ragas",
            str(ragas),
            "--judge",
            str(judge),
            "--experiment",
            "noka-evals",
        ]
    )
    assert code == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["metrics"]["judge/refusal"] == pytest.approx(0.95)


def test_cli_reports_errors(result_files, monkeypatch, capsys):
    lm_eval, ragas = result_files

    class FailingClient:
        def __enter__(self):
            return self

        def __exit__(self, *exc_info):
            return None

        def log_finished_run(self, experiment_name, metrics, run_name=None):
            raise MlflowResultsError("MLflow /runs/create failed: HTTP 403 forbidden")

    monkeypatch.setattr(MlflowEvalsClient, "from_env", lambda transport=None: FailingClient())
    code = mlflow_log.main(
        ["--lm-eval", str(lm_eval), "--ragas", str(ragas), "--experiment", "noka-evals"]
    )
    assert code == 1
    assert "HTTP 403" in capsys.readouterr().err


def test_cli_reports_missing_input_file(tmp_path, capsys):
    # The job's most likely failure mode (a leg never wrote its results)
    # must hit the ERROR + exit-1 contract, not a raw traceback.
    code = mlflow_log.main(
        [
            "--lm-eval",
            str(tmp_path / "missing.json"),
            "--ragas",
            str(tmp_path / "ragas.json"),
            "--experiment",
            "noka-evals",
        ]
    )
    assert code == 1
    assert "ERROR:" in capsys.readouterr().err


def test_cli_reports_malformed_input_file(tmp_path, capsys):
    # A truncated results JSON (e.g. the pod was killed mid-write).
    lm_eval = tmp_path / "lm-eval.json"
    lm_eval.write_text('{"results": {"telecom_qa": {"acc,none"')
    ragas = tmp_path / "ragas.json"
    ragas.write_text("{}")
    code = mlflow_log.main(
        ["--lm-eval", str(lm_eval), "--ragas", str(ragas), "--experiment", "noka-evals"]
    )
    assert code == 1
    assert "ERROR:" in capsys.readouterr().err


def test_cli_reports_null_metric_value(tmp_path, capsys):
    # A null acc value (a task that produced no score) is the adjacent
    # shape of the truncated-JSON failure mode: the guard's value is the
    # message naming the task and key — without it the job prints an
    # opaque float() TypeError the operator cannot act on.
    lm_eval = tmp_path / "lm-eval.json"
    lm_eval.write_text(json.dumps({"results": {"telecom_qa": {"acc,none": None}}}))
    ragas = tmp_path / "ragas.json"
    ragas.write_text(json.dumps({name: 0.75 for name in RAGAS_METRICS}))
    code = mlflow_log.main(
        ["--lm-eval", str(lm_eval), "--ragas", str(ragas), "--experiment", "noka-evals"]
    )
    assert code == 1
    stderr = capsys.readouterr().err
    assert "ERROR: lm-eval metric telecom_qa/acc,none is null" in stderr
    assert "Traceback" not in stderr


def test_cli_reports_null_ragas_metric(tmp_path, result_files, capsys):
    lm_eval, ragas = result_files
    scores = {name: 0.75 for name in RAGAS_METRICS}
    scores[RAGAS_METRICS[0]] = None
    ragas.write_text(json.dumps(scores))
    code = mlflow_log.main(
        ["--lm-eval", str(lm_eval), "--ragas", str(ragas), "--experiment", "noka-evals"]
    )
    assert code == 1
    stderr = capsys.readouterr().err
    assert f"ERROR: ragas metric {RAGAS_METRICS[0]} is null" in stderr
    assert "Traceback" not in stderr


@pytest.mark.parametrize(
    ("lm_eval_payload", "expected_error"),
    [
        ("[]", "lm-eval results JSON must be an object"),
        ('{"results": []}', "lm-eval results JSON 'results' value must be an object"),
    ],
)
def test_cli_reports_non_object_results_json(tmp_path, capsys, lm_eval_payload, expected_error):
    # A non-object results JSON (or a non-object "results" value) would
    # otherwise die in AttributeError — outside the ERROR + exit-1
    # contract. The message must name the shape problem.
    lm_eval = tmp_path / "lm-eval.json"
    lm_eval.write_text(lm_eval_payload)
    ragas = tmp_path / "ragas.json"
    ragas.write_text(json.dumps({name: 0.75 for name in RAGAS_METRICS}))
    code = mlflow_log.main(
        ["--lm-eval", str(lm_eval), "--ragas", str(ragas), "--experiment", "noka-evals"]
    )
    assert code == 1
    stderr = capsys.readouterr().err
    assert f"ERROR: {expected_error}" in stderr
    assert "Traceback" not in stderr


@pytest.mark.parametrize("ragas_payload", ["[]", "{}", '{"unrelated": 0.5}'])
def test_cli_reports_empty_ragas_results(tmp_path, result_files, capsys, ragas_payload):
    # The silent failure round 7 blocked on: an empty or key-mismatched
    # ragas.json used to return {} — the CLI logged a run with no RAGAS
    # metrics and exited 0, and the failure only surfaced two stages
    # later at evals-gate as an MLflow-pointing error. Empty must be an
    # error at this stage.
    lm_eval, ragas = result_files
    ragas.write_text(ragas_payload)
    code = mlflow_log.main(
        ["--lm-eval", str(lm_eval), "--ragas", str(ragas), "--experiment", "noka-evals"]
    )
    assert code == 1
    stderr = capsys.readouterr().err
    assert "ERROR: ragas results" in stderr
    assert "Traceback" not in stderr


def test_cli_reports_invalid_tracking_uri(tmp_path, result_files, monkeypatch, capsys):
    # A malformed MLFLOW_TRACKING_URI makes httpx.Request raise
    # InvalidURL at construction — not a TransportError, so it escaped
    # the CLI's tuple. _request wraps it at the seam now.
    lm_eval, ragas = result_files
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "https://[::1")
    monkeypatch.setenv("MLFLOW_WORKSPACE", "noka")
    monkeypatch.setenv("MLFLOW_TRACKING_TOKEN", "token")
    code = mlflow_log.main(
        ["--lm-eval", str(lm_eval), "--ragas", str(ragas), "--experiment", "noka-evals"]
    )
    assert code == 1
    stderr = capsys.readouterr().err
    assert "ERROR: MLflow" in stderr
    assert "Traceback" not in stderr


def test_cli_reports_non_object_200_body(result_files, monkeypatch, capsys):
    # A 200 with a valid-JSON non-object body (a gateway/route
    # misconfiguration answering with a JSON array) used to pass through
    # _request and die as AttributeError — outside the ERROR + exit-1
    # contract. _request rejects it at the seam now.
    lm_eval, ragas = result_files

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=[1, 2, 3])

    monkeypatch.setattr(
        MlflowEvalsClient,
        "from_env",
        lambda transport=None: MlflowEvalsClient(
            "https://mlflow.example.svc:8443",
            workspace="noka",
            token="test-token",
            transport=httpx.MockTransport(handler),
        ),
    )
    code = mlflow_log.main(
        ["--lm-eval", str(lm_eval), "--ragas", str(ragas), "--experiment", "noka-evals"]
    )
    assert code == 1
    stderr = capsys.readouterr().err
    assert "ERROR: MLflow" in stderr
    assert "non-object" in stderr
    assert "Traceback" not in stderr


def test_cli_reports_non_finite_ragas_metric(tmp_path, result_files, capsys):
    # A bare NaN literal parses via json.load and used to pass the loader:
    # the CLI logged a run whose gate report was invalid strict JSON.
    lm_eval, ragas = result_files
    scores = {name: 0.75 for name in RAGAS_METRICS}
    scores[RAGAS_METRICS[0]] = float("nan")
    ragas.write_text(json.dumps(scores))
    code = mlflow_log.main(
        ["--lm-eval", str(lm_eval), "--ragas", str(ragas), "--experiment", "noka-evals"]
    )
    assert code == 1
    stderr = capsys.readouterr().err
    assert f"ERROR: ragas metric {RAGAS_METRICS[0]} is not finite" in stderr
    assert "Traceback" not in stderr


def test_cli_reports_non_finite_lm_eval_metric(tmp_path, capsys):
    # A bare Infinity literal parses via json.load and used to be logged
    # as-is — a run that gates passed=True on corrupt data.
    lm_eval = tmp_path / "lm-eval.json"
    lm_eval.write_text(json.dumps({"results": {"telecom_qa": {"acc,none": float("inf")}}}))
    ragas = tmp_path / "ragas.json"
    ragas.write_text(json.dumps({name: 0.75 for name in RAGAS_METRICS}))
    code = mlflow_log.main(
        ["--lm-eval", str(lm_eval), "--ragas", str(ragas), "--experiment", "noka-evals"]
    )
    assert code == 1
    stderr = capsys.readouterr().err
    assert "ERROR: lm-eval metric telecom_qa/acc,none is not finite" in stderr
    assert "Traceback" not in stderr
