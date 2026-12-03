"""Tests for the promotion gate CLI (file mode and MLflow experiment mode)."""

import json

import httpx
import pytest
from evals import gate, mlflow_results
from evals.composite import RAGAS_METRICS
from evals.mlflow_results import MlflowEvalsClient

PASSING_JUDGE = {"judge/correctness": 0.9, "judge/refusal": 0.95, "judge/contrast": 0.8}


@pytest.fixture(autouse=True)
def clean_threshold_env(monkeypatch):
    """Gate tests must not inherit the operator's threshold/judge overrides."""
    for name in (
        "EVAL_JUDGE_CORRECTNESS_THRESHOLD",
        "EVAL_JUDGE_REFUSAL_THRESHOLD",
        "EVAL_JUDGE_REQUIRED",
        "EVAL_COMPOSITE_REQUIRED",
    ):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def result_files(tmp_path):
    lm_eval = tmp_path / "lm-eval.json"
    lm_eval.write_text(json.dumps({"results": {"telecom_qa": {"acc,none": 0.8}}}))
    ragas = tmp_path / "ragas.json"
    ragas.write_text(json.dumps({name: 0.8 for name in RAGAS_METRICS}))
    report = tmp_path / "gate.json"
    return lm_eval, ragas, report


def judge_file(tmp_path, correctness=0.9, refusal=0.95, contrast=0.8):
    path = tmp_path / "judge.json"
    path.write_text(
        json.dumps({"correctness": correctness, "refusal": refusal, "contrast": contrast})
    )
    return path


def fake_mlflow_client(metrics):
    class FakeClient:
        def __enter__(self):
            return self

        def __exit__(self, *exc_info):
            return None

        def latest_run_metrics(self, experiment_name, run_name=None):
            return metrics

    return FakeClient


def test_file_mode_passes(result_files, capsys):
    lm_eval, ragas, report = result_files
    code = gate.main(["--lm-eval", str(lm_eval), "--ragas", str(ragas), "--output", str(report)])
    body = json.loads(report.read_text())
    assert code == 0
    assert body["passed"] is True
    assert body["composite"] == pytest.approx(0.8)
    assert body["source"] == "files"
    assert json.loads(capsys.readouterr().out)["passed"] is True


def test_file_mode_with_judge_passes(result_files, tmp_path):
    lm_eval, ragas, report = result_files
    code = gate.main(
        [
            "--lm-eval",
            str(lm_eval),
            "--ragas",
            str(ragas),
            "--judge",
            str(judge_file(tmp_path)),
            "--output",
            str(report),
        ]
    )
    body = json.loads(report.read_text())
    assert code == 0
    assert body["passed"] is True
    assert body["judge"]["correctness"] == pytest.approx(0.9)
    assert body["judge"]["refusal"] == pytest.approx(0.95)
    assert body["judge"]["thresholds"] == {"correctness": 0.75, "refusal": 0.90}


def test_file_mode_with_judge_fails_on_low_refusal(result_files, tmp_path):
    lm_eval, ragas, report = result_files
    code = gate.main(
        [
            "--lm-eval",
            str(lm_eval),
            "--ragas",
            str(ragas),
            # Composite is 0.8 (passing); refusal 0.5 drags only the judge gate.
            "--judge",
            str(judge_file(tmp_path, refusal=0.5)),
            "--output",
            str(report),
        ]
    )
    body = json.loads(report.read_text())
    assert code == 1
    assert body["passed"] is False
    assert body["composite"] == pytest.approx(0.8)  # composite itself still passes


def test_file_mode_with_judge_fails_on_low_correctness(result_files, tmp_path):
    lm_eval, ragas, report = result_files
    code = gate.main(
        [
            "--lm-eval",
            str(lm_eval),
            "--ragas",
            str(ragas),
            "--judge",
            str(judge_file(tmp_path, correctness=0.6)),
            "--output",
            str(report),
        ]
    )
    assert code == 1
    assert json.loads(report.read_text())["passed"] is False


def test_file_mode_threshold_env_overrides(result_files, tmp_path, monkeypatch):
    lm_eval, ragas, report = result_files
    monkeypatch.setenv("EVAL_JUDGE_CORRECTNESS_THRESHOLD", "0.95")
    monkeypatch.setenv("EVAL_JUDGE_REFUSAL_THRESHOLD", "0.99")
    code = gate.main(
        [
            "--lm-eval",
            str(lm_eval),
            "--ragas",
            str(ragas),
            "--judge",
            str(judge_file(tmp_path, correctness=0.9, refusal=0.95)),
            "--output",
            str(report),
        ]
    )
    body = json.loads(report.read_text())
    assert code == 1  # 0.9/0.95 below the raised thresholds
    assert body["judge"]["thresholds"] == {"correctness": 0.95, "refusal": 0.99}


def test_file_mode_invalid_threshold_env_errors(result_files, tmp_path, monkeypatch, capsys):
    lm_eval, ragas, _ = result_files
    monkeypatch.setenv("EVAL_JUDGE_CORRECTNESS_THRESHOLD", "1.5")
    code = gate.main(
        [
            "--lm-eval",
            str(lm_eval),
            "--ragas",
            str(ragas),
            "--judge",
            str(judge_file(tmp_path)),
        ]
    )
    assert code == 1
    assert "must be between 0.0 and 1.0" in capsys.readouterr().err


def test_file_mode_non_numeric_threshold_env_errors(result_files, tmp_path, monkeypatch, capsys):
    lm_eval, ragas, _ = result_files
    monkeypatch.setenv("EVAL_JUDGE_REFUSAL_THRESHOLD", "high")
    code = gate.main(
        [
            "--lm-eval",
            str(lm_eval),
            "--ragas",
            str(ragas),
            "--judge",
            str(judge_file(tmp_path)),
        ]
    )
    assert code == 1
    assert "must be a number" in capsys.readouterr().err


def test_file_mode_requires_ragas_with_lm_eval(result_files):
    lm_eval, _, _ = result_files
    with pytest.raises(SystemExit):
        gate.main(["--lm-eval", str(lm_eval)])


def test_file_mode_requires_lm_eval_with_ragas(result_files):
    _, ragas, _ = result_files
    with pytest.raises(SystemExit):
        gate.main(["--ragas", str(ragas)])


def test_file_mode_requires_at_least_one_input(result_files):
    with pytest.raises(SystemExit):
        gate.main([])


def test_file_mode_judge_only_passes(result_files, tmp_path):
    # Judge-only gate (composite legs skipped): --judge alone, the same
    # verdict a judge-only in-cluster run gets.
    _, _, report = result_files
    code = gate.main(["--judge", str(judge_file(tmp_path)), "--output", str(report)])
    body = json.loads(report.read_text())
    assert code == 0
    assert body["passed"] is True
    assert body["gate_mode"] == "judge-only"
    assert "composite" not in body


def test_file_mode_judge_only_fails_on_low_refusal(result_files, tmp_path):
    _, _, report = result_files
    code = gate.main(["--judge", str(judge_file(tmp_path, refusal=0.5)), "--output", str(report)])
    body = json.loads(report.read_text())
    assert code == 1
    assert body["passed"] is False
    assert body["judge"]["refusal"] == pytest.approx(0.5)


def test_experiment_mode_reads_latest_mlflow_run(result_files, monkeypatch):
    _, _, report = result_files
    monkeypatch.setattr(
        MlflowEvalsClient,
        "from_env",
        lambda transport=None: fake_mlflow_client(
            {"acc": 0.6, **{name: 0.8 for name in RAGAS_METRICS}, **PASSING_JUDGE}
        )(),
    )
    code = gate.main(["--experiment", "noka-evals", "--output", str(report)])
    body = json.loads(report.read_text())
    assert code == 0
    assert body["passed"] is True
    assert body["composite"] == pytest.approx(0.7)
    assert body["source"] == "noka-evals"


def test_experiment_mode_pins_run_name(result_files, monkeypatch):
    # The in-cluster eval job gates on the run it just logged (--run-name
    # evals-<runId>), never the experiment's latest FINISHED run.
    _, _, report = result_files

    class PinnedClient(fake_mlflow_client({})):
        def latest_run_metrics(self, experiment_name, run_name=None):
            assert experiment_name == "noka-evals"
            assert run_name == "evals-20261201095900"
            return {"acc": 0.6, **{name: 0.8 for name in RAGAS_METRICS}, **PASSING_JUDGE}

    monkeypatch.setattr(MlflowEvalsClient, "from_env", lambda transport=None: PinnedClient())
    code = gate.main(
        [
            "--experiment",
            "noka-evals",
            "--run-name",
            "evals-20261201095900",
            "--output",
            str(report),
        ]
    )
    body = json.loads(report.read_text())
    assert code == 0
    assert body["passed"] is True
    assert body["source"] == "noka-evals/evals-20261201095900"


def test_experiment_mode_fails_below_threshold(result_files, monkeypatch):
    _, _, report = result_files
    monkeypatch.setattr(
        MlflowEvalsClient,
        "from_env",
        lambda transport=None: fake_mlflow_client(
            {"acc": 0.0, **{name: 0.0 for name in RAGAS_METRICS}, **PASSING_JUDGE}
        )(),
    )
    code = gate.main(["--experiment", "noka-evals", "--output", str(report)])
    assert code == 1
    assert json.loads(report.read_text())["passed"] is False


def test_experiment_mode_fails_on_low_judge_scores(result_files, monkeypatch):
    _, _, report = result_files
    monkeypatch.setattr(
        MlflowEvalsClient,
        "from_env",
        lambda transport=None: fake_mlflow_client(
            {
                "acc": 0.8,
                **{name: 0.8 for name in RAGAS_METRICS},
                "judge/correctness": 0.5,
                "judge/refusal": 0.95,
            }
        )(),
    )
    code = gate.main(["--experiment", "noka-evals", "--output", str(report)])
    assert code == 1
    assert json.loads(report.read_text())["passed"] is False


def test_experiment_mode_without_judge_metrics_errors(result_files, monkeypatch, capsys):
    # Fail-closed: a run without judge metrics predates the judge leg and
    # must not gate as if it had passed it.
    _, _, report = result_files
    monkeypatch.setattr(
        MlflowEvalsClient,
        "from_env",
        lambda transport=None: fake_mlflow_client(
            {"acc": 0.8, **{name: 0.8 for name in RAGAS_METRICS}}
        )(),
    )
    code = gate.main(["--experiment", "noka-evals", "--output", str(report)])
    assert code == 1
    stderr = capsys.readouterr().err
    assert "ERROR:" in stderr and "judge" in stderr
    assert "Traceback" not in stderr


def test_experiment_mode_judge_not_required_gates_composite_only(result_files, monkeypatch):
    # The eval Job's judge toggle off: it sets EVAL_JUDGE_REQUIRED=false,
    # so its own judge-less run gates composite-only instead of
    # fail-closing on the missing judge metrics.
    _, _, report = result_files
    monkeypatch.setenv("EVAL_JUDGE_REQUIRED", "false")
    monkeypatch.setattr(
        MlflowEvalsClient,
        "from_env",
        lambda transport=None: fake_mlflow_client(
            {"acc": 0.8, **{name: 0.8 for name in RAGAS_METRICS}}
        )(),
    )
    code = gate.main(["--experiment", "noka-evals", "--output", str(report)])
    body = json.loads(report.read_text())
    assert code == 0
    assert body["passed"] is True
    assert "judge" not in body  # legacy composite-only report shape


def test_experiment_mode_judge_only_run_gates_on_judge_thresholds(result_files, monkeypatch):
    # The eval Job's composite legs off (judge-only smoke run): it sets
    # EVAL_COMPOSITE_REQUIRED=false, so its own run gates on the judge
    # thresholds alone instead of fail-closing on the missing MCQ/RAGAS
    # metrics.
    _, _, report = result_files
    monkeypatch.setenv("EVAL_COMPOSITE_REQUIRED", "false")
    monkeypatch.setattr(
        MlflowEvalsClient,
        "from_env",
        lambda transport=None: fake_mlflow_client(PASSING_JUDGE)(),
    )
    code = gate.main(["--experiment", "noka-evals", "--output", str(report)])
    body = json.loads(report.read_text())
    assert code == 0
    assert body["passed"] is True
    assert body["gate_mode"] == "judge-only"
    assert "composite" not in body


def test_experiment_mode_judge_only_ignores_partial_composite_metrics(result_files, monkeypatch):
    # One composite leg ran (MCQ), the other skipped: a partial composite
    # is not a verdict — the judge thresholds alone gate.
    _, _, report = result_files
    monkeypatch.setenv("EVAL_COMPOSITE_REQUIRED", "false")
    monkeypatch.setattr(
        MlflowEvalsClient,
        "from_env",
        lambda transport=None: fake_mlflow_client({"acc": 0.8, **PASSING_JUDGE})(),
    )
    code = gate.main(["--experiment", "noka-evals", "--output", str(report)])
    body = json.loads(report.read_text())
    assert code == 0
    assert body["gate_mode"] == "judge-only"
    assert "composite" not in body


def test_experiment_mode_composite_required_missing_ragas_errors(result_files, monkeypatch, capsys):
    # Fail-closed default: a run missing composite-leg metrics (here
    # RAGAS) is broken, not judge-only — only the Job's explicit
    # EVAL_COMPOSITE_REQUIRED=false relaxes that.
    _, _, report = result_files
    monkeypatch.setattr(
        MlflowEvalsClient,
        "from_env",
        lambda transport=None: fake_mlflow_client({"acc": 0.8, **PASSING_JUDGE})(),
    )
    code = gate.main(["--experiment", "noka-evals", "--output", str(report)])
    assert code == 1
    stderr = capsys.readouterr().err
    assert "ERROR:" in stderr and "RAGAS" in stderr
    assert "Traceback" not in stderr


def test_experiment_mode_no_gate_inputs_fails_closed(result_files, monkeypatch, capsys):
    # Both required envs overridden false and the run carries nothing to
    # score: a gate with no inputs must not pass by silence.
    _, _, report = result_files
    monkeypatch.setenv("EVAL_JUDGE_REQUIRED", "false")
    monkeypatch.setenv("EVAL_COMPOSITE_REQUIRED", "false")
    monkeypatch.setattr(
        MlflowEvalsClient,
        "from_env",
        lambda transport=None: fake_mlflow_client({})(),
    )
    code = gate.main(["--experiment", "noka-evals", "--output", str(report)])
    assert code == 1
    stderr = capsys.readouterr().err
    assert "ERROR: no gate inputs" in stderr


def test_experiment_mode_mlflow_errors_print_error_not_a_traceback(
    result_files, monkeypatch, capsys
):
    # Same contract as evals-mlflow-log: a missing run or a transport
    # failure must exit 1 with "ERROR: <msg>" on stderr, not a raw
    # traceback — the in-cluster job's log is the evidence the wait
    # script's failure message points at.
    from evals.mlflow_results import MlflowResultsError

    class FakeClient:
        def __enter__(self):
            return self

        def __exit__(self, *exc_info):
            return None

        def latest_run_metrics(self, experiment_name, run_name=None):
            raise MlflowResultsError("no finished run named 'evals-missing' in ...")

    monkeypatch.setattr(MlflowEvalsClient, "from_env", lambda transport=None: FakeClient())
    code = gate.main(["--experiment", "noka-evals", "--run-name", "evals-missing"])
    assert code == 1
    stderr = capsys.readouterr().err
    assert "ERROR: no finished run named" in stderr
    assert "Traceback" not in stderr


def test_experiment_mode_ca_file_failure_prints_error_not_a_traceback(monkeypatch, capsys):
    # from_env's CA-file handling raises OSError subclasses BEFORE any
    # request is made: FileNotFoundError for a missing CA file,
    # ssl.SSLError for an empty/garbage one. Realistic in-cluster when
    # the service-ca ConfigMap is mounted before injection populates it.
    # Same ERROR + exit-1 contract as every other MLflow-mode failure.
    def missing_ca(transport=None):
        raise FileNotFoundError("missing CA file: /etc/pki/service-ca/certs.crt")

    monkeypatch.setattr(MlflowEvalsClient, "from_env", missing_ca)
    code = gate.main(["--experiment", "noka-evals"])
    assert code == 1
    stderr = capsys.readouterr().err
    assert "ERROR: missing CA file" in stderr
    assert "Traceback" not in stderr


def test_experiment_mode_invalid_tracking_uri_prints_error_not_a_traceback(monkeypatch, capsys):
    # A malformed MLFLOW_TRACKING_URI (a typo'd helm-set value) makes
    # httpx.Request raise InvalidURL at construction — not a TransportError,
    # and not caught by either CLI's tuple. _request wraps it at the seam;
    # same ERROR + exit-1 contract as every other MLflow-mode failure.
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "https://[::1")
    monkeypatch.setenv("MLFLOW_WORKSPACE", "noka")
    monkeypatch.setenv("MLFLOW_TRACKING_TOKEN", "token")
    code = gate.main(["--experiment", "noka-evals"])
    assert code == 1
    stderr = capsys.readouterr().err
    assert "ERROR: MLflow" in stderr
    assert "Traceback" not in stderr


def test_experiment_mode_non_utf8_token_file_prints_error_not_a_traceback(
    tmp_path, monkeypatch, capsys
):
    # The MLflow-mode catch's ValueError arm: a non-UTF8 SA token file
    # raises UnicodeDecodeError (a ValueError subclass) at token load,
    # before any request is made.
    token_file = tmp_path / "token"
    token_file.write_bytes(b"\xff\xfe\xfa")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "https://mlflow.example.svc:8443")
    monkeypatch.setenv("MLFLOW_WORKSPACE", "noka")
    monkeypatch.delenv("MLFLOW_TRACKING_TOKEN", raising=False)
    monkeypatch.setattr(mlflow_results, "SA_TOKEN_FILE", token_file)
    code = gate.main(["--experiment", "noka-evals"])
    assert code == 1
    stderr = capsys.readouterr().err
    assert "ERROR:" in stderr
    assert "Traceback" not in stderr


def test_experiment_mode_non_object_200_body_prints_error_not_a_traceback(
    result_files, monkeypatch, capsys
):
    # A 200 with a valid-JSON non-object body (a gateway/route
    # misconfiguration answering with a JSON array) used to escape as
    # AttributeError — outside the ERROR + exit-1 contract. _request
    # rejects it at the seam now.
    _, _, report = result_files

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
    code = gate.main(["--experiment", "noka-evals", "--output", str(report)])
    assert code == 1
    stderr = capsys.readouterr().err
    assert "ERROR: MLflow" in stderr
    assert "non-object" in stderr
    assert "Traceback" not in stderr


def test_experiment_mode_non_finite_metric_prints_error_not_a_traceback(
    result_files, monkeypatch, capsys
):
    # A bare Infinity literal in the run's metrics used to exit 0 with
    # passed=True on corrupt data (NaN wrote an invalid-strict-JSON
    # report); both must hit ERROR + exit 1.
    _, _, report = result_files
    monkeypatch.setattr(
        MlflowEvalsClient,
        "from_env",
        lambda transport=None: fake_mlflow_client(
            {"acc": float("inf"), **{name: 0.8 for name in RAGAS_METRICS}, **PASSING_JUDGE}
        )(),
    )
    code = gate.main(["--experiment", "noka-evals", "--output", str(report)])
    assert code == 1
    stderr = capsys.readouterr().err
    assert "ERROR:" in stderr
    assert "not finite" in stderr
    assert "Traceback" not in stderr


def test_experiment_mode_non_list_runs_prints_error_not_a_traceback(
    result_files, monkeypatch, capsys
):
    # CLI-level coverage for the non-list "runs" shape (unit-tested in
    # test_mlflow_results): the guard must surface through the gate as
    # ERROR + exit 1, not a raw AttributeError traceback.
    _, _, report = result_files

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/experiments/get-by-name"):
            return httpx.Response(200, json={"experiment": {"experiment_id": "7"}})
        return httpx.Response(200, json={"runs": {"run-1": {}}})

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
    code = gate.main(["--experiment", "noka-evals", "--output", str(report)])
    assert code == 1
    stderr = capsys.readouterr().err
    assert "ERROR: MLflow" in stderr
    assert "non-list 'runs'" in stderr
    assert "Traceback" not in stderr


def test_experiment_mode_element_shape_errors_print_error_not_a_traceback(
    result_files, monkeypatch, capsys
):
    # A 200 object body with a list "runs" of dict entries carrying
    # non-object info/data sections passes every prior guard and used to
    # die as AttributeError — outside the ERROR + exit-1 contract.
    _, _, report = result_files

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/experiments/get-by-name"):
            return httpx.Response(200, json={"experiment": {"experiment_id": "7"}})
        return httpx.Response(200, json={"runs": [{"info": "FINISHED", "data": []}]})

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
    code = gate.main(["--experiment", "noka-evals", "--output", str(report)])
    assert code == 1
    stderr = capsys.readouterr().err
    assert "ERROR: MLflow" in stderr
    assert "'info' is not an object" in stderr
    assert "Traceback" not in stderr


def test_experiment_mode_partial_ragas_surfaces_missing_metrics_in_report(
    result_files, monkeypatch
):
    # The missing_ragas_metrics key is unit-tested on composite_score, but
    # nothing drove a partial RAGAS set through gate.main: the written
    # --output report must carry it (with judge scores present, so a
    # refactor moving the key inside the judge_scores-is-None early return
    # cannot silently drop it).
    _, _, report = result_files
    monkeypatch.setattr(
        MlflowEvalsClient,
        "from_env",
        lambda transport=None: fake_mlflow_client(
            {"acc": 0.8, "faithfulness": 0.9, **PASSING_JUDGE}
        )(),
    )
    code = gate.main(["--experiment", "noka-evals", "--output", str(report)])
    body = json.loads(report.read_text())
    assert code == 0
    assert body["passed"] is True
    assert body["missing_ragas_metrics"] == [
        name for name in RAGAS_METRICS if name != "faithfulness"
    ]
    assert body["judge"]["correctness"] == pytest.approx(0.9)


def test_file_mode_malformed_lm_eval_file_errors(result_files, tmp_path, capsys):
    # A malformed results file used to escape file mode as a raw traceback;
    # every loader's named ValueError must hit the ERROR + exit-1 contract
    # like MLflow mode does.
    _, ragas, _ = result_files
    malformed = tmp_path / "lm-eval.json"
    malformed.write_text(json.dumps({"results": {"telecom_qa": {"acc,none": "high"}}}))
    code = gate.main(["--lm-eval", str(malformed), "--ragas", str(ragas)])
    assert code == 1
    stderr = capsys.readouterr().err
    assert "ERROR:" in stderr
    assert "lm-eval metric telecom_qa/acc,none" in stderr
    assert "Traceback" not in stderr


def test_file_mode_non_object_task_value_errors(result_files, tmp_path, capsys):
    # {"results": {"telecom_qa": 5}} used to escape as a raw TypeError from
    # `key in task_metrics` — the task-value guard must surface it as a
    # named error inside the ERROR + exit-1 contract.
    _, ragas, _ = result_files
    malformed = tmp_path / "lm-eval.json"
    malformed.write_text(json.dumps({"results": {"telecom_qa": 5}}))
    code = gate.main(["--lm-eval", str(malformed), "--ragas", str(ragas)])
    assert code == 1
    stderr = capsys.readouterr().err
    assert "ERROR:" in stderr
    assert "'telecom_qa' must map to an object" in stderr
    assert "Traceback" not in stderr


def test_file_mode_malformed_ragas_file_errors(result_files, tmp_path, capsys):
    lm_eval, _, _ = result_files
    malformed = tmp_path / "ragas.json"
    malformed.write_text(json.dumps({"faithfulness": "high"}))
    code = gate.main(["--lm-eval", str(lm_eval), "--ragas", str(malformed)])
    assert code == 1
    stderr = capsys.readouterr().err
    assert "ERROR:" in stderr
    assert "ragas metric faithfulness" in stderr
    assert "Traceback" not in stderr


def test_file_mode_malformed_judge_file_errors(result_files, tmp_path, capsys):
    _, _, report = result_files
    malformed = tmp_path / "judge.json"
    malformed.write_text(json.dumps({"correctness": 0.9}))
    code = gate.main(["--judge", str(malformed), "--output", str(report)])
    assert code == 1
    stderr = capsys.readouterr().err
    assert "ERROR:" in stderr
    assert "missing gating metric 'refusal'" in stderr
    assert "Traceback" not in stderr


def test_file_mode_missing_results_file_errors(result_files, capsys):
    # The OSError arm of the file-mode catch: an unreadable results file
    # (missing here; unwritable/unreadable in-cluster) fails the same way.
    lm_eval, _, _ = result_files
    code = gate.main(["--lm-eval", str(lm_eval), "--ragas", "/nonexistent/ragas.json"])
    assert code == 1
    stderr = capsys.readouterr().err
    assert "ERROR:" in stderr
    assert "Traceback" not in stderr


def test_file_mode_unwritable_report_path_errors(result_files, tmp_path, capsys):
    # The --output OSError catch: an unwritable report path (here: a
    # directory) must hit the ERROR + exit-1 contract after the verdict
    # already printed, not end the job's log in a traceback.
    lm_eval, ragas, _ = result_files
    code = gate.main(["--lm-eval", str(lm_eval), "--ragas", str(ragas), "--output", str(tmp_path)])
    assert code == 1
    stderr = capsys.readouterr().err
    assert "ERROR: cannot write report" in stderr
    assert "Traceback" not in stderr


def test_input_modes_are_mutually_exclusive(result_files):
    lm_eval, ragas, _ = result_files
    with pytest.raises(SystemExit):
        gate.main(["--lm-eval", str(lm_eval), "--ragas", str(ragas), "--experiment", "x"])


def test_experiment_mode_rejects_ragas_flag(result_files):
    _, ragas, _ = result_files
    with pytest.raises(SystemExit):
        gate.main(["--experiment", "noka-evals", "--ragas", str(ragas)])


def test_experiment_mode_rejects_judge_flag(result_files, tmp_path):
    with pytest.raises(SystemExit):
        gate.main(["--experiment", "noka-evals", "--judge", str(judge_file(tmp_path))])


def test_file_mode_rejects_run_name_flag(result_files):
    lm_eval, ragas, _ = result_files
    with pytest.raises(SystemExit):
        gate.main(["--lm-eval", str(lm_eval), "--ragas", str(ragas), "--run-name", "evals-x"])
