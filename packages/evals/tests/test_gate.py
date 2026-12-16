"""Tests for the promotion gate CLI (file mode and MLflow experiment mode)."""

import json

import common.mlflow as mlflow_results
import pytest
from common.mlflow import MlflowEvalsClient
from evals import gate
from evals.composite import RAGAS_METRICS

PASSING_JUDGE = {"judge/correctness": 0.9, "judge/refusal": 0.95, "judge/contrast": 0.8}


@pytest.fixture(autouse=True)
def clean_threshold_env(monkeypatch):
    """Gate tests must not inherit the operator's threshold/judge overrides."""
    for name in (
        "EVAL_JUDGE_CORRECTNESS_THRESHOLD",
        "EVAL_JUDGE_REFUSAL_THRESHOLD",
        "EVAL_JUDGE_AVAILABILITY_THRESHOLD",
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
            # Composite is 0.8 (passing); refusal 0.5 fails only the judge gate.
            "--judge",
            str(judge_file(tmp_path, refusal=0.5)),
            "--output",
            str(report),
        ]
    )
    body = json.loads(report.read_text())
    assert code == 1
    assert body["passed"] is False
    assert body["composite"] == pytest.approx(0.8)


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
    assert code == 1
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


def test_file_mode_availability_threshold_env_override(result_files, tmp_path, monkeypatch):
    lm_eval, ragas, report = result_files
    judge_path = tmp_path / "judge_avail.json"
    judge_path.write_text(json.dumps({"correctness": 0.9, "refusal": 0.95, "availability": 0.90}))
    # Fails against default 0.95 availability floor.
    assert (
        gate.main(
            [
                "--lm-eval",
                str(lm_eval),
                "--ragas",
                str(ragas),
                "--judge",
                str(judge_path),
                "--output",
                str(report),
            ]
        )
        == 1
    )
    # Passes when EVAL_JUDGE_AVAILABILITY_THRESHOLD is lowered to 0.85.
    monkeypatch.setenv("EVAL_JUDGE_AVAILABILITY_THRESHOLD", "0.85")
    assert (
        gate.main(
            [
                "--lm-eval",
                str(lm_eval),
                "--ragas",
                str(ragas),
                "--judge",
                str(judge_path),
                "--output",
                str(report),
            ]
        )
        == 0
    )
    body = json.loads(report.read_text())
    assert body["judge"]["thresholds"]["availability"] == pytest.approx(0.85)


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
    # The gate scores the named run, never the experiment's latest.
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
    # The Job's judge toggle off sets EVAL_JUDGE_REQUIRED=false.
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
    # The Job's composite legs off set EVAL_COMPOSITE_REQUIRED=false.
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
    # A partial composite is not a verdict; the judge thresholds alone gate.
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
    # Fail-closed default: missing RAGAS is broken, not judge-only.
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
    # A gate with no inputs must not pass by silence.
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
    # Error contract: exit 1 with "ERROR: <msg>" on stderr, never a traceback.
    from common.mlflow import MlflowResultsError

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
    # from_env raises OSError (missing/garbage CA file) before any request.
    def missing_ca(transport=None):
        raise FileNotFoundError("missing CA file: /etc/pki/service-ca/certs.crt")

    monkeypatch.setattr(MlflowEvalsClient, "from_env", missing_ca)
    code = gate.main(["--experiment", "noka-evals"])
    assert code == 1
    stderr = capsys.readouterr().err
    assert "ERROR: missing CA file" in stderr
    assert "Traceback" not in stderr


def test_experiment_mode_invalid_tracking_uri_prints_error_not_a_traceback(monkeypatch, capsys):
    # A malformed tracking URI raises InvalidURL at Request construction,
    # not a TransportError.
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
    # A non-UTF8 SA token file raises UnicodeDecodeError (a ValueError).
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


def test_experiment_mode_non_finite_metric_prints_error_not_a_traceback(
    result_files, monkeypatch, capsys
):
    # A bare Infinity literal must not gate passed=True on corrupt data.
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


def test_experiment_mode_partial_ragas_surfaces_missing_metrics_in_report(
    result_files, monkeypatch
):
    # The --output report must carry missing_ragas_metrics even with
    # judge scores present.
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
    lm_eval, _, _ = result_files
    code = gate.main(["--lm-eval", str(lm_eval), "--ragas", "/nonexistent/ragas.json"])
    assert code == 1
    stderr = capsys.readouterr().err
    assert "ERROR:" in stderr
    assert "Traceback" not in stderr


def test_file_mode_unwritable_report_path_errors(result_files, tmp_path, capsys):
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
