"""Tests for the promotion gate CLI (file mode and MLflow experiment mode)."""

import json

import pytest
from evals import gate
from evals.composite import RAGAS_METRICS
from evals.mlflow_results import MlflowEvalsClient


@pytest.fixture
def result_files(tmp_path):
    lm_eval = tmp_path / "lm-eval.json"
    lm_eval.write_text(json.dumps({"results": {"telecom_qa": {"acc,none": 0.8}}}))
    ragas = tmp_path / "ragas.json"
    ragas.write_text(json.dumps({name: 0.8 for name in RAGAS_METRICS}))
    report = tmp_path / "gate.json"
    return lm_eval, ragas, report


def test_file_mode_passes(result_files, capsys):
    lm_eval, ragas, report = result_files
    code = gate.main(["--lm-eval", str(lm_eval), "--ragas", str(ragas), "--output", str(report)])
    body = json.loads(report.read_text())
    assert code == 0
    assert body["passed"] is True
    assert body["composite"] == pytest.approx(0.8)
    assert body["source"] == "files"
    assert json.loads(capsys.readouterr().out)["passed"] is True


def test_file_mode_requires_ragas_with_lm_eval(result_files):
    lm_eval, _, _ = result_files
    with pytest.raises(SystemExit):
        gate.main(["--lm-eval", str(lm_eval)])


def test_experiment_mode_reads_latest_mlflow_run(result_files, monkeypatch):
    _, _, report = result_files

    class FakeClient:
        def __enter__(self):
            return self

        def __exit__(self, *exc_info):
            return None

        def latest_run_metrics(self, experiment_name):
            assert experiment_name == "noka-evals"
            return {"acc": 0.6, **{name: 0.8 for name in RAGAS_METRICS}}

    monkeypatch.setattr(MlflowEvalsClient, "from_env", lambda transport=None: FakeClient())
    code = gate.main(["--experiment", "noka-evals", "--output", str(report)])
    body = json.loads(report.read_text())
    assert code == 0
    assert body["passed"] is True
    assert body["composite"] == pytest.approx(0.7)
    assert body["source"] == "noka-evals"


def test_experiment_mode_fails_below_threshold(result_files, monkeypatch):
    _, _, report = result_files

    class FakeClient:
        def __enter__(self):
            return self

        def __exit__(self, *exc_info):
            return None

        def latest_run_metrics(self, experiment_name):
            return {"acc": 0.0, **{name: 0.0 for name in RAGAS_METRICS}}

    monkeypatch.setattr(MlflowEvalsClient, "from_env", lambda transport=None: FakeClient())
    code = gate.main(["--experiment", "noka-evals", "--output", str(report)])
    assert code == 1
    assert json.loads(report.read_text())["passed"] is False


def test_input_modes_are_mutually_exclusive(result_files):
    lm_eval, ragas, _ = result_files
    with pytest.raises(SystemExit):
        gate.main(["--lm-eval", str(lm_eval), "--ragas", str(ragas), "--experiment", "x"])


def test_experiment_mode_rejects_ragas_flag(result_files):
    _, ragas, _ = result_files
    with pytest.raises(SystemExit):
        gate.main(["--experiment", "noka-evals", "--ragas", str(ragas)])
