import json
import sys
from contextlib import nullcontext
from unittest.mock import Mock

import pytest
from common.telecom_gate import SAMPLE_COUNT
from evals import evalhub_jobs


@pytest.mark.parametrize("experiment", ["", "noka-candidate-gate"])
def test_evaluate_writes_score_with_optional_mlflow(tmp_path, monkeypatch, experiment):
    output = tmp_path / "score.json"
    score = {
        "phase": "candidate",
        "job_id": "job",
        "correct_count": SAMPLE_COUNT,
        "sample_count": SAMPLE_COUNT,
        "accuracy": 1,
    }
    monkeypatch.setenv("EVAL_HUB_TOKEN", "token")
    monkeypatch.setattr(evalhub_jobs, "SyncEvalHubClient", Mock(return_value=nullcontext(Mock())))
    monkeypatch.setattr(evalhub_jobs, "evaluate", Mock(return_value=score))
    log_score = Mock()
    monkeypatch.setattr(evalhub_jobs, "log_score", log_score)
    argv = [
        "evalhub_jobs",
        "--url",
        "https://evalhub.example",
        "--tenant",
        "evalhub",
        "evaluate",
        "--provider-id",
        "provider",
        "--serving-namespace",
        "noka",
        "--endpoints",
        str(tmp_path / "endpoints.json"),
        "--output",
        str(output),
    ]
    if experiment:
        argv.extend(["--experiment", experiment])
    monkeypatch.setattr(sys, "argv", argv)

    evalhub_jobs.main()

    assert json.loads(output.read_bytes()) == score
    if experiment:
        log_score.assert_called_once_with(experiment, score)
    else:
        log_score.assert_not_called()
