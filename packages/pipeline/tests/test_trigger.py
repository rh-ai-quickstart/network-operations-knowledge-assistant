"""Trigger tests: parameter parsing and the submission call (no cluster)."""

import noka_pipeline.trigger as trigger_module
import pytest
from noka_pipeline.trigger import parse_params, trigger


class StubClient:
    """Records the submission; stands in for kfp.Client."""

    submitted: dict = {}
    pipeline_id = "existing-pipeline-id"

    def __init__(self, host, existing_token, verify_ssl):
        self.host = host

    def get_pipeline_id(self, name, *, namespace):
        assert name == trigger_module.PIPELINE_DISPLAY_NAME
        assert namespace == "noka"
        return self.pipeline_id

    def run_pipeline(self, **kwargs):
        StubClient.submitted = kwargs
        run = type("Run", (), {"run_id": "run-123", "display_name": kwargs["job_name"]})()
        return run


@pytest.fixture
def stub_client(monkeypatch):
    StubClient.submitted = {}
    monkeypatch.setattr(trigger_module, "Client", StubClient)


def test_parse_params_coerces_ints_and_normalizes_dashes():
    assert parse_params(["epochs=5", "learning-rate=1e-4", "unfreeze-rank-ratio=0.3"]) == {
        "epochs": 5,
        "learning_rate": "1e-4",
        "unfreeze_rank_ratio": "0.3",
    }


def test_parse_params_rejects_malformed_pair():
    with pytest.raises(SystemExit, match="key=value"):
        parse_params(["epochs"])


def test_trigger_submits_the_run(stub_client):
    result = trigger(
        host="https://ds-pipeline.example",
        token="token",
        namespace="noka",
        params={"epochs": 5},
        run_name="noka-fine-tuning-20261201",
    )

    assert result == {"run_id": "run-123", "run_name": "noka-fine-tuning-20261201"}
    assert StubClient.submitted["pipeline_id"] == "existing-pipeline-id"
    assert StubClient.submitted["job_name"] == "noka-fine-tuning-20261201"
    assert StubClient.submitted["params"] == {"epochs": 5}
    assert "namespace" not in StubClient.submitted


def test_trigger_passes_none_when_no_params(stub_client):
    trigger(
        host="https://ds-pipeline.example",
        token="token",
        namespace="noka",
        params={},
        run_name="run",
    )
    # No params -> None, so the compiled defaults apply.
    assert StubClient.submitted["params"] is None


def test_trigger_fails_clearly_when_pipeline_missing(stub_client):
    StubClient.pipeline_id = None
    with pytest.raises(SystemExit, match="not found"):
        trigger(
            host="https://ds-pipeline.example",
            token="token",
            namespace="noka",
            params={},
            run_name="run",
        )
