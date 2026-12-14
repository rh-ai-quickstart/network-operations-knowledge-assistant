"""Trigger tests: parameter parsing and the submission call (no cluster)."""

import noka_pipeline.trigger as trigger_module
import pytest
from noka_pipeline.trigger import parse_params, trigger


class StubClient:
    """Records the submission; stands in for kfp.Client."""

    submitted: dict = {}
    looked_up: str = ""
    pipeline_id = "existing-pipeline-id"

    def __init__(self, host, existing_token, verify_ssl, ssl_ca_cert):
        assert verify_ssl
        StubClient.ca_file = ssl_ca_cert

    def get_pipeline_id(self, name, *, namespace):
        assert name in {trigger_module.PIPELINE_DISPLAY_NAME, trigger_module.GATE_DISPLAY_NAME}
        assert namespace == "noka"
        StubClient.looked_up = name
        return self.pipeline_id

    def run_pipeline(self, **kwargs):
        StubClient.submitted = kwargs
        run = type("Run", (), {"run_id": "run-123", "display_name": kwargs["job_name"]})()
        return run


@pytest.fixture
def stub_client(monkeypatch):
    StubClient.submitted = {}
    StubClient.looked_up = ""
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


def test_parse_params_preserves_evaluation_types():
    digest = "0" * 64
    assert parse_params(
        [
            "evaluate-reused-dataset=true",
            "wait-for-teacher-release=false",
            f"corpus-manifest-sha256={digest}",
        ]
    ) == {
        "evaluate_reused_dataset": True,
        "wait_for_teacher_release": False,
        "corpus_manifest_sha256": digest,
    }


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


def test_main_resolves_the_pipeline_name_from_chart_values(stub_client):
    """main() defaults the run name to chart values
    pipelines.pipelineName — the same source the manifest was compiled
    from — and looks the pipeline up by its (constant) display name."""
    argv = [
        "--host",
        "https://ds-pipeline.example",
        "--token",
        "token",
        "--namespace",
        "noka",
    ]
    assert trigger_module.main(argv) == 0
    assert StubClient.looked_up == trigger_module.PIPELINE_DISPLAY_NAME
    assert StubClient.submitted["job_name"].startswith("noka-fine-tuning-")


def test_main_pipeline_name_flag_overrides_the_values(stub_client):
    argv = [
        "--host",
        "https://ds-pipeline.example",
        "--token",
        "token",
        "--namespace",
        "noka",
        "--pipeline-name",
        "acme-fine-tuning",
    ]
    assert trigger_module.main(argv) == 0
    assert StubClient.submitted["job_name"].startswith("acme-fine-tuning-")


def test_trigger_passes_none_when_no_params(stub_client):
    trigger(
        host="https://ds-pipeline.example",
        token="token",
        namespace="noka",
        params={},
        run_name="run",
    )
    assert StubClient.submitted["params"] is None


def test_gate_trigger_disables_native_mlflow(stub_client, monkeypatch):
    def create_run(self, *, run, _request_timeout):
        assert self.api_client.configuration.ssl_ca_cert == "/cluster-ca.pem"
        assert self.api_client.configuration.verify_ssl
        request = self.api_client.sanitize_for_serialization(run)
        assert request["pipeline_version_reference"] == {"pipeline_id": StubClient.pipeline_id}
        assert request["plugins_input"] == {"mlflow": {"disabled": True}}
        assert request["runtime_config"]["parameters"] == {
            "checkpoint_uri": "s3://checkpoints/candidate"
        }
        return type("Run", (), {"run_id": "gate-run"})()

    monkeypatch.setattr(
        "noka_pipeline.up_pipeline.RunServiceApi.run_service_create_run", create_run
    )
    result = trigger(
        host="https://ds-pipeline.example",
        token="token",
        namespace="noka",
        params={"checkpoint_uri": "s3://checkpoints/candidate"},
        run_name="gate-attempt",
        display_name=trigger_module.GATE_DISPLAY_NAME,
        ca_file="/cluster-ca.pem",
    )
    assert StubClient.ca_file == "/cluster-ca.pem"
    assert result == {"run_id": "gate-run", "run_name": "gate-attempt"}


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
