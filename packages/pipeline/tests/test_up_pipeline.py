import json
from types import SimpleNamespace
from uuid import uuid4

import pytest
import yaml
from kfp_server_api import ApiClient, V2beta1PipelineVersionReference, V2beta1Run
from noka_pipeline import up_pipeline
from noka_pipeline.compile import DEFAULT_VALUES, load_values
from noka_pipeline.up_pipeline import Pipeline, PipelineError, PipelineVersion, compile_for_up


def test_compile_for_up_rejects_legacy_pipeline_before_replacing_manifest(tmp_path, monkeypatch):
    pipeline_cr = {"metadata": {"name": "legacy"}}
    version_cr = {"spec": {"pipelineSpec": {"root": {"inputDefinitions": {"parameters": {}}}}}}
    monkeypatch.setattr(up_pipeline, "_compile_documents", lambda values: (pipeline_cr, version_cr))
    path = tmp_path / "pipeline.yaml"
    path.write_text("unchanged")
    with pytest.raises(PipelineError, match="W-03 gate and promotion"):
        compile_for_up(load_values([DEFAULT_VALUES]), path, release="noka")
    assert path.read_text() == "unchanged"


def test_compile_for_up_versions_resolved_configuration(tmp_path):
    values = load_values([DEFAULT_VALUES])
    values["orchestration"] = {"enabled": True}
    values["serving"]["hfTokenSecret"] = "existing-hf-token"
    staged = tmp_path / "files" / "pipeline-manifest.yaml"
    original = compile_for_up(values, staged, release="noka", require_promotion=False)
    assert compile_for_up(values, staged, release="noka", require_promotion=False) == original
    values["osft"]["epochs"] += 1
    changed = compile_for_up(values, staged, release="noka", require_promotion=False)
    assert changed.version_name != original.version_name
    manifest = staged.read_text()
    _, version = yaml.safe_load_all(manifest)
    assert version["metadata"]["name"] == changed.version_name
    assert version["metadata"]["annotations"]["noka.io/compiled-digest"] == changed.digest
    root = version["spec"]["pipelineSpec"]["root"]
    assert (
        root["inputDefinitions"]["parameters"]["epochs"]["defaultValue"] == values["osft"]["epochs"]
    )
    assert "existing-hf-token" in manifest


@pytest.mark.parametrize("disable_native_mlflow", [False, True])
def test_submit_pins_exact_version(monkeypatch, disable_native_mlflow):
    version = PipelineVersion("my-pipeline", "requested-version")
    adapter = Pipeline("https://dspa.example.org", "token", "noka")

    def create_run(*, run, _request_timeout):
        assert _request_timeout > 0
        assert run.namespace is None
        assert run.display_name == "attempt"
        assert run.pipeline_version_reference.pipeline_id == version.pipeline_id
        assert run.pipeline_version_reference.pipeline_version_id == version.version_id
        assert run.runtime_config.parameters == {"evaluate_reused_dataset": True}
        payload = ApiClient().sanitize_for_serialization(run)
        plugins_input = {"mlflow": {"disabled": True}} if disable_native_mlflow else None
        assert payload.get("plugins_input") == plugins_input
        return V2beta1Run(run_id="run-id")

    monkeypatch.setattr(adapter._runs, "run_service_create_run", create_run)
    assert (
        adapter.submit(
            "attempt",
            version,
            {"evaluate_reused_dataset": True},
            disable_native_mlflow=disable_native_mlflow,
        )
        == "run-id"
    )


def test_attempt_lookup_rejects_version_mismatch(monkeypatch):
    adapter = Pipeline("https://dspa.example.org", "token", "noka")

    def list_runs(**kwargs):
        assert kwargs["namespace"] == "noka"
        saved = V2beta1Run(
            display_name="attempt",
            run_id="run-id",
            pipeline_version_reference=V2beta1PipelineVersionReference(
                pipeline_id="my-pipeline",
                pipeline_version_id="wrong-version",
            ),
        )
        return SimpleNamespace(runs=[saved], next_page_token=None)

    monkeypatch.setattr(adapter._runs, "run_service_list_runs", list_runs)
    with pytest.raises(PipelineError, match="different pipeline version"):
        adapter.find_attempt("attempt", PipelineVersion("my-pipeline", "requested-version"))
    assert (
        adapter.find_attempt("unrelated", PipelineVersion("my-pipeline", "requested-version"))
        is None
    )


def test_receipt_lookup_uses_only_exact_key_and_validates_record_identity():
    run_id = str(uuid4())
    receipt = {"schema_version": 1, "run_id": run_id}

    def read_object(key):
        assert key == f"pipeline-receipts/{run_id}/promotion.json"
        return json.dumps(receipt).encode()

    adapter = Pipeline("https://dspa.example.org", "token", "noka", read_object=read_object)
    assert adapter.read_record(run_id, "promotion.json") == receipt
    receipt["run_id"] = str(uuid4())
    with pytest.raises(PipelineError, match="different run ID"):
        adapter.read_record(run_id, "promotion.json")
