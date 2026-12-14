"""Per-run TrainJob launcher tests: manifest shape, wait semantics, CLI (no cluster)."""

import json
from types import SimpleNamespace

import pytest
from bootstrap.checkpoint_reuse import reuse_checkpoint
from bootstrap.model_sync import ModelSyncError
from bootstrap.trainjob import (
    TrainJobError,
    build_trainjob_manifest,
    launch_trainjob,
    terminal_condition,
)
from bootstrap.trainjob import (
    main as trainjob_main,
)
from common.checkpoint_manifest import write_manifest

from tests.fake_k8s import FakeK8sServer, patch_k8s
from tests.fake_s3 import FakeS3Client


def build_manifest(**overrides) -> dict:
    defaults = dict(
        run_id="r1",
        trainer_image="registry/noka-osft-trainer:dev",
        base_model="openai/gpt-oss-20b",
        bucket="noka-artifacts",
        train_data_s3_key="data/sdg_output.jsonl",
        checkpoint_s3_prefix="checkpoints",
        unfreeze_rank_ratio="0.25",
        epochs=3,
        effective_batch_size=32,
        learning_rate="1.0e-4",
    )
    defaults.update(overrides)
    return build_trainjob_manifest(**defaults)


def test_manifest_mirrors_chart_trainspec():
    manifest = build_manifest()

    assert manifest["metadata"]["name"] == "osft-train-r1"
    assert manifest["metadata"]["labels"] == {"app": "osft-train", "noka-pipeline-run": "r1"}
    assert manifest["spec"]["runtimeRef"] == {"kind": "TrainingRuntime", "name": "osft-trainer"}
    trainer = manifest["spec"]["trainer"]
    assert trainer["command"] == ["python", "-m", "noka_osft.train"]
    assert trainer["args"] == [
        "--base-model=openai/gpt-oss-20b",
        "--train-data-path=s3://noka-artifacts/data/sdg_output.jsonl",
        "--output-dir=/scratch/output/model",
        "--unfreeze-rank-ratio=0.25",
        "--epochs=3",
        "--effective-batch-size=32",
        "--learning-rate=1.0e-4",
        "--resume-from-checkpoint=",
        "--upload-required",
    ]


def test_manifest_checkpoint_name_derives_from_run_id():
    """Every run uploads under a fresh raw prefix (name reuse is refused by the trainer)."""
    trainer = build_manifest(run_id="r2")["spec"]["trainer"]
    env = {entry["name"]: entry.get("value", entry.get("valueFrom")) for entry in trainer["env"]}
    assert env["CHECKPOINT_NAME"] == "pipeline-r2"


def test_manifest_s4_credentials_from_secret():
    env = {entry["name"]: entry for entry in build_manifest()["spec"]["trainer"]["env"]}
    access_ref = env["S4_ACCESS_KEY"]["valueFrom"]["secretKeyRef"]
    secret_ref = env["S4_SECRET_KEY"]["valueFrom"]["secretKeyRef"]
    assert access_ref == {"name": "s4-credentials", "key": "AWS_ACCESS_KEY_ID"}
    assert secret_ref == {"name": "s4-credentials", "key": "AWS_SECRET_ACCESS_KEY"}


def test_manifest_hf_token_from_optional_secret():
    env = {entry["name"]: entry for entry in build_manifest()["spec"]["trainer"]["env"]}
    assert env["HF_TOKEN"] == {
        "name": "HF_TOKEN",
        "valueFrom": {"secretKeyRef": {"name": "hf-token", "key": "HF_TOKEN", "optional": True}},
    }


def test_manifest_resources_passthrough():
    resources = {"limits": {"nvidia.com/gpu": "1"}}
    trainer = build_manifest(resources=resources)["spec"]["trainer"]
    assert trainer["resourcesPerNode"] == resources


def test_terminal_condition_ignores_nonterminal_and_false():
    assert terminal_condition({}) is None
    assert terminal_condition({"status": {"conditions": []}}) is None
    running = {"status": {"conditions": [{"type": "Created", "status": "True"}]}}
    assert terminal_condition(running) is None
    not_yet = {"status": {"conditions": [{"type": "Succeeded", "status": "False"}]}}
    assert terminal_condition(not_yet) is None


def test_terminal_condition_reports_succeeded_and_failed():
    succeeded = {"status": {"conditions": [{"type": "Succeeded", "status": "True"}]}}
    assert terminal_condition(succeeded) == ("Succeeded", "True")
    complete = {"status": {"conditions": [{"type": "Complete", "status": "True"}]}}
    assert terminal_condition(complete) == ("Complete", "True")
    failed = {"status": {"conditions": [{"type": "Failed", "status": "True"}]}}
    assert terminal_condition(failed) == ("Failed", "True")


class FakeClock:
    """Monotonic stand-in advancing ``step`` per call, without sleeping."""

    def __init__(self, step: float = 1.0) -> None:
        self.now = 0.0
        self.step = step

    def __call__(self) -> float:
        current = self.now
        self.now += self.step
        return current


def trainjob_status(manifest: dict, conditions: list[dict]) -> dict:
    trainjob = dict(manifest)
    trainjob["status"] = {"conditions": conditions}
    return trainjob


def test_launch_trainjob_waits_for_success():
    manifest = build_manifest()
    polls = [
        trainjob_status(manifest, [{"type": "Created", "status": "True"}]),
        trainjob_status(manifest, [{"type": "Complete", "status": "True"}]),
    ]
    applied: list[dict] = []
    client = type("StubClient", (), {})()
    client.apply = applied.append
    client.get = lambda kind, name: polls.pop(0)

    result = launch_trainjob(
        client, manifest, timeout_seconds=10, clock=FakeClock(), sleep=lambda seconds: None
    )

    assert result["status"]["conditions"][0]["type"] == "Complete"
    assert applied == [manifest]


def test_launch_trainjob_fails_on_failed_condition():
    manifest = build_manifest()
    client = type("StubClient", (), {})()
    client.apply = lambda m: m
    failed = trainjob_status(manifest, [{"type": "Failed", "status": "True"}])
    client.get = lambda kind, name: failed

    with pytest.raises(TrainJobError, match=r"terminal condition: Failed=True"):
        launch_trainjob(
            client, manifest, timeout_seconds=10, clock=FakeClock(), sleep=lambda seconds: None
        )


def test_launch_trainjob_times_out():
    manifest = build_manifest()
    client = type("StubClient", (), {})()
    client.apply = lambda m: m
    running = trainjob_status(manifest, [{"type": "Created", "status": "True"}])
    client.get = lambda kind, name: running

    with pytest.raises(TrainJobError, match="not terminal after"):
        launch_trainjob(
            client,
            manifest,
            timeout_seconds=5,
            clock=FakeClock(step=10.0),
            sleep=lambda seconds: None,
        )


def test_launch_trainjob_applies_before_polling():
    applied: list[dict] = []
    manifest = build_manifest()
    client = type("StubClient", (), {})()
    client.apply = applied.append
    client.get = lambda kind, name: trainjob_status(
        manifest, [{"type": "Succeeded", "status": "True"}]
    )

    launch_trainjob(
        client, manifest, timeout_seconds=10, clock=FakeClock(), sleep=lambda seconds: None
    )

    assert applied == [manifest]


@pytest.mark.parametrize("dataset_matches", [True, False])
def test_reuse_requires_verified_weights_and_matching_dataset(tmp_path, dataset_matches):
    source = "00000000-0000-4000-8000-000000000001"
    run = "00000000-0000-4000-8000-000000000002"
    bucket = "noka-artifacts"
    base = "org/student"
    revision = "a" * 40
    root = "checkpoints/org_student"
    (tmp_path / "train_metadata.json").write_text(
        json.dumps(
            {
                "base_model": base,
                "base_revision": revision,
                "train_data_path": f"s3://{bucket}/original.jsonl",
            }
        )
    )
    (tmp_path / "model.safetensors").write_bytes(b"weights")
    write_manifest(tmp_path)
    s3 = FakeS3Client()
    for file in tmp_path.iterdir():
        s3._put(bucket, f"{root}/pipeline-{source}/{file.name}", file.read_bytes())
    s3._put(bucket, f"{root}/pipeline-{source}/_complete", b"")
    s3._put(bucket, "original.jsonl", b"teacher rows")
    s3._put(bucket, "retry.jsonl", b"teacher rows" if dataset_matches else b"other rows")
    args = SimpleNamespace(
        reuse_checkpoint_run_id=source,
        reuse_in_place=False,
        run_id=run,
        base_model=base,
        base_revision=revision,
        bucket=bucket,
        checkpoint_s3_prefix="checkpoints",
        train_data_s3_key="retry.jsonl",
        resume_from_checkpoint="",
    )
    destination = f"{root}/pipeline-{run}"
    if dataset_matches:
        assert reuse_checkpoint(s3, args) == f"s3://{bucket}/{destination}"
        assert reuse_checkpoint(s3, args) == f"s3://{bucket}/{destination}"
        assert s3.put_calls == [(bucket, f"{destination}/_complete")]
        assert s3.objects[bucket, f"{destination}/model.safetensors"] == b"weights"
    else:
        with pytest.raises(ModelSyncError, match="different dataset"):
            reuse_checkpoint(s3, args)
        assert not s3.list_objects_v2(Bucket=bucket, Prefix=destination)["Contents"]


def test_reuse_in_place_returns_the_source_prefix_without_copying(tmp_path):
    source = "00000000-0000-4000-8000-000000000001"
    run = "00000000-0000-4000-8000-000000000002"
    bucket = "noka-artifacts"
    base = "org/student"
    revision = "a" * 40
    root = "checkpoints/org_student"
    (tmp_path / "train_metadata.json").write_text(
        json.dumps(
            {
                "base_model": base,
                "base_revision": revision,
                "train_data_path": f"s3://{bucket}/retry.jsonl",
            }
        )
    )
    (tmp_path / "model.safetensors").write_bytes(b"weights")
    write_manifest(tmp_path)
    s3 = FakeS3Client()
    for file in tmp_path.iterdir():
        s3._put(bucket, f"{root}/pipeline-{source}/{file.name}", file.read_bytes())
    s3._put(bucket, f"{root}/pipeline-{source}/_complete", b"")
    s3._put(bucket, "retry.jsonl", b"teacher rows")
    args = SimpleNamespace(
        reuse_checkpoint_run_id=source,
        reuse_in_place=True,
        run_id=run,
        base_model=base,
        base_revision=revision,
        bucket=bucket,
        checkpoint_s3_prefix="checkpoints",
        train_data_s3_key="retry.jsonl",
        resume_from_checkpoint="",
    )
    destination = f"{root}/pipeline-{run}"

    assert reuse_checkpoint(s3, args) == f"s3://{bucket}/{root}/pipeline-{source}"
    # Nothing was copied and no completion marker was written.
    assert s3.put_calls == []
    assert not s3.list_objects_v2(Bucket=bucket, Prefix=destination).get("Contents")


def test_cli_prints_checkpoint_uri_and_exits_zero(monkeypatch, capsys):
    server = FakeK8sServer("noka")
    patch_k8s(monkeypatch, server)
    from common.k8s import K8sClient

    succeeded_status = {"status": {"conditions": [{"type": "Succeeded", "status": "True"}]}}

    class ReadyClient(K8sClient):
        def get(self, kind, name):
            if name.startswith("osft-train-"):
                return succeeded_status
            return super().get(kind, name)

    monkeypatch.setattr("bootstrap.trainjob.K8sClient", ReadyClient)

    exit_code = trainjob_main(
        [
            "--run-id",
            "r1",
            "--trainer-image",
            "registry/noka-osft-trainer:dev",
            "--base-model",
            "openai/gpt-oss-20b",
            "--bucket",
            "noka-artifacts",
            "--train-data-s3-key",
            "data/sdg_output.jsonl",
        ]
    )

    assert exit_code == 0
    stdout = capsys.readouterr().out
    # Sanitized base model, pipeline- prefixed checkpoint name.
    assert "s3://noka-artifacts/checkpoints/openai_gpt-oss-20b/pipeline-r1" in stdout
    assert ("TrainJob", "osft-train-r1") in server.objects


def test_cli_maps_k8s_error_to_exit_one(monkeypatch, capsys):
    server = FakeK8sServer("noka")
    server.fail_posts_with = 403
    patch_k8s(monkeypatch, server)

    exit_code = trainjob_main(
        [
            "--run-id",
            "r1",
            "--trainer-image",
            "registry/noka-osft-trainer:dev",
            "--base-model",
            "openai/gpt-oss-20b",
            "--bucket",
            "noka-artifacts",
            "--train-data-s3-key",
            "data/sdg_output.jsonl",
        ]
    )

    assert exit_code == 1
    assert "train step failed" in capsys.readouterr().err
