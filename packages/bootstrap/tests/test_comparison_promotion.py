"""Exercise the strict CLI against the same raw manifest that serving verifies."""

import hashlib
import json

import pytest
from bootstrap import checkpoint_sync, comparison_promotion, eval_checkpoint
from bootstrap.__main__ import main as bootstrap_main
from bootstrap.eval_checkpoint import fetch_verified, write_candidate
from bootstrap.model_sync import ModelSyncError
from bootstrap.promote import main
from common.checkpoint_manifest import MANIFEST_NAME, write_manifest
from common.evaluation_policy import DEMO_RUBRIC
from common.mlflow import MlflowRegistryError

from tests.fake_s3 import FakeS3Client

RUN_ID = "1a3f212c-5d44-48e6-afdd-b5ef1bd17158"
ORIGIN_ID = "00000000-0000-4000-8000-000000000001"
BUCKET = "noka-artifacts"
MODEL = "openai/gpt-oss-20b"
REVISION = "a" * 40
RAW_PREFIX = f"checkpoints/openai_gpt-oss-20b/pipeline-{RUN_ID}"
DESTINATION_PREFIX = f"models/{MODEL}/osft/pipeline-{RUN_ID}"
RAW_URI = f"s3://{BUCKET}/{RAW_PREFIX}"


def _comparison_env(tmp_path, monkeypatch, *, origin: str | None = None):
    raw_owner = origin or RUN_ID
    raw_prefix = f"checkpoints/openai_gpt-oss-20b/pipeline-{raw_owner}"
    raw_uri = f"s3://{BUCKET}/{raw_prefix}"
    client = FakeS3Client(page_size=2)
    client.buckets.add(BUCKET)
    monkeypatch.setenv("S4_BUCKET", BUCKET)
    monkeypatch.setattr(comparison_promotion, "s4_client", lambda settings: client)
    model_dir = tmp_path / "trained"
    model_dir.mkdir()
    training = {
        "base_model": MODEL,
        "base_revision": REVISION,
        "train_data_path": f"s3://{BUCKET}/sdg/frozen.jsonl",
        "resume_from_checkpoint": "",
        "samples": 170,
    }
    (model_dir / "train_metadata.json").write_text(json.dumps(training))
    (model_dir / "model.safetensors").write_bytes(b"candidate weights")
    write_manifest(model_dir)
    for path in model_dir.iterdir():
        client.put_object(Bucket=BUCKET, Key=f"{raw_prefix}/{path.name}", Body=path.read_bytes())
    client.put_object(Bucket=BUCKET, Key=f"{raw_prefix}/_complete")
    inputs = tmp_path / "inputs.json"
    inputs.write_text(
        json.dumps({"run_id": RUN_ID, "base_model": MODEL, "base_revision": REVISION})
    )
    candidate = tmp_path / "candidate.json"
    write_candidate(client, raw_uri, RUN_ID, inputs, candidate, origin)

    report = {
        "schema_version": 1,
        "policy": "noka-three-way-v1",
        "run_id": RUN_ID,
        "base_model": MODEL,
        "base_revision": REVISION,
        "candidate_uri": raw_uri,
        "candidate_manifest_sha256": json.loads(candidate.read_bytes())["manifest_sha256"],
        "inputs_sha256": hashlib.sha256(inputs.read_bytes()).hexdigest(),
        "composite": 0.82,
        "status": "pass",
        "passed": True,
        "errors": [],
        "legs": {leg: {} for leg in ("base", "osft", "osft-rag")},
        "checks": [{"name": name, "pass": True} for name in comparison_promotion.REQUIRED_CHECKS],
    }
    gate = tmp_path / "gate.json"
    gate.write_text(json.dumps(report))
    receipt = tmp_path / "promotion.json"
    args = [
        "--require-comparison",
        "--run-id",
        RUN_ID,
        "--checkpoint-s3-uri",
        raw_uri,
        "--candidate",
        str(candidate),
        "--gate-report",
        str(gate),
        "--base-model",
        MODEL,
        "--promotion-output",
        str(receipt),
    ]
    if origin:
        args[3:3] = ["--checkpoint-run-id", origin]
    return client, report, gate, receipt, args, raw_prefix, raw_uri


@pytest.fixture
def comparison(tmp_path, monkeypatch):
    client, report, gate, receipt, args, _, _ = _comparison_env(tmp_path, monkeypatch)
    return client, report, gate, receipt, args


def test_strict_promotion_binds_report_and_served_manifest(comparison, tmp_path):
    client, report, gate, receipt, args = comparison
    model = tmp_path / "loaded"
    fetch_verified(client, RAW_URI, report["candidate_manifest_sha256"], model)
    assert (model / "model.safetensors").read_bytes() == b"candidate weights"
    assert main(args) == 0
    assert main(args) == 0
    promoted = json.loads(receipt.read_bytes())
    assert promoted["gate_sha256"] == hashlib.sha256(gate.read_bytes()).hexdigest()
    assert promoted["promoted_checkpoint_uri"] == f"s3://{BUCKET}/{DESTINATION_PREFIX}"
    assert promoted["registry"] == {"required": False, "version": None}
    assert client.objects[(BUCKET, f"{DESTINATION_PREFIX}/_complete")] == b""
    assert (
        client.objects[(BUCKET, f"{DESTINATION_PREFIX}/{MANIFEST_NAME}")]
        == (client.objects[(BUCKET, f"{RAW_PREFIX}/{MANIFEST_NAME}")])
    )


def test_write_candidate_requires_the_declared_origin_binding(tmp_path, monkeypatch):
    client, _, _, _, _, _, raw_uri = _comparison_env(tmp_path, monkeypatch, origin=ORIGIN_ID)
    with pytest.raises(ModelSyncError, match="does not belong"):
        write_candidate(
            client, raw_uri, RUN_ID, tmp_path / "inputs.json", tmp_path / "candidate2.json"
        )


def test_in_place_reuse_promotes_the_origin_bound_checkpoint(tmp_path, monkeypatch, capsys):
    client, report, gate, receipt, args, raw_prefix, raw_uri = _comparison_env(
        tmp_path, monkeypatch, origin=ORIGIN_ID
    )
    assert main(args) == 0
    promoted = json.loads(receipt.read_bytes())
    origin_destination = f"s3://{BUCKET}/models/{MODEL}/osft/pipeline-{ORIGIN_ID}"
    assert promoted["promoted_checkpoint_uri"] == origin_destination
    assert client.objects[(BUCKET, f"models/{MODEL}/osft/pipeline-{ORIGIN_ID}/_complete")] == b""

    # Without the declared origin, the same evidence must be refused.
    mismatch_args = list(args)
    mismatch_args[mismatch_args.index("--checkpoint-run-id") + 1] = RUN_ID
    client.objects.pop((BUCKET, f"models/{MODEL}/osft/pipeline-{ORIGIN_ID}/_complete"))
    assert main(mismatch_args) == 1
    assert "belong to the exact run" in capsys.readouterr().err


def test_demo_promotion_requires_explicit_profile_and_absolute_checks(comparison, monkeypatch):
    _, report, gate, receipt, args = comparison
    report["rubric_version"] = DEMO_RUBRIC
    report["composite"] = 0.5
    report["checks"] = [
        check for check in report["checks"] if check["name"] in comparison_promotion.ABSOLUTE_CHECKS
    ]
    report["baseline_checks"] = [{"name": "osft_vs_base.correctness", "pass": False}]
    gate.write_text(json.dumps(report))
    assert main(args) == 1
    assert not receipt.exists()
    monkeypatch.setenv("EVAL_QUALITY_PROFILE", "demo")
    assert main(args) == 0
    assert receipt.exists()


def test_strict_promotion_blocks_post_eval_checkpoint_mutation(comparison, tmp_path):
    client, report, _, receipt, args = comparison
    client.put_object(Bucket=BUCKET, Key=f"{RAW_PREFIX}/model.safetensors", Body=b"other weights")
    with pytest.raises(ModelSyncError, match="downloaded checkpoint does not match"):
        fetch_verified(client, RAW_URI, report["candidate_manifest_sha256"], tmp_path / "load")
    assert main(args) == 1
    assert not receipt.exists()
    assert (BUCKET, f"{DESTINATION_PREFIX}/_complete") not in client.objects


def test_promoted_predictor_rejects_mutation_on_reload(comparison, tmp_path, monkeypatch, capsys):
    client, report, _, receipt, args = comparison
    assert main(args) == 0
    monkeypatch.setattr(eval_checkpoint, "s4_client", lambda settings: client)
    promoted_uri = json.loads(receipt.read_bytes())["promoted_checkpoint_uri"]
    fetch_args = ["fetch-checkpoint", promoted_uri]
    digest_args = ["--manifest-sha256", report["candidate_manifest_sha256"]]
    first_load = tmp_path / "first-load"
    assert bootstrap_main([*fetch_args, str(first_load), *digest_args]) == 0
    assert (first_load / "model.safetensors").read_bytes() == b"candidate weights"

    client.put_object(
        Bucket=BUCKET, Key=f"{DESTINATION_PREFIX}/model.safetensors", Body=b"modified weights!"
    )
    second_load = tmp_path / "second-load"
    assert bootstrap_main([*fetch_args, str(second_load), *digest_args]) == 1
    assert "downloaded checkpoint does not match manifest" in capsys.readouterr().err

    client.put_object(Bucket=BUCKET, Key=f"{DESTINATION_PREFIX}/{MANIFEST_NAME}", Body=b"{}")
    assert bootstrap_main([*fetch_args, str(second_load), *digest_args]) == 1
    assert "checkpoint manifest digest mismatch" in capsys.readouterr().err


def test_required_registry_failure_withholds_receipt(comparison, monkeypatch):
    client, _, _, receipt, args = comparison
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "https://mlflow.example.test")
    monkeypatch.setenv("MLFLOW_WORKSPACE", "test")
    mirrors = []
    monkeypatch.setattr(
        comparison_promotion,
        "mirror_pipeline_receipt",
        lambda *record, **kwargs: mirrors.append(record),
    )

    def fail_registry(*args):
        raise MlflowRegistryError("registration unavailable")

    monkeypatch.setattr(checkpoint_sync, "_register_mlflow", fail_registry)
    assert main([*args, "--registry-required"]) == 1
    assert not receipt.exists()
    assert not mirrors
    assert (BUCKET, f"{DESTINATION_PREFIX}/_complete") in client.objects

    monkeypatch.setattr(checkpoint_sync, "_register_mlflow", lambda *args: None)
    monkeypatch.setattr(
        comparison_promotion, "find_model_version", lambda **kwargs: {"version": "7"}
    )
    assert main([*args, "--registry-required"]) == 0
    assert json.loads(receipt.read_bytes())["registry"] == {"required": True, "version": "7"}
    assert mirrors == [(RUN_ID, "promotion.json", receipt.read_bytes())]


def test_legacy_cli_refuses_three_way_report(comparison):
    client, _, gate, _, _ = comparison
    assert (
        main(["--checkpoint-s3-uri", RAW_URI, "--gate-report", str(gate), "--base-model", MODEL])
        == 1
    )
    assert (BUCKET, f"{DESTINATION_PREFIX}/_complete") not in client.objects
