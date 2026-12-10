"""Exercise the comparison CLI with complete and invalid artifact bundles."""

import hashlib
import json
from statistics import fmean
from uuid import UUID

import pytest
from evals import gate, gate_publish
from evals.composite import RAGAS_METRICS

RUN_ID = str(UUID(int=42))
BASE_REVISION = "1" * 40
CHECKPOINT_DIGEST = "a" * 64
CHECKPOINT_URI = f"s3://models/checkpoints/example_platform-model/pipeline-{RUN_ID}"
FIXTURE_IDS = {
    "noc": [f"noc-{number}" for number in range(50)],
    "off_topic": [f"off-{number}" for number in range(30)],
    "contrast": [f"contrast-{number}" for number in range(30)],
}
ANSWERABLE_IDS = FIXTURE_IDS["noc"][:-1]
JUDGE_SETS = {"correctness": "noc", "refusal": "off_topic", "contrast": "contrast"}
TASK_COUNTS = {"telecom_qa": 50, "oranbench_qa": 50}


def write_json(path, document):
    path.write_text(json.dumps(document), encoding="utf-8")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_inputs(directory):
    fixtures = {
        name: {"ids": ids, "sha256": CHECKPOINT_DIGEST} for name, ids in FIXTURE_IDS.items()
    }
    fixtures["noc"]["answerable_ids"] = ANSWERABLE_IDS
    write_json(
        directory / "inputs.json",
        {
            "schema_version": 1,
            "run_id": RUN_ID,
            "base_model": "example/platform-model",
            "base_revision": BASE_REVISION,
            "corpus_manifest_sha256": CHECKPOINT_DIGEST,
            "image_digests": {"evals": "sha256:" + CHECKPOINT_DIGEST},
            "rubric_version": "noka-three-way-v1",
            "judge": {"url": "http://judge/v1", "model": "judge", "revision": "pinned"},
            "embedding": {"url": "http://embed/v1", "model": "embed", "revision": "pinned"},
            "fixtures": fixtures,
            "mcq": {"revision": "pinned", "sample_counts": TASK_COUNTS},
        },
    )
    write_json(
        directory / "candidate.json",
        {
            "schema_version": 1,
            "run_id": RUN_ID,
            "raw_uri": CHECKPOINT_URI,
            "base_model": "example/platform-model",
            "manifest_sha256": CHECKPOINT_DIGEST,
            "base_revision": BASE_REVISION,
        },
    )


def write_judge(leg, correct):
    pass_counts = {"correctness": correct, "refusal": 27, "contrast": 24}
    details = {
        metric: [
            {"id": fixture_id, "passed": index < pass_counts[metric]}
            for index, fixture_id in enumerate(FIXTURE_IDS[fixture_set])
        ]
        for metric, fixture_set in JUDGE_SETS.items()
    }
    write_json(
        leg / "judge.json",
        {
            **{metric: fmean(row["passed"] for row in rows) for metric, rows in details.items()},
            "counts": {metric: len(rows) for metric, rows in details.items()},
            "details": details,
        },
    )


def write_responses(leg, rag):
    rows = [
        {
            "id": fixture_id,
            "fixture_set": fixture_set,
            "answer": "fixture response",
            "status": "ok",
            "request_id": f"{leg.name}-{fixture_id}",
            "retrieved_contexts": ["application evidence"] if rag else None,
        }
        for fixture_set, ids in FIXTURE_IDS.items()
        for fixture_id in ids
    ]
    (leg / "responses.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )


def write_ragas(leg):
    means = dict.fromkeys(RAGAS_METRICS, 0.7)
    counts = dict.fromkeys(RAGAS_METRICS, len(ANSWERABLE_IDS))
    write_json(
        leg / "ragas.json",
        {
            "means": means,
            "scored_counts": counts,
            "expected_counts": counts,
            "details": [{"id": fixture_id, "values": means} for fixture_id in ANSWERABLE_IDS],
        },
    )


def refresh_file_digest(leg, filename):
    path = leg / "leg.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["files"][filename] = digest(leg / filename)
    write_json(path, manifest)


def write_leg(directory, name, correct):
    leg = directory / name
    leg.mkdir()
    rag = name == "osft-rag"
    write_responses(leg, rag)
    write_judge(leg, correct)
    if rag:
        write_ragas(leg)
    else:
        write_json(
            leg / "results.json",
            {
                "results": {task: {"acc,none": 0.7, "acc": 0.6} for task in TASK_COUNTS},
                "n-samples": {task: {"effective": count} for task, count in TASK_COUNTS.items()},
            },
        )
    write_json(
        leg / "leg.json",
        {
            "schema_version": 1,
            "run_id": RUN_ID,
            "leg": name,
            "inputs_sha256": digest(directory / "inputs.json"),
            "predictor": {
                "url": "http://base" if name == "base" else "http://candidate",
                "model": "example/platform-model",
            },
            "candidate_manifest_sha256": None if name == "base" else CHECKPOINT_DIGEST,
            "files": {path.name: digest(path) for path in leg.iterdir()},
        },
    )


@pytest.fixture
def bundle(tmp_path):
    write_inputs(tmp_path)
    for name, correct in (("base", 36), ("osft", 38), ("osft-rag", 40)):
        write_leg(tmp_path, name, correct)
    return tmp_path


def compare(bundle):
    output = bundle / "gate.json"
    exit_code = gate.main(["--comparison-dir", str(bundle), "--output", str(output)])
    return exit_code, json.loads(output.read_text(encoding="utf-8"))


def test_passes_at_exact_improvement_and_release_floors(bundle, monkeypatch):
    monkeypatch.setenv(gate.COMPOSITE_THRESHOLD_ENV, "invalid legacy threshold")
    exit_code, report = compare(bundle)
    assert exit_code == 0
    assert report["status"] == "pass"
    assert report["passed"] is True
    assert report["composite"] == 0.7
    assert report["candidate_uri"] == CHECKPOINT_URI
    assert report["base_revision"] == BASE_REVISION
    assert report["inputs_sha256"] == digest(bundle / "inputs.json")
    assert len(report["checks"]) == 13


def test_tied_correctness_rejects_with_computed_report(bundle):
    write_judge(bundle / "osft-rag", 38)
    refresh_file_digest(bundle / "osft-rag", "judge.json")
    exit_code, report = compare(bundle)
    assert exit_code == 1
    assert report["status"] == "reject"
    assert report["composite"] == 0.7
    assert [check["name"] for check in report["checks"] if not check["pass"]] == [
        "osft-rag_vs_osft.correctness"
    ]


def test_demo_profile_uses_frozen_lower_floors_and_still_validates_evidence(bundle):
    inputs_path = bundle / "inputs.json"
    inputs = json.loads(inputs_path.read_text())
    inputs["rubric_version"] = "noka-three-way-demo-v2"
    write_json(inputs_path, inputs)
    for leg in ("base", "osft", "osft-rag"):
        manifest_path = bundle / leg / "leg.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["inputs_sha256"] = digest(inputs_path)
        write_json(manifest_path, manifest)
    for leg, correct in (("base", 27), ("osft", 8), ("osft-rag", 25)):
        write_judge(bundle / leg, correct)
        refresh_file_digest(bundle / leg, "judge.json")

    exit_code, report = compare(bundle)
    assert exit_code == 0 and report["status"] == "pass"
    assert report["rubric_version"] == inputs["rubric_version"]
    assert report["threshold"] == 0.45
    baseline = {check["name"]: check["pass"] for check in report["baseline_checks"]}
    assert baseline["osft_vs_base.correctness"] is False
    (bundle / "osft-rag" / "responses.jsonl").write_text("unbound data")
    assert compare(bundle)[1]["status"] == "error"


def test_digest_mismatch_is_an_error_before_scores_are_read(bundle):
    write_judge(bundle / "osft-rag", 50)
    exit_code, report = compare(bundle)
    assert exit_code == 1
    assert report["status"] == "error"
    assert "digest differs" in report["errors"][0]["message"]


@pytest.mark.parametrize("run_id_matches", [True, False])
def test_pipeline_publishes_rejection_for_its_failure_branch(bundle, monkeypatch, run_id_matches):
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    monkeypatch.setenv("NOKA_W04_RECEIPTS_PREFIX", "pipeline-receipts")
    monkeypatch.setenv("NOKA_PIPELINE_RUN_ID", RUN_ID if run_id_matches else "different-run")
    mirrors = []
    monkeypatch.setattr(
        gate_publish, "mirror_pipeline_receipt", lambda *record: mirrors.append(record)
    )
    write_judge(bundle / "osft-rag", 38)
    refresh_file_digest(bundle / "osft-rag", "judge.json")
    report_path = bundle / "gate.json"
    verdict_path = bundle / "verdict"

    assert gate_publish.main(
        [
            "--comparison-dir",
            str(bundle),
            "--output",
            str(report_path),
            "--verdict-output",
            str(verdict_path),
        ]
    ) == (0 if run_id_matches else 1)
    assert json.loads(report_path.read_bytes())["passed"] is False
    if run_id_matches:
        assert verdict_path.read_text() == "reject"
        assert mirrors == [(RUN_ID, "gate.json", report_path.read_bytes())]
    else:
        assert not verdict_path.exists()
        assert not mirrors


class FailingMlflowClient:
    """Stands in for MlflowEvalsClient; every log attempt fails."""

    @classmethod
    def from_env(cls):
        return cls()

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False

    def log_finished_run(self, *_args, **_kwargs):
        raise OSError("tracking unavailable")


def publish(bundle):
    report_path = bundle / "gate.json"
    verdict_path = bundle / "verdict"
    exit_code = gate_publish.main(
        [
            "--comparison-dir",
            str(bundle),
            "--output",
            str(report_path),
            "--verdict-output",
            str(verdict_path),
        ]
    )
    return exit_code, report_path, verdict_path


def test_mlflow_failure_fails_publish_after_verdict_is_written(bundle, monkeypatch, capsys):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "https://mlflow.example")
    monkeypatch.setenv("MLFLOW_EXPERIMENT", "evals")
    monkeypatch.setattr(gate_publish, "MlflowEvalsClient", FailingMlflowClient)

    exit_code, report_path, verdict_path = publish(bundle)
    assert exit_code == 1
    assert json.loads(report_path.read_bytes())["status"] == "pass"
    assert verdict_path.read_text() == "pass"
    assert "MLflow tracking failed" in capsys.readouterr().err


def test_missing_tracking_uri_keeps_publish_successful(bundle, monkeypatch):
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    monkeypatch.setenv("MLFLOW_EXPERIMENT", "evals")

    exit_code, report_path, verdict_path = publish(bundle)
    assert exit_code == 0
    assert json.loads(report_path.read_bytes())["status"] == "pass"
    assert verdict_path.read_text() == "pass"


def test_duplicate_score_is_error_even_with_updated_digest(bundle):
    path = bundle / "osft-rag" / "ragas.json"
    scores = json.loads(path.read_text(encoding="utf-8"))
    scores["details"].append(scores["details"][0])
    write_json(path, scores)
    refresh_file_digest(path.parent, path.name)
    exit_code, report = compare(bundle)
    assert exit_code == 1
    assert report["status"] == "error"
    assert "duplicate" in report["errors"][0]["message"]


@pytest.mark.parametrize(
    "option", ["--lm-eval", "--experiment", "--ragas", "--judge", "--run-name"]
)
def test_comparison_is_exclusive_from_legacy_modes(bundle, option):
    with pytest.raises(SystemExit) as early_exit:
        gate.main(["--comparison-dir", str(bundle), "--output", "unused", option, "legacy"])
    assert early_exit.value.code == 2
