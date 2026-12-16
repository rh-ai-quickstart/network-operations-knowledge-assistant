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


PRIOR_RUN_ID = "ef870282-cac2-4f47-b250-d37fa6bee62a"


def _freeze_legs_to_prior_run(bundle):
    """Rewrite every leg manifest to a PRIOR run: run id replaced, the
    inputs hash set to an unreproducible archival value (content evidence
    still validates — file digests are untouched)."""
    for leg in ("base", "osft", "osft-rag"):
        manifest_path = bundle / leg / "leg.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["run_id"] = PRIOR_RUN_ID
        manifest["inputs_sha256"] = "0" * 64
        write_json(manifest_path, manifest)


def test_pinned_collection_reuse_passes_cross_run_identity(bundle):
    """Score/gate-only retries: legs frozen to a prior run still gate when
    the manifest pins that run (collection_reuse_run_id) — exactly the
    run-scoped identity fields are exempt; digests and scores still gate."""
    inputs_path = bundle / "inputs.json"
    inputs = json.loads(inputs_path.read_text())
    inputs["collection_reuse_run_id"] = PRIOR_RUN_ID
    write_json(inputs_path, inputs)
    _freeze_legs_to_prior_run(bundle)

    exit_code, report = compare(bundle)
    assert exit_code == 0 and report["status"] == "pass"
    assert report["collection_reuse_run_id"] == PRIOR_RUN_ID


def test_prior_run_legs_without_the_pin_are_rejected(bundle):
    _freeze_legs_to_prior_run(bundle)
    exit_code, report = compare(bundle)
    assert exit_code == 1 and report["status"] == "error"
    assert "identity differs" in report["errors"][0]["message"]


def _freeze_inputs_key(bundle, key, value):
    inputs_path = bundle / "inputs.json"
    inputs = json.loads(inputs_path.read_text())
    inputs[key] = value
    write_json(inputs_path, inputs)
    for leg in ("base", "osft", "osft-rag"):
        manifest_path = bundle / leg / "leg.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["inputs_sha256"] = digest(inputs_path)
        write_json(manifest_path, manifest)


def _freeze_min_coverage(bundle, value):
    _freeze_inputs_key(bundle, "ragas_min_coverage", value)


def _make_ragas_sparse(bundle, covered_ids):
    """Rewrite ragas.json with answer_relevancy scored on only
    ``covered_ids`` (the judge-gateway hard cut), keeping every other
    metric fully scored."""
    leg = bundle / "osft-rag"
    full = dict.fromkeys(RAGAS_METRICS, 0.7)
    reduced = {metric: 0.7 for metric in RAGAS_METRICS if metric != "answer_relevancy"}
    details = [
        {"id": fixture_id, "values": dict(full) if fixture_id in covered_ids else dict(reduced)}
        for fixture_id in ANSWERABLE_IDS
    ]
    row_count = len(ANSWERABLE_IDS)
    write_json(
        leg / "ragas.json",
        {
            # Every scored value is 0.7, so every mean is 0.7 however many
            # rows a metric is missing — the counts are what differ.
            "means": dict.fromkeys(RAGAS_METRICS, 0.7),
            "scored_counts": {
                metric: row_count if metric != "answer_relevancy" else len(covered_ids)
                for metric in RAGAS_METRICS
            },
            "expected_counts": dict.fromkeys(RAGAS_METRICS, row_count),
            "details": details,
        },
    )
    refresh_file_digest(leg, "ragas.json")


def test_sparse_metric_below_the_frozen_floor_is_an_error(bundle):
    covered_ids = set(ANSWERABLE_IDS[:30])  # 30/49 ≈ 0.61
    _freeze_min_coverage(bundle, 0.7)
    _make_ragas_sparse(bundle, covered_ids)
    exit_code, report = compare(bundle)
    assert exit_code == 1 and report["status"] == "error"
    assert (
        "answer_relevancy coverage 0.612 is below the manifest minimum 0.7"
        in report["errors"][0]["message"]
    )


def test_sparse_metric_meeting_the_frozen_floor_gates(bundle):
    covered_ids = set(ANSWERABLE_IDS[:30])  # 30/49 ≈ 0.61 >= 0.6
    _freeze_min_coverage(bundle, 0.6)
    _make_ragas_sparse(bundle, covered_ids)
    exit_code, report = compare(bundle)
    assert exit_code == 0 and report["status"] == "pass"


def test_sparse_metric_needs_an_explicit_lowered_floor(bundle):
    """Default floor is full evidence: without ragas_min_coverage in the
    frozen inputs, partial evidence is exactly the old hard error."""
    _make_ragas_sparse(bundle, set(ANSWERABLE_IDS[:30]))
    exit_code, report = compare(bundle)
    assert exit_code == 1 and report["status"] == "error"
    assert "below the manifest minimum 1.0" in report["errors"][0]["message"]


def _write_ragas_subset(bundle, names):
    leg = bundle / "osft-rag"
    means = {metric: 0.7 for metric in names}
    counts = {metric: len(ANSWERABLE_IDS) for metric in names}
    write_json(
        leg / "ragas.json",
        {
            "means": means,
            "scored_counts": counts,
            "expected_counts": counts,
            "details": [{"id": fixture_id, "values": dict(means)} for fixture_id in ANSWERABLE_IDS],
        },
    )
    refresh_file_digest(leg, "ragas.json")


def test_frozen_metric_subset_gates_over_exactly_those_metrics(bundle):
    # The manifest froze a three-metric set (the deployment's answer to a
    # judge that cannot produce answer_relevancy); the report and the
    # composite carry exactly that set.
    names = [name for name in RAGAS_METRICS if name != "answer_relevancy"]
    _freeze_inputs_key(bundle, "ragas_metrics", names)
    _write_ragas_subset(bundle, names)
    exit_code, report = compare(bundle)
    assert exit_code == 0 and report["status"] == "pass"
    assert set(report["legs"]["osft-rag"]["ragas"]) == set(names)


def test_metric_subset_rejects_evidence_for_unfrozen_metrics(bundle):
    # A report carrying a metric outside the frozen set is an error —
    # dropping a metric must be a manifest decision, not report drift.
    names = [name for name in RAGAS_METRICS if name != "answer_relevancy"]
    _freeze_inputs_key(bundle, "ragas_metrics", names)
    exit_code, report = compare(bundle)  # default ragas.json carries all four
    assert exit_code == 1 and report["status"] == "error"
    assert "invalid or incomplete keys" in report["errors"][0]["message"]


def test_metric_subset_must_name_supported_metrics(bundle):
    _freeze_inputs_key(bundle, "ragas_metrics", ["bogus"])
    exit_code, report = compare(bundle)
    assert exit_code == 1 and report["status"] == "error"
    assert "subset of the supported RAGAS metrics" in report["errors"][0]["message"]


CHECKPOINT_PIN = str(UUID(int=7))


def test_candidate_uri_may_address_the_frozen_checkpoint_run(bundle):
    """In-place checkpoint reuse keeps the candidate under the ORIGIN
    run's S4 prefix; the frozen checkpoint_run_id authorizes exactly
    that prefix (mirrors the collection-reuse run-scoped exemption)."""
    _freeze_inputs_key(bundle, "checkpoint_run_id", CHECKPOINT_PIN)
    candidate_path = bundle / "candidate.json"
    candidate = json.loads(candidate_path.read_text())
    candidate["raw_uri"] = (
        f"s3://models/checkpoints/example_platform-model/pipeline-{CHECKPOINT_PIN}"
    )
    write_json(candidate_path, candidate)
    exit_code, report = compare(bundle)
    assert exit_code == 0 and report["status"] == "pass"
    assert CHECKPOINT_PIN in report["candidate_uri"]


def test_candidate_uri_not_matching_the_frozen_checkpoint_run_is_an_error(bundle):
    _freeze_inputs_key(bundle, "checkpoint_run_id", CHECKPOINT_PIN)
    exit_code, report = compare(bundle)  # candidate still addresses this run
    assert exit_code == 1 and report["status"] == "error"
    assert "does not address" in report["errors"][0]["message"]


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


def test_metric_subset_cannot_drop_the_required_metrics(bundle):
    """faithfulness is indexed unconditionally by the promotion policy's
    absolute checks — a manifest subset dropping it is rejected before the
    gate reaches the KeyError."""
    _freeze_inputs_key(bundle, "ragas_metrics", ["context_recall"])
    exit_code, report = compare(bundle)
    assert exit_code == 1 and report["status"] == "error"
    assert "must keep the required metrics" in report["errors"][0]["message"]


def _make_row_no_evidence(bundle, fixture_id):
    """Turn one answerable fixture into a refusal: status policy_refusal,
    no retrieved contexts — deterministically zero-scored by score.py."""
    leg = bundle / "osft-rag"
    rows = [json.loads(line) for line in (leg / "responses.jsonl").read_text().splitlines()]
    for row in rows:
        if row["id"] == fixture_id:
            row["status"] = "policy_refusal"
            row["retrieved_contexts"] = []
    (leg / "responses.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )
    refresh_file_digest(leg, "responses.jsonl")


def _rewrite_ragas_rows(bundle, values_for):
    leg = bundle / "osft-rag"
    details = [
        {"id": fixture_id, "values": values_for(fixture_id)} for fixture_id in ANSWERABLE_IDS
    ]
    write_json(
        leg / "ragas.json",
        {
            "means": {
                metric: (
                    fmean(row["values"][metric] for row in details if metric in row["values"])
                    if any(metric in row["values"] for row in details)
                    else 0.7
                )
                for metric in RAGAS_METRICS
            },
            "scored_counts": {
                metric: sum(metric in row["values"] for row in details) for metric in RAGAS_METRICS
            },
            "expected_counts": dict.fromkeys(RAGAS_METRICS, len(ANSWERABLE_IDS)),
            "details": details,
        },
    )
    refresh_file_digest(leg, "ragas.json")


def test_no_evidence_row_must_carry_every_active_metric(bundle):
    """Refusals are scored deterministically (never sent to the judge), so
    an omitting one is a writer bug that could skip the 0.0 penalty."""
    no_evidence_id = ANSWERABLE_IDS[0]
    _make_row_no_evidence(bundle, no_evidence_id)
    _rewrite_ragas_rows(
        bundle,
        lambda fixture_id: (
            {metric: 0.0 for metric in RAGAS_METRICS if metric != "answer_relevancy"}
            if fixture_id == no_evidence_id
            else dict.fromkeys(RAGAS_METRICS, 0.7)
        ),
    )
    exit_code, report = compare(bundle)
    assert exit_code == 1 and report["status"] == "error"
    assert "must carry a value for every active metric" in report["errors"][0]["message"]


def test_empty_row_values_are_valid_partial_evidence(bundle):
    """A row the judge could not grade at all ({} values) stays valid as
    long as per-metric coverage meets the frozen floor — the empty dict is
    not itself an error (fixes the false rejection on valid partial
    evidence)."""
    _freeze_min_coverage(bundle, 0.6)
    uncovered = set(ANSWERABLE_IDS[30:])  # 19/49 ≈ 0.39 uncovered ≈ 0.61 covered
    _rewrite_ragas_rows(
        bundle,
        lambda fixture_id: {} if fixture_id in uncovered else dict.fromkeys(RAGAS_METRICS, 0.7),
    )
    exit_code, report = compare(bundle)
    assert exit_code == 0 and report["status"] == "pass"


def test_strict_gate_decouples_direct_osft_floor_from_osft_rag(bundle):
    """Direct no-RAG osft clears a 0.45 absolute floor (+ relative lift over base),
    while osft-rag still enforces the 0.75 production correctness floor."""
    for leg, correct in (("base", 22), ("osft", 28), ("osft-rag", 41)):
        write_judge(bundle / leg, correct)
        refresh_file_digest(bundle / leg, "judge.json")

    exit_code, report = compare(bundle)
    assert exit_code == 0 and report["status"] == "pass"
    checks = {check["name"]: check for check in report["checks"]}
    assert checks["osft.correctness"]["threshold"] == 0.45
    assert checks["osft-rag.correctness"]["threshold"] == 0.75
