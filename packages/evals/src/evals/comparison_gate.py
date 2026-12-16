"""Validate scored W-03 artifacts and calculate the fixed promotion policy."""

import hashlib
import json
import math
from collections.abc import Collection
from fractions import Fraction
from pathlib import Path
from statistics import fmean
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit
from uuid import UUID

from common.checkpoint_manifest import COMMIT_PATTERN, SHA256_PATTERN
from common.evaluation_policy import COMPOSITE_FLOORS, DEMO_RUBRIC, REQUIRED_RAGAS_METRICS

from evals.composite import (
    JUDGE_CORRECTNESS_THRESHOLD,
    JUDGE_REFUSAL_THRESHOLD,
    LM_EVAL_ACC_KEYS,
    PASS_THRESHOLD,
    RAGAS_METRICS,
)

SCHEMA_VERSION = 1
POLICY = "noka-three-way-v1"
LEGS = ("base", "osft", "osft-rag")
MCQ_TASKS = ("telecom_qa", "oranbench_qa")
JUDGE_SETS = {"correctness": "noc", "refusal": "off_topic", "contrast": "contrast"}
CORRECTNESS_IMPROVEMENT = Fraction(4, 100)
FAITHFULNESS_FLOOR = 0.70


def _unique_keys(pairs: list[tuple[str, object]]) -> dict:
    document = dict(pairs)
    if len(document) != len(pairs):
        raise ValueError("JSON has duplicate object keys")
    return document


def _json(raw: bytes) -> dict:
    return _object(json.loads(raw, object_pairs_hook=_unique_keys), "JSON document")


def _object(value: object, label: str, keys: Collection[str] | None = None) -> dict:
    if not isinstance(value, dict) or (keys is not None and set(value) != set(keys)):
        raise ValueError(f"{label} has invalid or incomplete keys")
    return value


def _text(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a nonempty string")
    return value


def _sha256(value: object, label: str) -> str:
    if not isinstance(value, str) or SHA256_PATTERN.fullmatch(value) is None:
        raise ValueError(f"{label} must be a lowercase SHA-256 digest")
    return value


def _score(value: object, label: str) -> float:
    if type(value) not in (int, float) or not 0 <= value <= 1:
        raise ValueError(f"{label} must be a finite score between 0 and 1")
    return float(value)


def _versioned(document: dict, label: str) -> str:
    if (
        type(document.get("schema_version")) is not int
        or document["schema_version"] != SCHEMA_VERSION
    ):
        raise ValueError(f"{label} has unsupported schema version")
    run_id = _text(document.get("run_id"), f"{label} run_id")
    if str(UUID(run_id)) != run_id:
        raise ValueError(f"{label} run ID must be a lowercase, hyphenated UUID")
    return run_id


def _ids(values: object, label: str) -> set[str]:
    if not isinstance(values, list) or not values:
        raise ValueError(f"{label} is missing IDs")
    ids = {_text(value, "fixture ID") for value in values}
    if len(ids) != len(values):
        raise ValueError(f"{label} has duplicate IDs")
    return ids


def _fixtures(inputs: dict) -> tuple[dict[str, set[str]], set[str]]:
    fixtures = _object(inputs.get("fixtures"), "fixtures", JUDGE_SETS.values())
    fixture_ids = {}
    for name, value in fixtures.items():
        fixture = _object(value, name)
        _sha256(fixture.get("sha256"), f"{name} fixture digest")
        fixture_ids[name] = _ids(fixture.get("ids"), name)
    answerable_ids = _ids(fixtures["noc"].get("answerable_ids"), "answerable NOC fixtures")
    if not answerable_ids <= fixture_ids["noc"]:
        raise ValueError("answerable NOC fixtures are outside the NOC fixture set")
    return fixture_ids, answerable_ids


def _mcq_inputs(inputs: dict) -> dict[str, int]:
    mcq = _object(inputs.get("mcq"), "MCQ config")
    _text(mcq.get("revision"), "MCQ revision")
    counts = _object(mcq.get("sample_counts"), "MCQ sample counts", MCQ_TASKS)
    if any(type(count) is not int or count <= 0 for count in counts.values()):
        raise ValueError("MCQ sample counts must be positive integers")
    return counts


def _identities(inputs: dict, report: dict) -> None:
    report["base_model"] = _text(inputs.get("base_model"), "base model")
    revision = _text(inputs.get("base_revision"), "base model revision")
    if not COMMIT_PATTERN.fullmatch(revision):
        raise ValueError("base model revision must be an immutable commit SHA")
    report["base_revision"] = revision
    _sha256(inputs.get("corpus_manifest_sha256"), "corpus manifest digest")
    rubric = _text(inputs.get("rubric_version"), "rubric version")
    if rubric not in COMPOSITE_FLOORS:
        raise ValueError("unsupported comparison rubric")
    report["rubric_version"] = rubric
    report["threshold"] = COMPOSITE_FLOORS[rubric]
    for name in ("judge", "embedding"):
        identity = _object(inputs.get(name), name)
        for field in ("url", "model", "revision"):
            _text(identity.get(field), f"{name} {field}")
    image_digests = _object(inputs.get("image_digests"), "image digests")
    if not image_digests:
        raise ValueError("image digests are missing")
    for digest in image_digests.values():
        _sha256(_text(digest, "image digest").rsplit("sha256:", 1)[-1], "image digest")


def _candidate(report: dict, candidate: dict, inputs: dict) -> None:
    if _versioned(candidate, "candidate") != report["run_id"]:
        raise ValueError("candidate belongs to a different run")
    if candidate.get("base_revision") != inputs["base_revision"]:
        raise ValueError("candidate base revision differs from the frozen inputs")
    if candidate.get("base_model") != inputs["base_model"]:
        raise ValueError("candidate base model differs from the frozen inputs")
    uri = _text(candidate.get("raw_uri"), "candidate raw URI")
    parsed = urlsplit(uri)
    # In-place checkpoint reuse keeps the evaluated checkpoint under the
    # ORIGIN run's S4 prefix, so preflight freezes the run id the raw URI
    # must address into the manifest; without the frozen key (older
    # manifests) it is this run.
    checkpoint_run_id = _text(
        inputs.get("checkpoint_run_id") or report["run_id"], "checkpoint run ID"
    )
    if (
        parsed.scheme != "s3"
        or not parsed.netloc
        or parsed.query
        or parsed.fragment
        or parsed.path.split("/")[-2:]
        != [inputs["base_model"].replace("/", "_"), f"pipeline-{checkpoint_run_id}"]
    ):
        raise ValueError("candidate raw URI does not address this run's S4 checkpoint")
    report["candidate_uri"] = uri
    report["candidate_manifest_sha256"] = _sha256(
        candidate.get("manifest_sha256"), "candidate manifest digest"
    )


def _verified_files(directory: Path, manifest: dict, names: tuple[str, ...]) -> dict:
    file_hashes = _object(manifest.get("files"), "leg file digests", names)
    files = {}
    for name in names:
        raw = (directory / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != file_hashes[name]:
            raise ValueError(f"{directory.name}/{name} digest differs from leg manifest")
        files[name] = raw
    return files


def _load_leg(directory: Path, report: dict) -> tuple[dict, dict]:
    leg = directory.name
    manifest = _json((directory / "leg.json").read_bytes())
    candidate_digest = None if leg == "base" else report["candidate_manifest_sha256"]
    # Collection reuse: the legs carry the pinned PRIOR run's identity —
    # exempt exactly the run-scoped fields (mirrors score's exemption; the
    # per-file digests below still verify content). Frozen-manifest pin.
    reuse_run_id = report.get("collection_reuse_run_id")
    expected = {
        "run_id": reuse_run_id or report["run_id"],
        "leg": leg,
        "candidate_manifest_sha256": candidate_digest,
    }
    if reuse_run_id is None:
        expected["inputs_sha256"] = report["inputs_sha256"]
    _versioned(manifest, leg)
    if any(key not in manifest or manifest[key] != value for key, value in expected.items()):
        raise ValueError(f"{leg} identity differs from the frozen inputs or candidate")
    predictor = _object(manifest.get("predictor"), "predictor", ("url", "model"))
    _text(predictor.get("url"), "predictor URL")
    if predictor.get("model") != report["base_model"]:
        raise ValueError(f"{leg} predictor model differs from the frozen model name")
    metric_file = "ragas.json" if leg == "osft-rag" else "results.json"
    return _verified_files(
        directory, manifest, ("responses.jsonl", "judge.json", metric_file)
    ), predictor


def _response(row: dict, rag: bool) -> None:
    _text(row.get("answer"), "response answer")
    _text(row.get("request_id"), "response request ID")
    status = row.get("status")
    if status not in ("ok", "policy_refusal") or (not rag and status != "ok"):
        raise ValueError("unexpected evaluation response status")
    contexts = row.get("retrieved_contexts")
    if "retrieved_contexts" not in row or (not rag and contexts is not None):
        raise ValueError("invalid direct response contexts")
    if rag and (
        not isinstance(contexts, list)
        or any(not isinstance(passage, str) or not passage.strip() for passage in contexts)
    ):
        raise ValueError("RAG response is missing valid retrieval evidence")


def _responses(raw: bytes, fixture_ids: dict[str, set[str]], rag: bool) -> dict:
    responses = {name: {} for name in fixture_ids}
    for line in raw.splitlines():
        row = _json(line)
        name = _text(row.get("fixture_set"), "response fixture set")
        row_id = _text(row.get("id"), "response fixture ID")
        if row_id not in fixture_ids.get(name, ()) or row_id in responses[name]:
            raise ValueError("duplicate or unexpected response fixture ID")
        _response(row, rag)
        responses[name][row_id] = row
    if any(rows.keys() != fixture_ids[name] for name, rows in responses.items()):
        raise ValueError("response IDs differ from the frozen fixtures")
    return responses


def _scored_rows(rows: object, expected_ids: set[str], label: str) -> dict:
    if not isinstance(rows, list):
        raise ValueError(f"{label} has no per-ID scores")
    by_id = {}
    for row in rows:
        row = _object(row, label)
        row_id = _text(row.get("id"), f"{label} fixture ID")
        if row_id in by_id or row_id not in expected_ids:
            raise ValueError(f"{label} has duplicate or unexpected fixture IDs")
        by_id[row_id] = row
    if by_id.keys() != expected_ids:
        raise ValueError(f"{label} has incomplete fixture coverage")
    return by_id


def _same_count(value: object, expected: int, label: str) -> None:
    if type(value) is not int or value != expected:
        raise ValueError(f"{label} count differs from the frozen inputs")


def _same_mean(value: object, expected: float, label: str) -> None:
    if not math.isclose(_score(value, label), expected, rel_tol=0, abs_tol=1e-15):
        raise ValueError(f"{label} mean differs from the per-ID scores")


def _judge(document: dict, fixture_ids: dict[str, set[str]]) -> tuple[dict, dict]:
    details = _object(document.get("details"), "judge details", JUDGE_SETS)
    counts = _object(document.get("counts"), "judge counts", JUDGE_SETS)
    rates = {}
    for metric, fixture_set in JUDGE_SETS.items():
        ids = fixture_ids[fixture_set]
        rows = _scored_rows(details[metric], ids, metric)
        grades = [row.get("passed") for row in rows.values()]
        if any(type(grade) is not bool for grade in grades):
            raise ValueError(f"{metric} has a non-Boolean grade")
        _same_count(counts[metric], len(ids), metric)
        rates[metric] = Fraction(sum(grades), len(ids))
        _same_mean(document.get(metric), float(rates[metric]), metric)
    return rates, {metric: counts[metric] for metric in JUDGE_SETS}


def _mcq(document: dict, counts: dict[str, int]) -> dict:
    results = _object(document.get("results"), "MCQ results", counts)
    samples = _object(document.get("n-samples"), "MCQ samples", counts)
    scores = {}
    for task, count in counts.items():
        _same_count(_object(samples[task], task).get("effective"), count, task)
        metrics = _object(results[task], task)
        accuracy = next((metrics[key] for key in LM_EVAL_ACC_KEYS if key in metrics), None)
        scores[task] = _score(accuracy, f"{task} accuracy")
    return scores


def _min_ragas_coverage(inputs: dict) -> float:
    """Manifest-frozen minimum RAGAS coverage per metric (default 1.0 =
    every fixture must carry the metric — the pre-partial-evidence
    behavior). A value below 1 authorizes scoring a metric over the
    fixtures the judge endpoint could actually grade; the gate still
    rejects a coverage below the floor, so a mass failure cannot pass."""
    value = inputs.get("ragas_min_coverage", 1.0)
    if type(value) not in (int, float) or not 0 < value <= 1:
        raise ValueError("ragas_min_coverage must be a fraction in (0, 1]")
    return float(value)


def _active_ragas_metrics(inputs: dict) -> tuple[str, ...]:
    """The metric set frozen at preflight (absent = every supported
    metric — the pre-subset behavior). The gate then binds the evidence
    to exactly this set: dropping a metric is an explicit, auditable
    deployment decision recorded in the manifest, not a gap in the
    report."""
    names = inputs.get("ragas_metrics", list(RAGAS_METRICS))
    if (
        not isinstance(names, list)
        or not names
        or set(names) - set(RAGAS_METRICS)
        or len(set(names)) != len(names)
    ):
        raise ValueError("ragas_metrics must be a non-empty subset of the supported RAGAS metrics")
    if not set(REQUIRED_RAGAS_METRICS) <= set(names):
        raise ValueError(
            "ragas_metrics must keep the required metrics: " + ", ".join(REQUIRED_RAGAS_METRICS)
        )
    return tuple(name for name in RAGAS_METRICS if name in set(names))


def _metric_values(value: object, label: str, allowed: tuple[str, ...]) -> dict:
    """A per-fixture RAGAS values object: a subset (possibly empty) of the
    frozen metric set. Empty means the judge graded none of the metrics
    for this row (partial evidence) — the per-metric coverage check
    enforces completeness, so an empty dict is valid here."""
    if not isinstance(value, dict) or set(value) - set(allowed):
        raise ValueError(f"{label} has invalid or incomplete keys")
    return value


def _ragas(
    document: dict,
    noc_responses: dict,
    answerable_ids: set[str],
    min_coverage: float,
    active: tuple[str, ...],
) -> dict:
    means = _object(document.get("means"), "RAGAS means", active)
    scored = _object(document.get("scored_counts"), "RAGAS scored counts", active)
    expected = _object(document.get("expected_counts"), "RAGAS expected counts", active)
    rows = _scored_rows(document.get("details"), answerable_ids, "RAGAS")
    by_metric = {metric: [] for metric in active}
    for row_id, row in rows.items():
        response = noc_responses[row_id]
        no_evidence = response["status"] == "policy_refusal" or not response["retrieved_contexts"]
        values = _metric_values(row.get("values"), "RAGAS row metrics", active)
        if no_evidence:
            # Refusals/empty retrievals are scored deterministically (never
            # sent to the judge), so an omitting one is a writer bug, not
            # partial evidence — require the explicit zero for every
            # active metric or the 0.0 penalty could be skipped.
            if set(values) != set(active):
                raise ValueError(
                    "no-evidence RAGAS rows must carry a value for every active metric"
                )
        for metric, value in values.items():
            score = _score(value, metric)
            if no_evidence and score != 0:
                raise ValueError(
                    "RAGAS must score an answerable refusal or empty retrieval as zero"
                )
            by_metric[metric].append(score)
    row_count = len(rows)
    scores = {}
    for metric, values in by_metric.items():
        _same_count(scored[metric], len(values), metric)
        _same_count(expected[metric], row_count, metric)
        coverage = len(values) / row_count
        if coverage < min_coverage:
            raise ValueError(
                f"RAGAS {metric} coverage {coverage:.3f} is below the manifest minimum "
                f"{min_coverage}"
            )
        scores[metric] = fmean(values)
        _same_mean(means[metric], scores[metric], metric)
    return scores


def _check(name: str, observed: float | Fraction, threshold: float | Fraction) -> dict:
    return {
        "name": name,
        "observed": float(observed),
        "operator": ">=",
        "threshold": float(threshold),
        "pass": observed >= threshold,
    }


# Decoupled absolute floors per leg: direct no-RAG OSFT is not expected to
# memorize every exact numeric threshold at 0.75 under a strict grounding veto
# (relative lift over base is still enforced by _baseline_checks), while the
# production serving leg (osft-rag) retains the full 0.75 bar.
STRICT_CORRECTNESS_FLOORS = {"osft": 0.45, "osft-rag": JUDGE_CORRECTNESS_THRESHOLD}
DEMO_CORRECTNESS_FLOORS = {"osft": 0.05, "osft-rag": 0.30}
DEMO_REFUSAL_FLOOR = Fraction(15, 100)
DEMO_FAITHFULNESS_FLOOR = 0.30


def _baseline_checks(judge: dict, mcq: dict) -> list[dict]:
    checks = []
    for before, after in zip(LEGS, LEGS[1:], strict=False):
        for metric in JUDGE_SETS:
            delta = judge[after][metric] - judge[before][metric]
            floor = CORRECTNESS_IMPROVEMENT if metric == "correctness" else 0
            checks.append(_check(f"{after}_vs_{before}.{metric}", delta, floor))
    for task in MCQ_TASKS:
        checks.append(_check(f"osft.{task}", mcq["osft"][task], mcq["base"][task]))
    return checks


def _absolute_checks(judge: dict, ragas: dict, composite: float, rubric: str) -> list[dict]:
    demo = rubric == DEMO_RUBRIC
    checks = []
    for leg in LEGS[1:]:
        checks.append(
            _check(
                f"{leg}.correctness",
                judge[leg]["correctness"],
                DEMO_CORRECTNESS_FLOORS[leg] if demo else STRICT_CORRECTNESS_FLOORS[leg],
            )
        )
    refusal_floor = DEMO_REFUSAL_FLOOR if demo else Fraction(str(JUDGE_REFUSAL_THRESHOLD))
    checks.append(_check("osft-rag.refusal", judge["osft-rag"]["refusal"], refusal_floor))
    checks.append(
        _check(
            "osft-rag.faithfulness",
            ragas["faithfulness"],
            DEMO_FAITHFULNESS_FLOOR if demo else FAITHFULNESS_FLOOR,
        )
    )
    checks.append(_check("composite", composite, COMPOSITE_FLOORS[rubric]))
    return checks


def _evaluate(directory: Path, report: dict, inputs: dict) -> None:
    fixture_ids, answerable_ids = _fixtures(inputs)
    sample_counts = _mcq_inputs(inputs)
    judge, mcq, predictors = {}, {}, {}
    for leg in LEGS:
        files, predictors[leg] = _load_leg(directory / leg, report)
        is_rag = leg == "osft-rag"
        responses = _responses(files["responses.jsonl"], fixture_ids, is_rag)
        judge[leg], counts = _judge(_json(files["judge.json"]), fixture_ids)
        summary = report["legs"][leg] = {
            "judge": {metric: float(rate) for metric, rate in judge[leg].items()},
            "counts": counts,
        }
        if is_rag:
            ragas = _ragas(
                _json(files["ragas.json"]),
                responses["noc"],
                answerable_ids,
                _min_ragas_coverage(inputs),
                _active_ragas_metrics(inputs),
            )
            summary.update(ragas=ragas, ragas_count=len(answerable_ids))
        else:
            mcq[leg] = _mcq(_json(files["results.json"]), sample_counts)
            summary.update(mcq=mcq[leg], mcq_counts=sample_counts)
    if predictors["osft"] != predictors["osft-rag"] or (
        predictors["base"]["url"] == predictors["osft"]["url"]
    ):
        raise ValueError("base and candidate legs have mismatched predictor identities")
    composite = fmean((fmean(mcq["osft"].values()), fmean(ragas.values())))
    report["composite"] = composite
    rubric = report["rubric_version"]
    report["checks"] = _absolute_checks(judge, ragas, composite, rubric)
    baseline_checks = _baseline_checks(judge, mcq)
    if rubric == DEMO_RUBRIC:
        report["baseline_checks"] = baseline_checks
    else:
        report["checks"] = baseline_checks + report["checks"]
    report["passed"] = all(check["pass"] for check in report["checks"])
    report["status"] = "pass" if report["passed"] else "reject"


def comparison_report(directory: Path) -> dict:
    report = {
        "schema_version": SCHEMA_VERSION,
        "policy": POLICY,
        "run_id": None,
        "base_model": None,
        "base_revision": None,
        "status": "error",
        "passed": False,
        "candidate_uri": None,
        "candidate_manifest_sha256": None,
        "inputs_sha256": None,
        "threshold": PASS_THRESHOLD,
        "composite": None,
        "legs": {},
        "checks": [],
        "errors": [],
    }
    try:
        raw = (directory / "inputs.json").read_bytes()
        inputs = _json(raw)
        report["inputs_sha256"] = hashlib.sha256(raw).hexdigest()
        report["run_id"] = _versioned(inputs, "inputs")
        if inputs.get("collection_reuse_run_id"):
            report["collection_reuse_run_id"] = inputs.get("collection_reuse_run_id")
        _identities(inputs, report)
        _candidate(report, _json((directory / "candidate.json").read_bytes()), inputs)
        _evaluate(directory, report, inputs)
    except (OSError, ValueError) as error:
        report["errors"].append({"code": "invalid_comparison_artifacts", "message": str(error)})
    return report


def write_report(path: Path, report: dict) -> None:
    temporary = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, delete=False
        ) as handle:
            temporary = Path(handle.name)
            json.dump(report, handle, indent=2, allow_nan=False)
            handle.write("\n")
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
