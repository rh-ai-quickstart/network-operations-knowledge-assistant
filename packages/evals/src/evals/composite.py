"""Composite promotion gate.

Combines the lm-eval telecom MCQ accuracy with RAGAS RAG metrics into a
single composite score; >= 0.70 gates MLflow model-registry promotion. Per-metric
breakdowns (accuracy, completeness, relevance) are reported but only the
composite is gating (per the PRD).

The judge leg adds two separate hard thresholds on top:
judge-graded correctness >= 0.75 and off-topic refusal >= 0.90 must both
hold for promotion. Refusal is deliberately never averaged into the
composite — a safety metric in a weighted average can be masked by strong
quality legs. Contrast (over-refusal canary) is report-only.
"""

import json
import math

from common.evaluation_policy import RAGAS_METRICS
from common.mlflow import MlflowResultsError

PASS_THRESHOLD = 0.70
ACCURACY_WEIGHT = 0.5
RAG_WEIGHT = 0.5

JUDGE_CORRECTNESS_THRESHOLD = 0.75
JUDGE_REFUSAL_THRESHOLD = 0.90
JUDGE_AVAILABILITY_THRESHOLD = 0.95

# Judge metrics that gate; contrast and answer_quality are tracked report-only.
# Availability gates whenever reported so serving degradation is separated from
# answer quality without breaking legacy runs that omit the field.
JUDGE_GATING_METRICS = ("correctness", "refusal")
JUDGE_OPTIONAL_METRICS = ("contrast", "availability", "answer_quality")

LM_EVAL_ACC_KEYS = ("acc,none", "acc")


def composite_score(
    lm_eval_accuracy: float,
    ragas_scores: dict[str, float],
    judge_scores: dict[str, float] | None = None,
    correctness_threshold: float = JUDGE_CORRECTNESS_THRESHOLD,
    refusal_threshold: float = JUDGE_REFUSAL_THRESHOLD,
    composite_threshold: float = PASS_THRESHOLD,
    availability_threshold: float = JUDGE_AVAILABILITY_THRESHOLD,
) -> dict:
    """Compute the composite score and its breakdown.

    Without ``judge_scores`` the report is exactly the composite-only
    gate shape — the bootstrap promote/checkpoint-sync
    readers and older callers keep working. With it, the report carries a
    ``judge`` block and promotion additionally requires every gating
    judge metric to clear its threshold.

    A partial RAGAS set keeps the pre-existing "at least one metric"
    semantics (every consumer shares it), but the report names the absent
    legs under ``missing_ragas_metrics`` so a pass carried by one metric
    is auditable instead of silent.
    """
    known_ragas = {name: ragas_scores[name] for name in RAGAS_METRICS if name in ragas_scores}
    if not known_ragas:
        raise ValueError(f"ragas_scores must contain at least one of {RAGAS_METRICS}")
    ragas_mean = sum(known_ragas.values()) / len(known_ragas)
    composite = ACCURACY_WEIGHT * lm_eval_accuracy + RAG_WEIGHT * ragas_mean
    report = {
        "metrics": {
            "mcq_accuracy": lm_eval_accuracy,
            **known_ragas,
            "ragas_mean": ragas_mean,
        },
        "composite": composite,
        "threshold": composite_threshold,
        "passed": composite >= composite_threshold,
    }
    missing_ragas = [name for name in RAGAS_METRICS if name not in ragas_scores]
    if missing_ragas:
        report["missing_ragas_metrics"] = missing_ragas
    if judge_scores is None:
        return report
    judge_block, judge_passed = _judge_block(
        judge_scores, correctness_threshold, refusal_threshold, availability_threshold
    )
    report["judge"] = judge_block
    report["passed"] = report["passed"] and judge_passed
    return report


def judge_only_score(
    judge_scores: dict[str, float],
    correctness_threshold: float = JUDGE_CORRECTNESS_THRESHOLD,
    refusal_threshold: float = JUDGE_REFUSAL_THRESHOLD,
    availability_threshold: float = JUDGE_AVAILABILITY_THRESHOLD,
) -> dict:
    """Judge-only gate report: the composite legs did not run.

    ``evals.job.mcq.enabled`` / ``evals.job.ragas.enabled`` off (a
    judge-leg smoke test) leaves no composite to compute, so the verdict
    is the judge thresholds alone. The report deliberately carries no
    ``composite`` key: promote-checkpoint treats that as a refused
    promotion — correct for a smoke run, which must never promote.
    """
    judge_block, judge_passed = _judge_block(
        judge_scores, correctness_threshold, refusal_threshold, availability_threshold
    )
    return {
        "metrics": {
            f"judge_{name}": judge_scores[name]
            for name in (*JUDGE_GATING_METRICS, *JUDGE_OPTIONAL_METRICS)
            if name in judge_scores
        },
        "judge": judge_block,
        "gate_mode": "judge-only",
        "passed": judge_passed,
    }


def _judge_block(
    judge_scores: dict[str, float],
    correctness_threshold: float,
    refusal_threshold: float,
    availability_threshold: float = JUDGE_AVAILABILITY_THRESHOLD,
) -> tuple[dict, bool]:
    """Judge metrics + thresholds report block, and its pass verdict."""
    thresholds = {"correctness": correctness_threshold, "refusal": refusal_threshold}
    missing = [name for name in JUDGE_GATING_METRICS if name not in judge_scores]
    if missing:
        raise ValueError(f"judge_scores must contain {JUDGE_GATING_METRICS}; missing {missing}")
    judge_block = {"thresholds": thresholds}
    for name in JUDGE_GATING_METRICS:
        judge_block[name] = judge_scores[name]
    for name in JUDGE_OPTIONAL_METRICS:
        if name in judge_scores:
            judge_block[name] = judge_scores[name]
    passed = all(judge_scores[name] >= thresholds[name] for name in JUDGE_GATING_METRICS)
    if "availability" in judge_scores:
        thresholds["availability"] = availability_threshold
        passed = passed and judge_scores["availability"] >= availability_threshold
    return judge_block, passed


def as_finite_score(value: object, name: str) -> float:
    """Coerce a result-file metric value to a finite float, or name it.

    Null, boolean, non-numeric and non-finite values are errors naming the
    metric: bare ``NaN``/``Infinity`` literals parse via ``json.load``, and
    while NaN fails closed it writes an invalid-strict-JSON gate report (and
    never matches itself in duplicate checks), while Infinity exits 0 with
    ``passed=True`` on corrupt data — both must die at the loader with a
    message the operator can act on. A JSON ``true`` is rejected for the
    same reason: ``float(True) == 1.0`` would gate as a perfect score.
    """
    if value is None:
        raise ValueError(f"{name} is null — no score was produced")
    if isinstance(value, bool):
        raise ValueError(f"{name} is a boolean, not a number: {value!r}")
    try:
        score = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} is not a number: {value!r}") from error
    if not math.isfinite(score):
        raise ValueError(f"{name} is not finite: {value!r}")
    return score


def lm_eval_task_results(results_path: str) -> dict[str, dict]:
    """Validated ``results`` task→metrics mapping from an lm-eval JSON file.

    Shared by both CLIs that parse lm-eval output (``evals-gate`` file
    mode averages the per-task accuracies; ``evals-mlflow-log`` flattens
    them into per-task metrics) so a task mapping to a non-object gets
    the same named ValueError in either CLI, not a bare TypeError.
    """
    with open(results_path, encoding="utf-8") as handle:
        results = json.load(handle)
    if not isinstance(results, dict):
        raise ValueError("lm-eval results JSON must be an object")
    task_results = results.get("results", {})
    if not isinstance(task_results, dict):
        raise ValueError("lm-eval results JSON 'results' value must be an object")
    for task, task_metrics in task_results.items():
        if not isinstance(task_metrics, dict):
            raise ValueError(
                f"lm-eval results task {task!r} must map to an object: {task_metrics!r}"
            )
    return task_results


def load_lm_eval_accuracy(results_path: str) -> float:
    """Mean MCQ accuracy across tasks from an lm-eval --results JSON file."""
    accuracies = []
    for task, task_metrics in lm_eval_task_results(results_path).items():
        for key in LM_EVAL_ACC_KEYS:
            if key in task_metrics:
                accuracies.append(
                    as_finite_score(task_metrics[key], f"lm-eval metric {task}/{key}")
                )
                break
        else:
            raise ValueError(f"no accuracy metric found in task results: {task_metrics}")
    if not accuracies:
        raise ValueError("lm-eval results contain no tasks")
    return sum(accuracies) / len(accuracies)


def load_ragas_scores(results_path: str) -> dict[str, float]:
    """Load RAGAS metric means from a results JSON file."""
    with open(results_path, encoding="utf-8") as handle:
        results = json.load(handle)
    if not isinstance(results, dict):
        raise ValueError("ragas results JSON must be an object")
    scores: dict[str, float] = {}
    for name in RAGAS_METRICS:
        if name not in results:
            continue
        scores[name] = as_finite_score(results[name], f"ragas metric {name}")
    if not scores:
        # Error here, not a silent {}: otherwise the failure surfaces two
        # stages later at evals-gate as an MLflow-pointing error hiding
        # the real cause (missing/renamed keys in ragas.json).
        raise ValueError("ragas results contain no metrics — no scores were produced")
    return scores


def load_judge_scores(results_path: str) -> dict[str, float]:
    """Load the gating judge scores from an evals-judge results JSON file."""
    with open(results_path, encoding="utf-8") as handle:
        results = json.load(handle)
    if not isinstance(results, dict):
        raise ValueError("judge results JSON must be an object")
    scores: dict[str, float] = {}
    for name in JUDGE_GATING_METRICS:
        if name not in results:
            raise ValueError(
                f"judge results missing gating metric {name!r} — the judge leg did not "
                "produce a complete result (keys: " + f"{sorted(results)})"
            )
        scores[name] = as_finite_score(results[name], f"judge metric {name}")
    for name in JUDGE_OPTIONAL_METRICS:
        if results.get(name) is not None:
            scores[name] = as_finite_score(results[name], f"judge metric {name}")
    return scores


def gate_inputs_from_metrics(
    metrics: dict[str, float],
    require_judge: bool = True,
    require_composite: bool = True,
) -> tuple[float | None, dict[str, float], dict[str, float] | None]:
    """Split a flat MLflow metric dict into composite-gate inputs.

    Metric names may carry a task prefix (the eval logger writes
    ``<prefix>/<metric>``, e.g. ``telecom_qa/acc`` or ``ragas/faithfulness``);
    the bare name after the last ``/`` is what is matched (an unprefixed
    name is its own bare name). MCQ accuracy keeps the file-mode loader's
    semantics: each task (prefix) contributes one accuracy — lm-eval key
    precedence (``acc,none`` then ``acc``) applies per task — and the
    per-task values are averaged, so a run mixing both key families
    counts every task. RAGAS metrics with the same bare name from several
    sources must agree.

    Judge metrics (``judge/correctness``, ``judge/refusal``) are required
    by default: a run without them predates the judge leg and must not
    silently gate as if it had passed it. With ``require_judge=False``
    (the chart's judge toggle off — the eval Job ran without the judge
    step) a run carrying no judge metrics gates composite-only
    (``judge_scores`` is None); partially present gating metrics still
    error. ``judge/contrast`` is carried through when present
    (report-only) — its absence is not an error.

    Composite-leg metrics (MCQ accuracy, RAGAS) are likewise required by
    default. With ``require_composite=False`` (the chart's mcq/ragas
    toggles — a judge-only smoke run) absent legs read back as ``None`` /
    ``{}`` so the caller can gate judge-only; what is present is still
    read and conflicting duplicates still error.

    Non-finite metric values are rejected: bare ``NaN``/``Infinity``
    literals survive JSON parsing (and the ``float()`` in the MLflow
    client's metric reader), NaN fails closed only later and writes an
    invalid-strict-JSON gate report, while Infinity would exit 0 with
    ``passed=True`` on corrupt data.
    """
    for name, value in metrics.items():
        if isinstance(value, float) and not math.isfinite(value):
            raise MlflowResultsError(f"MLflow run metric {name!r} is not finite: {value!r}")
    accuracy = _mcq_accuracy(metrics, required=require_composite)
    ragas_scores = _ragas_scores(metrics, required=require_composite)
    judge_scores = _judge_scores(metrics, required=require_judge)
    return accuracy, ragas_scores, judge_scores


def _mcq_accuracy(metrics: dict[str, float], required: bool = True) -> float | None:
    """Mean MCQ accuracy across tasks, one accuracy per task."""
    per_task: dict[str, tuple[int, float]] = {}
    for name, value in metrics.items():
        task, _, key = name.rpartition("/")
        if key not in LM_EVAL_ACC_KEYS:
            continue
        rank = LM_EVAL_ACC_KEYS.index(key)
        current = per_task.get(task)
        if current is None or rank < current[0]:
            per_task[task] = (rank, value)
    if not per_task:
        if not required:
            return None
        raise MlflowResultsError(
            f"metrics contain no MCQ accuracy (looked for {LM_EVAL_ACC_KEYS}): {sorted(metrics)}"
        )
    return sum(value for _, value in per_task.values()) / len(per_task)


def _ragas_scores(metrics: dict[str, float], required: bool = True) -> dict[str, float]:
    """RAGAS scores by bare metric name; conflicting duplicates are an error."""
    scores: dict[str, float] = {}
    for name, value in metrics.items():
        bare_name = name.rpartition("/")[2]
        if bare_name not in RAGAS_METRICS:
            continue
        if bare_name in scores and scores[bare_name] != value:
            raise MlflowResultsError(
                f"conflicting values for RAGAS metric {bare_name!r}: "
                f"{scores[bare_name]} and {value} (from {name!r})"
            )
        scores[bare_name] = value
    if not scores and required:
        raise MlflowResultsError(
            f"metrics contain no RAGAS scores (looked for {RAGAS_METRICS}): {sorted(metrics)}"
        )
    return scores


def _judge_scores(metrics: dict[str, float], required: bool = True) -> dict[str, float] | None:
    """Gating judge scores by bare metric name; missing gating metrics are an error.

    Same bare-name matching and conflicting-duplicate rules as the RAGAS
    reader, but fail-closed on missing gating metrics: a run lacking
    ``judge/correctness`` or ``judge/refusal`` was logged by a pre-judge
    (or broken) eval job and must not gate as a pass. The one sanctioned
    exception is ``required=False`` — the eval Job's judge toggle was off,
    so a run with no judge metrics at all gates composite-only. Partial
    gating metrics still error even then: half a judge leg is a broken
    run, not a disabled one.
    """
    scores: dict[str, float] = {}
    for name, value in metrics.items():
        bare_name = name.rpartition("/")[2]
        if bare_name not in JUDGE_GATING_METRICS and bare_name not in JUDGE_OPTIONAL_METRICS:
            continue
        if bare_name in scores and scores[bare_name] != value:
            raise MlflowResultsError(
                f"conflicting values for judge metric {bare_name!r}: "
                f"{scores[bare_name]} and {value} (from {name!r})"
            )
        scores[bare_name] = value
    missing = [name for name in JUDGE_GATING_METRICS if name not in scores]
    if not missing:
        return scores
    if required or missing != list(JUDGE_GATING_METRICS):
        raise MlflowResultsError(
            f"metrics contain no judge scores for {missing} — the run predates the "
            "judge leg or the judge step failed (looked for judge/<metric>): "
            f"{sorted(metrics)}"
        )
    return None
