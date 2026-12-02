"""Composite promotion gate.

Combines the lm-eval telecom MCQ accuracy with RAGAS RAG metrics into a
single composite score; >= 0.70 gates MLflow model-registry promotion. Per-metric
breakdowns (accuracy, completeness, relevance) are reported but only the
composite is gating (per the PRD).

The judge leg (APPENG-7122) adds two separate hard thresholds on top:
judge-graded correctness >= 0.75 and off-topic refusal >= 0.90 must both
hold for promotion. Refusal is deliberately never averaged into the
composite — a safety metric in a weighted average can be masked by strong
quality legs. Contrast (over-refusal canary) is report-only.
"""

import json

PASS_THRESHOLD = 0.70
ACCURACY_WEIGHT = 0.5
RAG_WEIGHT = 0.5

JUDGE_CORRECTNESS_THRESHOLD = 0.75
JUDGE_REFUSAL_THRESHOLD = 0.90

# Judge metrics that gate; contrast is tracked but never gates (report-only).
JUDGE_GATING_METRICS = ("correctness", "refusal")

RAGAS_METRICS = ("faithfulness", "answer_relevancy", "context_precision", "context_recall")

LM_EVAL_ACC_KEYS = ("acc,none", "acc")


def composite_score(
    lm_eval_accuracy: float,
    ragas_scores: dict[str, float],
    judge_scores: dict[str, float] | None = None,
    correctness_threshold: float = JUDGE_CORRECTNESS_THRESHOLD,
    refusal_threshold: float = JUDGE_REFUSAL_THRESHOLD,
    composite_threshold: float = PASS_THRESHOLD,
) -> dict:
    """Compute the composite score and its breakdown.

    Without ``judge_scores`` the report is exactly the pre-APPENG-7122
    shape (composite-only gate) — the bootstrap promote/checkpoint-sync
    readers and older callers keep working. With it, the report carries a
    ``judge`` block and promotion additionally requires every gating
    judge metric to clear its threshold.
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
    if judge_scores is None:
        return report
    judge_block, judge_passed = _judge_block(judge_scores, correctness_threshold, refusal_threshold)
    report["judge"] = judge_block
    report["passed"] = report["passed"] and judge_passed
    return report


def judge_only_score(
    judge_scores: dict[str, float],
    correctness_threshold: float = JUDGE_CORRECTNESS_THRESHOLD,
    refusal_threshold: float = JUDGE_REFUSAL_THRESHOLD,
) -> dict:
    """Judge-only gate report: the composite legs did not run.

    ``evals.job.mcq.enabled`` / ``evals.job.ragas.enabled`` off (a
    judge-leg smoke test) leaves no composite to compute, so the verdict
    is the judge thresholds alone. The report deliberately carries no
    ``composite`` key: promote-checkpoint treats that as a refused
    promotion — correct for a smoke run, which must never promote.
    """
    judge_block, judge_passed = _judge_block(judge_scores, correctness_threshold, refusal_threshold)
    return {
        "metrics": {
            f"judge_{name}": judge_scores[name]
            for name in (*JUDGE_GATING_METRICS, "contrast")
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
) -> tuple[dict, bool]:
    """Judge metrics + thresholds report block, and its pass verdict."""
    thresholds = {"correctness": correctness_threshold, "refusal": refusal_threshold}
    missing = [name for name in JUDGE_GATING_METRICS if name not in judge_scores]
    if missing:
        raise ValueError(f"judge_scores must contain {JUDGE_GATING_METRICS}; missing {missing}")
    judge_block = {"thresholds": thresholds}
    for name in JUDGE_GATING_METRICS:
        judge_block[name] = judge_scores[name]
    # Contrast is optional on read: report it when present, never gate on it.
    if "contrast" in judge_scores:
        judge_block["contrast"] = judge_scores["contrast"]
    passed = all(judge_scores[name] >= thresholds[name] for name in JUDGE_GATING_METRICS)
    return judge_block, passed


def load_lm_eval_accuracy(results_path: str) -> float:
    """Mean MCQ accuracy across tasks from an lm-eval --results JSON file."""
    with open(results_path, encoding="utf-8") as handle:
        results = json.load(handle)
    accuracies = []
    for task_metrics in results.get("results", {}).values():
        for key in LM_EVAL_ACC_KEYS:
            if key in task_metrics:
                value = task_metrics[key]
                if value is None:
                    # Symmetry with the ragas null guard: name the metric
                    # instead of failing later at sum() with a TypeError.
                    raise ValueError(f"lm-eval metric {key} is null — no score was produced")
                accuracies.append(value)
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
        value = results[name]
        if value is None:
            raise ValueError(f"ragas metric {name} is null — no score was produced")
        scores[name] = float(value)
    if not scores:
        # Empty must be an error, not a silent {}: the in-cluster CLI has
        # no same-stage safety net, and the failure would otherwise first
        # surface two stages later at evals-gate as an MLflow-pointing
        # "no RAGAS scores" that hides the real cause (missing/renamed
        # keys in ragas.json).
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
        value = results[name]
        if value is None:
            raise ValueError(f"judge metric {name} is null — no score was produced")
        scores[name] = float(value)
    # Contrast is report-only: carry it through when present, ignore absence.
    if results.get("contrast") is not None:
        scores["contrast"] = float(results["contrast"])
    return scores
