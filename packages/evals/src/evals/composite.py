"""Composite promotion gate.

Combines the lm-eval telecom MCQ accuracy with RAGAS RAG metrics into a
single composite score; >= 0.70 gates MLflow model-registry promotion. Per-metric
breakdowns (accuracy, completeness, relevance) are reported but only the
composite is gating (per the PRD).
"""

import json

PASS_THRESHOLD = 0.70
ACCURACY_WEIGHT = 0.5
RAG_WEIGHT = 0.5

RAGAS_METRICS = ("faithfulness", "answer_relevancy", "context_precision", "context_recall")

LM_EVAL_ACC_KEYS = ("acc,none", "acc")


def composite_score(lm_eval_accuracy: float, ragas_scores: dict[str, float]) -> dict:
    """Compute the composite score and its breakdown."""
    known_ragas = {name: ragas_scores[name] for name in RAGAS_METRICS if name in ragas_scores}
    if not known_ragas:
        raise ValueError(f"ragas_scores must contain at least one of {RAGAS_METRICS}")
    ragas_mean = sum(known_ragas.values()) / len(known_ragas)
    composite = ACCURACY_WEIGHT * lm_eval_accuracy + RAG_WEIGHT * ragas_mean
    return {
        "metrics": {
            "mcq_accuracy": lm_eval_accuracy,
            **known_ragas,
            "ragas_mean": ragas_mean,
        },
        "composite": composite,
        "threshold": PASS_THRESHOLD,
        "passed": composite >= PASS_THRESHOLD,
    }


def load_lm_eval_accuracy(results_path: str) -> float:
    """Mean MCQ accuracy across tasks from an lm-eval --results JSON file."""
    with open(results_path, encoding="utf-8") as handle:
        results = json.load(handle)
    accuracies = []
    for task_metrics in results.get("results", {}).values():
        for key in LM_EVAL_ACC_KEYS:
            if key in task_metrics:
                accuracies.append(task_metrics[key])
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
    scores: dict[str, float] = {}
    for name in RAGAS_METRICS:
        if name not in results:
            continue
        value = results[name]
        if value is None:
            raise ValueError(f"ragas metric {name} is null — no score was produced")
        scores[name] = float(value)
    return scores
