"""Three-configuration comparison report: base / OSFT-tuned / tuned+RAG.

The POC (step-4 4.2) expects three evaluation jobs measuring the impact of
each stage before promotion: the base model, the OSFT-tuned model, and the
tuned model behind the RAG stack. The MCQ leg (lm-eval) runs against both
model endpoints; the RAGAS leg runs against the BFF (tuned model + RAG).

The report side-steps the promotion gate: the gate still decides on the
deployed configuration only (see evals.gate). This module adds the
stage-by-stage view the gate cannot express:

- ``osft`` impact: MCQ accuracy delta, tuned vs base (same benchmark, so
  the delta is directly comparable).
- ``rag`` impact: RAGAS quality of the deployed stack, plus the composite
  the promotion decision actually uses.
"""

from evals.composite import composite_score

CONFIG_BASE = "base"
CONFIG_TUNED = "tuned"
CONFIG_TUNED_RAG = "tuned_rag"


def comparison_report(
    base_accuracy: float, tuned_accuracy: float, ragas_scores: dict[str, float]
) -> dict:
    """Build the base / tuned / tuned+RAG comparison report.

    ``tuned_rag`` reuses the composite report (MCQ accuracy of the tuned
    model + RAGAS over the BFF) because that is exactly the deployed
    configuration the promotion gate scores.
    """
    deployed = composite_score(lm_eval_accuracy=tuned_accuracy, ragas_scores=ragas_scores)
    return {
        "configurations": {
            CONFIG_BASE: {"mcq_accuracy": base_accuracy},
            CONFIG_TUNED: {"mcq_accuracy": tuned_accuracy},
            CONFIG_TUNED_RAG: deployed,
        },
        "stage_impacts": {
            "osft": {"mcq_accuracy_delta": tuned_accuracy - base_accuracy},
            "rag": {
                "ragas_mean": deployed["metrics"]["ragas_mean"],
                "composite": deployed["composite"],
            },
        },
    }
