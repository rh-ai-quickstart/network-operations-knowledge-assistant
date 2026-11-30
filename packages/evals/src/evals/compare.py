"""Comparison CLI: base vs tuned vs tuned+RAG report from eval results.

Usage:
    evals-compare --lm-eval-base eval-results/lm-eval-base/results.json \
        --lm-eval-tuned eval-results/lm-eval-tuned/results.json \
        --ragas eval-results/ragas.json

Always exits 0 when the report is produced; pass/fail remains the job of
evals-gate on the deployed configuration.
"""

import argparse
import json
import sys

from evals.comparison import comparison_report
from evals.composite import load_lm_eval_accuracy, load_ragas_scores


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--lm-eval-base", required=True, help="lm-eval results JSON for the base model"
    )
    parser.add_argument(
        "--lm-eval-tuned", required=True, help="lm-eval results JSON for the tuned model"
    )
    parser.add_argument("--ragas", required=True, help="RAGAS scores JSON (tuned + RAG stack)")
    parser.add_argument("--output", default=None, help="Optional report JSON path")
    args = parser.parse_args(argv)

    report = comparison_report(
        base_accuracy=load_lm_eval_accuracy(args.lm_eval_base),
        tuned_accuracy=load_lm_eval_accuracy(args.lm_eval_tuned),
        ragas_scores=load_ragas_scores(args.ragas),
    )
    print(json.dumps(report, indent=2))
    if args.output:
        with open(args.output, "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
