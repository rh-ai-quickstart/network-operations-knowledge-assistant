"""Promotion gate CLI: combine lm-eval + RAGAS results, exit 1 below threshold.

Two input modes:

    evals-gate --lm-eval eval-results/lm-eval/results.json --ragas eval-results/ragas.json
    evals-gate --experiment noka-evals [--run-name evals-<runId>]

The file mode reads the local JSON artifacts the custom harness wrote; the
experiment mode reads a finished run of a platform-MLflow experiment
(where RHOAI Evaluation Hub logs its scores) via MLFLOW_TRACKING_URI /
MLFLOW_WORKSPACE — the latest one, or the one tagged ``--run-name`` (the
in-cluster eval job passes the runId it just logged, so a concurrent run
in the experiment is never scored) — see ``evals.mlflow_results``.
"""

import argparse
import json
import sys

from evals.composite import composite_score, load_lm_eval_accuracy, load_ragas_scores
from evals.mlflow_results import MlflowEvalsClient, MlflowResultsError, gate_inputs_from_metrics


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument(
        "--lm-eval",
        help="lm-eval results JSON path (file mode; requires --ragas)",
    )
    inputs.add_argument(
        "--experiment",
        help="platform-MLflow experiment name (MLflow mode; latest finished run)",
    )
    parser.add_argument(
        "--run-name",
        default=None,
        help="MLflow mode only: gate on the finished run tagged with this "
        "run name (e.g. evals-<runId>) instead of the experiment's latest",
    )
    parser.add_argument(
        "--ragas", help="RAGAS scores JSON path (file mode; required with --lm-eval)"
    )
    parser.add_argument("--output", default=None, help="Optional report JSON path")
    args = parser.parse_args(argv)

    if args.experiment:
        if args.ragas:
            parser.error("--ragas applies to file mode only; not valid with --experiment")
        # Same contract as evals-mlflow-log: an MLflow miss or transport
        # failure must print ERROR + exit 1, not a raw traceback — the
        # in-cluster job's log is the evidence the wait script points at.
        # OSError: from_env's CA-file handling raises FileNotFoundError
        # (missing file) or ssl.SSLError (empty/garbage contents) before
        # any request is made. ValueError: a non-UTF8 SA token file raises
        # UnicodeDecodeError at token load. evals-mlflow-log catches the
        # same classes.
        try:
            accuracy, ragas_scores = _mlflow_inputs(args.experiment, args.run_name)
        except (MlflowResultsError, OSError, ValueError) as error:
            print(f"ERROR: {error}", file=sys.stderr)
            return 1
    else:
        if args.run_name:
            parser.error("--run-name applies to MLflow mode only; not valid with --lm-eval")
        if not args.ragas:
            parser.error("--lm-eval requires --ragas (or use --experiment)")
        accuracy = load_lm_eval_accuracy(args.lm_eval)
        ragas_scores = load_ragas_scores(args.ragas)

    report = composite_score(lm_eval_accuracy=accuracy, ragas_scores=ragas_scores)
    if args.experiment:
        source = f"{args.experiment}/{args.run_name}" if args.run_name else args.experiment
    else:
        source = "files"
    report.setdefault("source", source)
    print(json.dumps(report, indent=2))
    if args.output:
        # The in-cluster job passes --output (eval-job.yaml): an unwritable
        # report path must hit the same ERROR + exit-1 contract, not end
        # the job's log in a traceback after the verdict already printed.
        try:
            with open(args.output, "w", encoding="utf-8") as handle:
                json.dump(report, handle, indent=2)
        except OSError as error:
            print(f"ERROR: cannot write report to {args.output}: {error}", file=sys.stderr)
            return 1
    return 0 if report["passed"] else 1


def _mlflow_inputs(experiment: str, run_name: str | None) -> tuple[float, dict[str, float]]:
    with MlflowEvalsClient.from_env() as client:
        metrics = client.latest_run_metrics(experiment, run_name=run_name)
    return gate_inputs_from_metrics(metrics)


if __name__ == "__main__":
    sys.exit(main())
