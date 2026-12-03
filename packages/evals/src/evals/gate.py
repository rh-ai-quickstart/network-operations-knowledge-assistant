"""Promotion gate CLI: combine lm-eval + RAGAS + judge results, exit 1 below threshold.

Two input modes:

    evals-gate --lm-eval eval-results/lm-eval/results.json \
        --ragas eval-results/ragas.json [--judge eval-results/judge.json]
    evals-gate --experiment noka-evals [--run-name evals-<runId>]

The file mode reads the local JSON artifacts the custom harness wrote; the
experiment mode reads a finished run of a platform-MLflow experiment
(where RHOAI Evaluation Hub logs its scores) via MLFLOW_TRACKING_URI /
MLFLOW_WORKSPACE — the latest one, or the one tagged ``--run-name`` (the
in-cluster eval job passes the runId it just logged, so a concurrent run
in the experiment is never scored) — see ``evals.mlflow_results``.

The judge leg (APPENG-7122) adds two hard thresholds beside the 0.70
composite: judge correctness >= 0.75 and refusal >= 0.90. In file mode
``--judge`` is optional (a judge-less invocation keeps the old composite
gate for local use); in MLflow mode judge metrics are required — a run
without them predates the judge leg and must not gate as a pass — unless
EVAL_JUDGE_REQUIRED=false, which the eval Job sets when the judge leg is
disabled (chart value evals.job.judge.enabled=false) so its own runs gate
composite-only. Both thresholds are overridable via
EVAL_JUDGE_CORRECTNESS_THRESHOLD / EVAL_JUDGE_REFUSAL_THRESHOLD (e.g.
per-deployment .env HELM_SET overrides).

Judge-only runs (chart evals.job.mcq.enabled / ragas.enabled off — a
judge-leg smoke test) set EVAL_COMPOSITE_REQUIRED=false: the verdict is
the judge thresholds alone and the report carries no composite (and so
never promotes a checkpoint). In file mode the same gate is
``evals-gate --judge results.json`` without the composite files.
"""

import argparse
import json
import os
import sys

from evals.composite import (
    JUDGE_CORRECTNESS_THRESHOLD,
    JUDGE_REFUSAL_THRESHOLD,
    PASS_THRESHOLD,
    composite_score,
    judge_only_score,
    load_judge_scores,
    load_lm_eval_accuracy,
    load_ragas_scores,
)
from evals.mlflow_results import MlflowEvalsClient, MlflowResultsError, gate_inputs_from_metrics

CORRECTNESS_THRESHOLD_ENV = "EVAL_JUDGE_CORRECTNESS_THRESHOLD"
REFUSAL_THRESHOLD_ENV = "EVAL_JUDGE_REFUSAL_THRESHOLD"
JUDGE_REQUIRED_ENV = "EVAL_JUDGE_REQUIRED"
COMPOSITE_REQUIRED_ENV = "EVAL_COMPOSITE_REQUIRED"
COMPOSITE_THRESHOLD_ENV = "EVAL_COMPOSITE_THRESHOLD"
FALSY_ENV_VALUES = ("false", "0", "no")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group()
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
    parser.add_argument(
        "--judge",
        help="Judge results JSON path (file mode; optional — without it the "
        "gate falls back to the composite-only verdict)",
    )
    parser.add_argument("--output", default=None, help="Optional report JSON path")
    parser.add_argument(
        "--composite-threshold",
        type=float,
        default=os.environ.get(COMPOSITE_THRESHOLD_ENV, PASS_THRESHOLD),
        help="Minimum composite score (defaults to 0.70)",
    )
    args = parser.parse_args(argv)
    if not 0 <= args.composite_threshold <= 1:
        parser.error("--composite-threshold must be between 0 and 1")

    if args.experiment:
        if args.ragas:
            parser.error("--ragas applies to file mode only; not valid with --experiment")
        if args.judge:
            parser.error("--judge applies to file mode only; not valid with --experiment")
        # Same contract as evals-mlflow-log: an MLflow miss or transport
        # failure must print ERROR + exit 1, not a raw traceback — the
        # in-cluster job's log is the evidence the wait script points at.
        # OSError: from_env's CA-file handling raises FileNotFoundError
        # (missing file) or ssl.SSLError (empty/garbage contents) before
        # any request is made. ValueError: a non-UTF8 SA token file raises
        # UnicodeDecodeError at token load, and a non-numeric threshold
        # env raises here. evals-mlflow-log catches the same classes.
        try:
            accuracy, ragas_scores, judge_scores = _mlflow_inputs(args.experiment, args.run_name)
            correctness_threshold, refusal_threshold = _thresholds_from_env()
        except (MlflowResultsError, OSError, ValueError) as error:
            print(f"ERROR: {error}", file=sys.stderr)
            return 1
    else:
        if args.run_name:
            parser.error("--run-name applies to MLflow mode only; not valid with --lm-eval")
        if args.lm_eval and not args.ragas:
            parser.error("--lm-eval requires --ragas (the composite needs both legs)")
        if args.ragas and not args.lm_eval:
            parser.error("--ragas requires --lm-eval (the composite needs both legs)")
        if not (args.lm_eval or args.judge):
            parser.error(
                "file mode needs --lm-eval + --ragas (composite gate) and/or --judge "
                "(judge-only gate), or use --experiment"
            )
        # Same contract as MLflow mode above: a malformed results file must
        # print ERROR + exit 1, not end in a traceback. The loaders raise
        # named ValueErrors (as_finite_score, JSONDecodeError, shape guards);
        # a missing/unreadable file raises OSError (incl. the non-UTF8
        # UnicodeDecodeError arm of ValueError at json.load).
        try:
            correctness_threshold, refusal_threshold = _thresholds_from_env()
            accuracy = load_lm_eval_accuracy(args.lm_eval) if args.lm_eval else None
            ragas_scores = load_ragas_scores(args.ragas) if args.ragas else {}
            # File mode keeps --judge optional so a local composite-only check
            # stays possible; the in-cluster job always passes it.
            judge_scores = load_judge_scores(args.judge) if args.judge else None
        except (OSError, ValueError) as error:
            print(f"ERROR: {error}", file=sys.stderr)
            return 1

    thresholds_error = _thresholds_error(correctness_threshold, refusal_threshold)
    if thresholds_error:
        print(f"ERROR: {thresholds_error}", file=sys.stderr)
        return 1
    if accuracy is not None and ragas_scores:
        report = composite_score(
            lm_eval_accuracy=accuracy,
            ragas_scores=ragas_scores,
            judge_scores=judge_scores,
            correctness_threshold=correctness_threshold,
            refusal_threshold=refusal_threshold,
            composite_threshold=args.composite_threshold,
        )
    elif judge_scores is not None:
        # Judge-only verdict: the composite legs did not run (chart
        # evals.job.mcq/ragas disabled → the Job sets
        # EVAL_COMPOSITE_REQUIRED=false; file mode reaches here via
        # `evals-gate --judge ...` alone). Partial composite inputs
        # (one leg ran) are not a verdict — the composite needs both.
        report = judge_only_score(
            judge_scores,
            correctness_threshold=correctness_threshold,
            refusal_threshold=refusal_threshold,
        )
    else:
        # Fail-closed backstop: MLflow mode raises earlier when required
        # metrics are missing, and file mode's argparse guards land here
        # only with both required envs overridden false — a run that
        # gates on nothing must not pass by silence.
        print("ERROR: no gate inputs — no composite metrics and no judge metrics", file=sys.stderr)
        return 1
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


def _thresholds_from_env() -> tuple[float, float]:
    """Judge thresholds, env-overridable; invalid values error later, loud."""
    correctness = _env_float(CORRECTNESS_THRESHOLD_ENV, JUDGE_CORRECTNESS_THRESHOLD)
    refusal = _env_float(REFUSAL_THRESHOLD_ENV, JUDGE_REFUSAL_THRESHOLD)
    return correctness, refusal


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    try:
        return float(raw)
    except ValueError as error:
        raise ValueError(f"{name} must be a number, got {raw!r}") from error


def _thresholds_error(correctness_threshold: float, refusal_threshold: float) -> str | None:
    """Validate threshold range; returns an error message or None."""
    for name, value in (
        (CORRECTNESS_THRESHOLD_ENV, correctness_threshold),
        (REFUSAL_THRESHOLD_ENV, refusal_threshold),
    ):
        if not 0.0 <= value <= 1.0:
            return f"{name} must be between 0.0 and 1.0, got {value}"
    return None


def _mlflow_inputs(
    experiment: str, run_name: str | None
) -> tuple[float | None, dict[str, float], dict[str, float] | None]:
    with MlflowEvalsClient.from_env() as client:
        metrics = client.latest_run_metrics(experiment, run_name=run_name)
    return gate_inputs_from_metrics(
        metrics,
        require_judge=_judge_required(),
        require_composite=_composite_required(),
    )


def _judge_required() -> bool:
    """Whether MLflow-mode runs must carry judge metrics (default: yes).

    The eval Job sets EVAL_JUDGE_REQUIRED=false when its judge toggle is
    off, so its own composite-only runs gate instead of fail-closing.
    """
    return os.environ.get(JUDGE_REQUIRED_ENV, "").lower() not in FALSY_ENV_VALUES


def _composite_required() -> bool:
    """Whether MLflow-mode runs must carry composite-leg metrics (default: yes).

    The eval Job sets EVAL_COMPOSITE_REQUIRED=false when either composite
    leg is skipped (chart evals.job.mcq.enabled / ragas.enabled), so its
    own judge-only runs gate on the judge thresholds instead of
    fail-closing on the absent MCQ/RAGAS metrics.
    """
    return os.environ.get(COMPOSITE_REQUIRED_ENV, "").lower() not in FALSY_ENV_VALUES


if __name__ == "__main__":
    sys.exit(main())
