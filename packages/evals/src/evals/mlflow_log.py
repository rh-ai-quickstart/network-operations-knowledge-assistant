"""Log eval results to the RHOAI platform MLflow (write side of the seam).

The in-cluster eval job (chart/templates/eval-job.yaml, APPENG-7099) runs
the lm-eval, RAGAS and judge legs against in-cluster endpoints, then feeds
their local result JSONs to this CLI so the gating metrics land as one
finished MLflow run — the input the promotion gate's experiment mode
(``evals-gate --experiment``) consumes.

    evals-mlflow-log \\
      --lm-eval eval-results/lm-eval-tuned/results.json \\
      --ragas eval-results/ragas.json \\
      --judge eval-results/judge.json \\
      --experiment noka-evals

Metric names mirror what the read side matches: ``<task>/<acc-key>`` per
lm-eval task, ``ragas/<metric>`` per RAGAS score, and ``judge/<metric>``
per judge score (correctness, refusal, contrast). Auth is the same
platform-MLflow kubernetes-auth protocol as the reader — see
``evals.mlflow_results``.
"""

import argparse
import json
import sys

from evals.composite import (
    LM_EVAL_ACC_KEYS,
    as_finite_score,
    load_judge_scores,
    load_ragas_scores,
)
from evals.mlflow_results import MlflowEvalsClient, MlflowResultsError

# lm-eval 0.4.x suffixes aggregation-only metrics with ",none" (e.g.
# "acc,none"); the comma is invalid in an MLflow metric name.
LM_EVAL_AGGREGATION_SUFFIX = ",none"


def gate_metrics_from_files(
    lm_eval_path: str | None,
    ragas_path: str | None,
    judge_path: str | None = None,
) -> dict[str, float]:
    """Flatten lm-eval + RAGAS + judge result JSONs into the gate's MLflow metrics.

    The inverse of ``gate_inputs_from_metrics``: each lm-eval task
    contributes ``<task>/<acc-key>`` (first key found, file-mode
    precedence), each RAGAS metric contributes ``ragas/<metric>``, each
    judge score contributes ``judge/<metric>`` — so a round trip through
    MLflow yields exactly the file-mode gate inputs.
    lm-eval's ``<key>,none`` aggregation suffix is stripped (MLflow metric
    names may not contain a comma — the server rejects log-batch requests
    carrying one); the read side matches the bare key after the last ``/``,
    so ``telecom_qa/acc`` still reads back.

    Each leg's file is optional (None = that leg did not run — the
    in-cluster job passes only the files of enabled legs, e.g. a
    judge-only run); at least one file is required.
    """
    if lm_eval_path is None and ragas_path is None and judge_path is None:
        raise ValueError("at least one results file is required (none of the eval legs ran?)")
    metrics: dict[str, float] = {}
    if lm_eval_path is not None:
        with open(lm_eval_path, encoding="utf-8") as handle:
            results = json.load(handle)
        if not isinstance(results, dict):
            # A non-object results JSON (e.g. a bare list) would otherwise die
            # in AttributeError — outside the CLI's ERROR + exit-1 contract.
            raise ValueError("lm-eval results JSON must be an object")
        task_results = results.get("results", {})
        if not isinstance(task_results, dict):
            raise ValueError("lm-eval results JSON 'results' value must be an object")
        for task, task_metrics in task_results.items():
            for key in LM_EVAL_ACC_KEYS:
                if key in task_metrics:
                    # as_finite_score names the task and key: a null or
                    # non-finite accuracy would otherwise surface as an
                    # opaque error the operator cannot act on, or worse,
                    # log a run that gates on corrupt data.
                    metrics[f"{task}/{key.removesuffix(LM_EVAL_AGGREGATION_SUFFIX)}"] = (
                        as_finite_score(task_metrics[key], f"lm-eval metric {task}/{key}")
                    )
                    break
            else:
                raise ValueError(f"no accuracy metric found in task results: {task_metrics}")
        if not metrics:
            raise ValueError("lm-eval results contain no tasks")
    if ragas_path is not None:
        metrics.update(
            {f"ragas/{name}": value for name, value in load_ragas_scores(ragas_path).items()}
        )
    if judge_path:
        metrics.update(
            {f"judge/{name}": value for name, value in load_judge_scores(judge_path).items()}
        )
    return metrics


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--lm-eval",
        default=None,
        help="lm-eval results JSON path (tuned leg; omit when the MCQ leg is disabled)",
    )
    parser.add_argument(
        "--ragas",
        default=None,
        help="RAGAS scores JSON path (omit when the RAGAS leg is disabled)",
    )
    parser.add_argument(
        "--judge",
        default=None,
        help="Judge results JSON path (judge leg; the in-cluster job always passes it)",
    )
    parser.add_argument("--experiment", required=True, help="platform-MLflow experiment name")
    parser.add_argument("--run-name", default=None, help="Optional MLflow run name")
    args = parser.parse_args(argv)

    try:
        metrics = gate_metrics_from_files(args.lm_eval, args.ragas, args.judge)
        with MlflowEvalsClient.from_env() as client:
            run_id = client.log_finished_run(args.experiment, metrics, run_name=args.run_name)
    # json.JSONDecodeError is a ValueError; missing/unreadable files are
    # OSError; TypeError covers any non-numeric metric value the null
    # guards don't shape — the job's most likely failure mode (a
    # truncated or malformed results JSON) must hit the ERROR + exit-1
    # contract, not a raw traceback.
    except (MlflowResultsError, ValueError, TypeError, OSError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    print(
        json.dumps({"experiment": args.experiment, "run_id": run_id, "metrics": metrics}, indent=2)
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
