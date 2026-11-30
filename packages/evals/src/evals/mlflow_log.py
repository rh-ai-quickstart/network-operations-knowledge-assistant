"""Log eval results to the RHOAI platform MLflow (write side of the seam).

The in-cluster eval job (chart/templates/eval-job.yaml, APPENG-7099) runs
the lm-eval and RAGAS legs against in-cluster endpoints, then feeds their
local result JSONs to this CLI so the gating metrics land as one finished
MLflow run — the input the promotion gate's experiment mode
(``evals-gate --experiment``) consumes.

    evals-mlflow-log \\
      --lm-eval eval-results/lm-eval-tuned/results.json \\
      --ragas eval-results/ragas.json \\
      --experiment noka-evals

Metric names mirror what the read side matches: ``<task>/<acc-key>`` per
lm-eval task and ``ragas/<metric>`` per RAGAS score. Auth is the same
platform-MLflow kubernetes-auth protocol as the reader — see
``evals.mlflow_results``.
"""

import argparse
import json
import sys

from evals.composite import LM_EVAL_ACC_KEYS, load_ragas_scores
from evals.mlflow_results import MlflowEvalsClient, MlflowResultsError


def gate_metrics_from_files(lm_eval_path: str, ragas_path: str) -> dict[str, float]:
    """Flatten lm-eval + RAGAS result JSONs into the gate's MLflow metrics.

    The inverse of ``gate_inputs_from_metrics``: each lm-eval task
    contributes ``<task>/<acc-key>`` (first key found, file-mode
    precedence), each RAGAS metric contributes ``ragas/<metric>`` — so a
    round trip through MLflow yields exactly the file-mode gate inputs.
    """
    with open(lm_eval_path, encoding="utf-8") as handle:
        results = json.load(handle)
    metrics: dict[str, float] = {}
    for task, task_metrics in results.get("results", {}).items():
        for key in LM_EVAL_ACC_KEYS:
            if key in task_metrics:
                metrics[f"{task}/{key}"] = float(task_metrics[key])
                break
        else:
            raise ValueError(f"no accuracy metric found in task results: {task_metrics}")
    if not metrics:
        raise ValueError("lm-eval results contain no tasks")
    metrics.update(
        {f"ragas/{name}": value for name, value in load_ragas_scores(ragas_path).items()}
    )
    return metrics


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lm-eval", required=True, help="lm-eval results JSON path (tuned leg)")
    parser.add_argument("--ragas", required=True, help="RAGAS scores JSON path")
    parser.add_argument("--experiment", required=True, help="platform-MLflow experiment name")
    parser.add_argument("--run-name", default=None, help="Optional MLflow run name")
    args = parser.parse_args(argv)

    metrics = gate_metrics_from_files(args.lm_eval, args.ragas)
    try:
        with MlflowEvalsClient.from_env() as client:
            run_id = client.log_finished_run(args.experiment, metrics, run_name=args.run_name)
    except (MlflowResultsError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    print(
        json.dumps({"experiment": args.experiment, "run_id": run_id, "metrics": metrics}, indent=2)
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
