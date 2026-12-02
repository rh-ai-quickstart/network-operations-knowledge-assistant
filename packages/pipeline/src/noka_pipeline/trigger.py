"""Trigger a run of the compiled fine-tuning pipeline (APPENG-7105).

``make pipeline-run`` resolves the DSPA api-server Route and an oc token
and calls this module: it connects to the Data Science Pipelines API
(the DSPO-created ``ds-pipeline-<pipelines.name>`` Route), finds the
compiled pipeline, and submits a run. The pipeline's name comes from the
same chart values the compile baked the manifest from
(``pipelines.pipelineName`` — read from chart/values.yaml here, so the
trigger and the manifest cannot disagree; ``--pipeline-name`` overrides
for ad-hoc use). The run itself executes in the cluster under the DSPA's
own service account (``pipeline-runner-<pipelines.name>``); this module
only submits and reports — progress is the OpenShift AI pipeline-run UI
and the run's pods.

The token needs pipeline RBAC in the target namespace (the DSPA runs
with apiServer.enableOauth, so every request is authorized against the
Kubernetes token).
"""

import argparse
import sys
from datetime import UTC, datetime

from kfp.client import Client

from noka_pipeline.compile import DEFAULT_VALUES, load_values, pipeline_name_from_values
from noka_pipeline.definition import PIPELINE_DISPLAY_NAME


def trigger(host: str, token: str, namespace: str, params: dict, run_name: str) -> dict:
    """Submit one run; returns the run's id and resource references."""
    client = Client(host=host, existing_token=token, verify_ssl=False)
    # get_pipeline_id filters on the pipeline's DISPLAY name (not the CR
    # name) and, without namespace=, only searches SHARED pipelines — the
    # chart's Pipeline CR is namespaced, so the namespace must be passed
    # or the lookup silently misses it.
    pipeline_id = client.get_pipeline_id(PIPELINE_DISPLAY_NAME, namespace=namespace)
    if not pipeline_id:
        raise SystemExit(
            f"pipeline {PIPELINE_DISPLAY_NAME!r} not found in namespace"
            f" {namespace!r} on {host} — is the chart deployed with"
            " pipelines.enabled (chart/templates/pipeline.yaml applies the"
            " compiled PipelineVersion)?"
        )
    # No namespace on the create call: the DSPA's KFP backend predates
    # Run.namespace (400 "unknown field"), and the run's execution
    # namespace is the DSPA's own regardless — the field only picks the
    # default experiment, which the shared Default serves fine.
    run = client.run_pipeline(
        pipeline_id=pipeline_id,
        job_name=run_name,
        params=params or None,
    )
    return {"run_id": run.run_id, "run_name": run.display_name}


def parse_params(param_args: list[str]) -> dict:
    """--param epochs=5 --param learning-rate=1e-4 -> pipeline params.

    Integers stay integers (the pipeline declares epochs and
    effective_batch_size as int); everything else passes as a string.
    """
    params: dict = {}
    for pair in param_args:
        key, separator, value = pair.partition("=")
        if not (key and separator):
            raise SystemExit(f"--param expects key=value, got {pair!r}")
        params[key.replace("-", "_")] = int(value) if value.isdigit() else value
    return params


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="noka-pipeline-trigger",
        description="Submit a run of the compiled fine-tuning pipeline",
    )
    parser.add_argument(
        "--host",
        required=True,
        help="DSPA api-server Route URL (https://ds-pipeline-<pipelines.name>-"
        "<namespace>.<cluster-domain>)",
    )
    parser.add_argument("--token", required=True, help="oc token with pipeline RBAC")
    parser.add_argument(
        "--namespace",
        required=True,
        help="namespace of the DSPA (runs land in its default experiment)",
    )
    parser.add_argument(
        "--param",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="pipeline parameter override (repeatable): epochs=5,"
        " effective-batch-size=16, learning-rate=5e-5, unfreeze-rank-ratio=0.3",
    )
    parser.add_argument(
        "--pipeline-name",
        default=None,
        help="run-name prefix and compiled pipeline name (default: chart"
        " values pipelines.pipelineName, read from chart/values.yaml — the"
        " same source the manifest was compiled from). The submission"
        " itself looks the pipeline up by its display name, which stays"
        " constant regardless of this value.",
    )
    args = parser.parse_args(argv)

    pipeline_name = args.pipeline_name or pipeline_name_from_values(load_values([DEFAULT_VALUES]))
    run_name = f"{pipeline_name}-{datetime.now(UTC):%Y%m%d-%H%M%S}"
    result = trigger(
        host=args.host,
        token=args.token,
        namespace=args.namespace,
        params=parse_params(args.param),
        run_name=run_name,
    )
    print(f"submitted run {result['run_name']} (id {result['run_id']})")
    print(f"pipeline UI: {args.host.rstrip('/')}/#/runs/details/{result['run_id']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
