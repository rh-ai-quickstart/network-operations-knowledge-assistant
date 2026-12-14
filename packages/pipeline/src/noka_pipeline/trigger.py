"""Trigger a run of the compiled fine-tuning pipeline (APPENG-7105).

``make pipeline-run`` resolves the DSPA api-server Route and an oc token
and calls this module: it connects to the Data Science Pipelines API
(the DSPO-created ``ds-pipeline-<pipelines.name>`` Route), finds the
compiled pipeline, and submits a run. The lookup is by the pipeline's
constant display name (``PIPELINE_DISPLAY_NAME``); the chart value
``pipelines.pipelineName`` (read from chart/values.yaml, or
``--pipeline-name`` for ad-hoc use) supplies only the run-name prefix.
The run itself executes in the cluster under the DSPA's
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

from noka_pipeline.candidate_gate import GATE_DISPLAY_NAME, GATE_NAME
from noka_pipeline.compile import DEFAULT_VALUES, load_values, pipeline_name_from_values
from noka_pipeline.definition import PIPELINE_DISPLAY_NAME
from noka_pipeline.up_pipeline import Pipeline, PipelineVersion

BOOLEAN_PARAMETERS = {"evaluate_reused_dataset", "wait_for_teacher_release"}
INTEGER_PARAMETERS = {"epochs", "effective_batch_size"}


def trigger(
    host: str,
    token: str,
    namespace: str,
    params: dict,
    run_name: str,
    *,
    display_name: str = PIPELINE_DISPLAY_NAME,
    ca_file: str | None = None,
) -> dict:
    """Submit one run; returns the run's id and resource references."""
    gate = display_name == GATE_DISPLAY_NAME
    client = Client(host=host, existing_token=token, verify_ssl=True, ssl_ca_cert=ca_file)
    # get_pipeline_id filters on display name and, without namespace=,
    # searches only shared pipelines — the namespaced CR needs the namespace.
    pipeline_id = client.get_pipeline_id(display_name, namespace=namespace)
    if not pipeline_id:
        raise SystemExit(
            f"pipeline {display_name!r} not found in namespace"
            f" {namespace!r} on {host} — is the chart deployed with"
            " pipelines.enabled (chart/templates/pipeline.yaml applies the"
            " compiled PipelineVersion)?"
        )
    if gate:
        run_id = Pipeline(host, token, namespace, ca_file=ca_file).submit(
            run_name, PipelineVersion(pipeline_id), params, disable_native_mlflow=True
        )
        return {"run_id": run_id, "run_name": run_name}
    # No namespace on the create call: the DSPA backend rejects
    # Run.namespace (400 "unknown field"); the run executes in the
    # DSPA's own namespace regardless.
    run = client.run_pipeline(
        pipeline_id=pipeline_id,
        job_name=run_name,
        params=params or None,
    )
    return {"run_id": run.run_id, "run_name": run.display_name}


def parse_params(param_args: list[str]) -> dict:
    """--param epochs=5 --param learning-rate=1e-4 -> pipeline params.

    Keep the two boolean inputs and training integer parameters typed.
    """
    params: dict = {}
    for pair in param_args:
        key, separator, value = pair.partition("=")
        if not (key and separator):
            raise SystemExit(f"--param expects key=value, got {pair!r}")
        name = key.replace("-", "_")
        if name in BOOLEAN_PARAMETERS:
            if value.lower() not in ("true", "false"):
                raise SystemExit(f"--param {key} expects true or false")
            params[name] = value.lower() == "true"
        else:
            params[name] = int(value) if name in INTEGER_PARAMETERS and value.isdigit() else value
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
        help="run-name prefix (default: chart values"
        " pipelines.pipelineName, read from chart/values.yaml). The"
        " pipeline itself is looked up by its constant display name,"
        " regardless of this value.",
    )
    parser.add_argument("--leg", choices=("train", "gate"), default="train")
    parser.add_argument("--ca-file", help="CA bundle for the DSPA route")
    args = parser.parse_args(argv)

    default_name = (
        GATE_NAME
        if args.leg == "gate"
        else pipeline_name_from_values(load_values([DEFAULT_VALUES]))
    )
    pipeline_name = args.pipeline_name or default_name
    run_name = f"{pipeline_name}-{datetime.now(UTC):%Y%m%d-%H%M%S}"
    result = trigger(
        host=args.host,
        token=args.token,
        namespace=args.namespace,
        params=parse_params(args.param),
        run_name=run_name,
        ca_file=args.ca_file,
        **({"display_name": GATE_DISPLAY_NAME} if args.leg == "gate" else {}),
    )
    print(f"submitted run {result['run_name']} (id {result['run_id']})")
    print(f"pipeline UI: {args.host.rstrip('/')}/#/runs/details/{result['run_id']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
