"""Canary rollout plan for promoting a new model version (GAP-05).

POC step-5 5.4 expects a new model version to reach the serving layer
through a canary ramp (``canaryTrafficPercent`` 10/25/50/100) instead of a
hard cutover, so a regression is visible on a slice of the traffic before
it replaces the previous version. On the GPU path the serving layer is a
KServe ``InferenceService``: changing the predictor spec while
``spec.canaryTrafficPercent`` is set keeps the previous predictor revision
serving the remaining traffic, and 100 retires it.

This module is the planning half of that promotion — the sequence of
strategic-merge patches the ramp applies, one per step:

- the first step points the predictor at the new model version (the S3
  source of a checkpoint staged by ``checkpoint_sync.sync_checkpoint``)
  and sets the initial canary percent;
- the later steps only raise ``spec.canaryTrafficPercent``.

Applying the patches against a live cluster (and the ramp's verification
between steps) is deliberately out of scope here, mirroring the other
deferred in-cluster pieces (GAP-11/14): the plan is what the notebook
flow, a CI promotion job, or an operator applies.

Caveat, recorded as remaining work: KServe implements canary traffic
splitting through Knative revision routing, i.e. in Serverless deployment
mode. The chart's ``llm-service`` subchart deploys the InferenceService
in RawDeployment mode (``rawDeploymentMode: true``), where a predictor
update rolls the Deployment in place and ``canaryTrafficPercent`` has no
splitting effect. Switching the GPU path to Serverless mode (Knative
serving + mesh on the cluster) is the cluster-side prerequisite for this
plan to take effect; until then the plan is validated by rendering, not
by live traffic.
"""

from dataclasses import dataclass

# POC step-5 5.4: the canary ramp a new model version walks — 10% of the
# traffic first, raised through 25/50, and 100 retiring the old version.
CANARY_RAMP_STEPS: tuple[int, ...] = (10, 25, 50, 100)

FULL_TRAFFIC_PERCENT = 100

# Flags predictor_model_args builds itself from new_model_source /
# served_model_name. vLLM's argparse is last-wins (the chart relies on
# this), so a copy in extra_args would silently override the validated
# model identity — the plan would record one model and serve another.
RESERVED_MODEL_ARGS = frozenset({"--model", "--served-model-name"})


class CanaryPlanError(Exception):
    """Canary plan rejected (invalid canary percent or model source)."""


@dataclass(frozen=True)
class CanaryStep:
    """One ramp step: the canary percent and the patch that sets it."""

    canary_percent: int
    patch: dict


def validate_canary_percent(percent: int) -> int:
    """Return ``percent`` as an int in [0, 100], refusing anything else.

    bool is rejected explicitly (it is an int subclass, and ``True`` is
    not a traffic percent).
    """
    if isinstance(percent, bool) or not isinstance(percent, int):
        raise CanaryPlanError(f"canary percent must be an int, got {percent!r}")
    if not 0 <= percent <= FULL_TRAFFIC_PERCENT:
        raise CanaryPlanError(f"canary percent must be within 0-100, got {percent}")
    return percent


def predictor_model_args(
    new_model_source: str, served_model_name: str, extra_args: tuple[str, ...] = ()
) -> list[str]:
    """Complete vLLM predictor args serving ``new_model_source``.

    The strategic-merge patches below replace the args list wholesale
    (Helm/Kubernetes merge patches do not merge lists), so the caller
    must rebuild the full list here: model, served name, and **every**
    flag the chart's predictor sets, passed in ``extra_args`` — currently
    (``chart/values-gpu.yaml``, llm-service predictor args — the GPU overlay
    is the serving contract the canary patches must reproduce):

    - ``--tool-call-parser openai --enable-auto-tool-choice``
    - ``--max-model-len 32768`` (OGX maxTokens budget needs the 32k
      context; vLLM's 8k default truncates inflated RAG prompts)
    - ``--gpu-memory-utilization 0.9``
    - ``--download-dir /model-cache`` (persistent model-cache PVC)

    A patch that omits a chart flag silently drops it: the canary would
    serve with vLLM defaults instead of the chart's serving contract.

    ``extra_args`` must not carry ``--model`` or ``--served-model-name``
    (in either the split or the ``=`` form): vLLM's argparse is
    last-wins, so a copy there would silently override the model
    identity this function validated — the plan would record the new
    model while the predictor serves the old one. That is refused.
    """
    if not new_model_source or not served_model_name:
        raise CanaryPlanError(
            f"canary plan needs a model source and served name, got {new_model_source!r} / "
            f"{served_model_name!r}"
        )
    for arg in extra_args:
        flag = arg.split("=", 1)[0]
        if flag in RESERVED_MODEL_ARGS:
            raise CanaryPlanError(
                f"extra_args must not set {flag}; it is built from new_model_source / "
                f"served_model_name (got {arg!r})"
            )
    return ["--model", new_model_source, "--served-model-name", served_model_name, *extra_args]


def canary_rollout_plan(
    new_model_source: str,
    served_model_name: str,
    extra_args: tuple[str, ...] = (),
    steps: tuple[int, ...] = CANARY_RAMP_STEPS,
) -> list[CanaryStep]:
    """The canary ramp for a new model version, as InferenceService patches.

    Each step's patch is a strategic-merge patch for the KServe
    ``InferenceService`` serving ``served_model_name``: the first step
    moves the predictor onto ``new_model_source`` with the initial canary
    percent, the rest only raise ``spec.canaryTrafficPercent`` (KServe
    applies the percent to the latest revision). The final step is 100 —
    full traffic on the new version, previous revision retired.

    Steps must be strictly increasing — a ramp that cuts the canary
    traffic back mid-roll is rejected.
    """
    percents = [validate_canary_percent(percent) for percent in steps]
    if any(later <= earlier for earlier, later in zip(percents, percents[1:], strict=False)):
        raise CanaryPlanError(f"canary ramp steps must only raise the percent, got {steps}")
    if not percents or percents[-1] != FULL_TRAFFIC_PERCENT:
        raise CanaryPlanError(f"canary ramp must end at 100, got steps {steps}")

    args = predictor_model_args(new_model_source, served_model_name, extra_args)
    plan: list[CanaryStep] = []
    for index, percent in enumerate(percents):
        spec: dict = {"canaryTrafficPercent": percent}
        if index == 0:
            spec["predictor"] = {"model": {"args": args}}
        plan.append(CanaryStep(canary_percent=percent, patch={"spec": spec}))
    return plan
