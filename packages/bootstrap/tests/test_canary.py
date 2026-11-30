"""Canary rollout plan tests (pure planning, no cluster)."""

import pytest
from bootstrap.canary import (
    CANARY_RAMP_STEPS,
    CanaryPlanError,
    CanaryStep,
    canary_rollout_plan,
    predictor_model_args,
    validate_canary_percent,
)

MODEL_SOURCE = "s3://noka-artifacts/models/openai/gpt-oss-20b/osft/osft-20261201-0900"
SERVED_NAME = "openai/gpt-oss-20b"
EXTRA_ARGS = ("--tool-call-parser", "openai", "--enable-auto-tool-choice")


def test_default_ramp_matches_the_poc_steps():
    assert CANARY_RAMP_STEPS == (10, 25, 50, 100)


def test_validate_canary_percent_accepts_ints_in_range():
    assert validate_canary_percent(0) == 0
    assert validate_canary_percent(25) == 25
    assert validate_canary_percent(100) == 100


def test_validate_canary_percent_rejects_out_of_range_and_non_ints():
    with pytest.raises(CanaryPlanError, match="within 0-100"):
        validate_canary_percent(101)
    with pytest.raises(CanaryPlanError, match="within 0-100"):
        validate_canary_percent(-1)
    with pytest.raises(CanaryPlanError, match="must be an int"):
        validate_canary_percent("25")
    # bool is an int subclass, but True is not a traffic percent.
    with pytest.raises(CanaryPlanError, match="must be an int"):
        validate_canary_percent(True)


def test_predictor_model_args_rebuilds_the_full_list():
    args = predictor_model_args(MODEL_SOURCE, SERVED_NAME, EXTRA_ARGS)

    assert args == [
        "--model",
        MODEL_SOURCE,
        "--served-model-name",
        SERVED_NAME,
        "--tool-call-parser",
        "openai",
        "--enable-auto-tool-choice",
    ]


def test_predictor_model_args_requires_source_and_name():
    with pytest.raises(CanaryPlanError, match="model source and served name"):
        predictor_model_args("", SERVED_NAME)
    with pytest.raises(CanaryPlanError, match="model source and served name"):
        predictor_model_args(MODEL_SOURCE, "")


def test_predictor_model_args_rejects_reserved_flags_in_extra_args():
    """vLLM's argparse is last-wins: an extra_args --model would silently
    override the validated model identity — the plan would record the new
    model while the predictor serves the old one. Both the split and the
    ``=`` form are refused."""
    with pytest.raises(CanaryPlanError, match="must not set --model"):
        predictor_model_args(MODEL_SOURCE, SERVED_NAME, ("--model", "s3://old/checkpoint"))

    with pytest.raises(CanaryPlanError, match="must not set --served-model-name"):
        predictor_model_args(MODEL_SOURCE, SERVED_NAME, ("--served-model-name=openai/old",))


def test_plan_rejects_extra_args_that_override_the_model_identity():
    with pytest.raises(CanaryPlanError, match="must not set --model"):
        canary_rollout_plan(MODEL_SOURCE, SERVED_NAME, ("--model", "s3://old/checkpoint"))


def test_plan_first_step_moves_the_predictor_and_sets_canary():
    plan = canary_rollout_plan(MODEL_SOURCE, SERVED_NAME, EXTRA_ARGS)

    assert plan[0] == CanaryStep(
        canary_percent=10,
        patch={
            "spec": {
                "canaryTrafficPercent": 10,
                "predictor": {
                    "model": {
                        "args": [
                            "--model",
                            MODEL_SOURCE,
                            "--served-model-name",
                            SERVED_NAME,
                            "--tool-call-parser",
                            "openai",
                            "--enable-auto-tool-choice",
                        ]
                    }
                },
            }
        },
    )


def test_plan_later_steps_only_raise_the_canary_percent():
    plan = canary_rollout_plan(MODEL_SOURCE, SERVED_NAME, EXTRA_ARGS)

    assert [step.canary_percent for step in plan] == [10, 25, 50, 100]
    for step in plan[1:]:
        assert step.patch == {"spec": {"canaryTrafficPercent": step.canary_percent}}


def test_plan_ends_at_full_traffic():
    plan = canary_rollout_plan(MODEL_SOURCE, SERVED_NAME, EXTRA_ARGS)

    assert plan[-1].canary_percent == 100
    assert plan[-1].patch == {"spec": {"canaryTrafficPercent": 100}}


def test_plan_rejects_a_ramp_that_does_not_retire_the_old_version():
    with pytest.raises(CanaryPlanError, match="must end at 100"):
        canary_rollout_plan(MODEL_SOURCE, SERVED_NAME, steps=(10, 25, 50))

    with pytest.raises(CanaryPlanError, match="must end at 100"):
        canary_rollout_plan(MODEL_SOURCE, SERVED_NAME, steps=())


def test_plan_rejects_invalid_step_percents():
    with pytest.raises(CanaryPlanError, match="within 0-100"):
        canary_rollout_plan(MODEL_SOURCE, SERVED_NAME, steps=(10, 150, 100))


def test_plan_rejects_a_ramp_that_cuts_canary_traffic_back():
    # Each percent is in range and the ramp ends at 100, but 25 after 100
    # would cut the canary traffic back mid-roll.
    with pytest.raises(CanaryPlanError, match="only raise the percent"):
        canary_rollout_plan(MODEL_SOURCE, SERVED_NAME, steps=(50, 100, 25, 100))

    with pytest.raises(CanaryPlanError, match="only raise the percent"):
        canary_rollout_plan(MODEL_SOURCE, SERVED_NAME, steps=(10, 10, 100))
