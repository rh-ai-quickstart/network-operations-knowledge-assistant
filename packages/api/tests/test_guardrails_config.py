"""Consistency tests for the chart-shipped guardrails rails wiring.

A typo in a flow name (config.yaml), a ``define subflow`` name (rails.co),
or an ``@action(name=...)`` (actions.py) makes nemoguardrails silently
skip the rail — every check returns "passed" with no error anywhere.
These tests pin the cross-references between the three files deployed via
the guardrails-config ConfigMap, using the same files the server loads.
"""

import re
from pathlib import Path

import yaml

GUARDRAILS_DIR = Path(__file__).resolve().parents[3] / "chart" / "files" / "guardrails"
CONFIG_PATH = GUARDRAILS_DIR / "config.yaml"
RAILS_PATH = GUARDRAILS_DIR / "rails.co"
ACTIONS_PATH = GUARDRAILS_DIR / "actions.py"

SUBFLOW_PATTERN = re.compile(r"^define subflow (\w+)", re.MULTILINE)
EXECUTE_PATTERN = re.compile(r"execute (\w+)\(")
ACTION_NAME_PATTERN = re.compile(r'@action\(name="([^"]+)"\)')


def _input_flows() -> list[str]:
    config = yaml.safe_load(CONFIG_PATH.read_text())
    return config["rails"]["input"]["flows"]


def _subflow_names() -> set[str]:
    return set(SUBFLOW_PATTERN.findall(RAILS_PATH.read_text()))


def _execute_names() -> set[str]:
    return set(EXECUTE_PATTERN.findall(RAILS_PATH.read_text()))


def _action_names() -> set[str]:
    return set(ACTION_NAME_PATTERN.findall(ACTIONS_PATH.read_text()))


def test_config_input_flows_match_rails_subflows():
    # Every configured input flow must resolve to a defined subflow —
    # otherwise the rail is silently skipped and checks always pass.
    flows = _input_flows()
    assert flows, "config.yaml wires no input flows"
    missing = set(flows) - _subflow_names()
    assert not missing, f"input flows without a 'define subflow' in rails.co: {sorted(missing)}"


def test_rails_subflows_are_all_wired_in_config():
    # And conversely: a subflow nothing references is dead rail code.
    unwired = _subflow_names() - set(_input_flows())
    assert not unwired, f"subflows never referenced by config.yaml: {sorted(unwired)}"


def test_execute_references_match_action_names():
    # Every `execute <name>` in rails.co needs an @action(name="<name>")
    # in actions.py, or the execution fails / silently no-ops at runtime.
    missing = _execute_names() - _action_names()
    assert not missing, f"execute references without an action: {sorted(missing)}"


def test_actions_are_all_executed_by_rails():
    # Conversely: an action nothing executes is dead code in the image.
    unused = _action_names() - _execute_names()
    assert not unused, f"actions never executed by rails.co: {sorted(unused)}"


def test_main_model_matches_bff_check_model_default():
    # The config's main model is rewritten at render time from
    # serving.modelId's short name (chart/templates/guardrails.yaml),
    # keyed on this literal; the BFF's packaged default check model
    # (packages/api config.py) must name the same model so the two
    # defaults cannot drift apart.
    from noka_bff.config import DEFAULT_GUARDRAILS_CHECK_MODEL

    config = yaml.safe_load(CONFIG_PATH.read_text())
    main_model = config["models"][0]["model"]
    assert main_model == DEFAULT_GUARDRAILS_CHECK_MODEL, (
        f"chart/files/guardrails/config.yaml main model {main_model!r} != BFF "
        f"DEFAULT_GUARDRAILS_CHECK_MODEL {DEFAULT_GUARDRAILS_CHECK_MODEL!r} — "
        "update both (the chart's render-time substitution keys on this literal)"
    )
