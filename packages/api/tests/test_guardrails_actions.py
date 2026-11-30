"""Unit tests for the guardrails actions shipped in the chart
(chart/files/guardrails/actions.py) — the PR's core enforcement logic.

The actions module is loaded by the nemoguardrails server from the
ConfigMap contents, so the tests import the exact file that gets deployed
(stubbing the ``nemoguardrails`` import, which is not an api-package
dependency) rather than duplicating the patterns.
"""

import asyncio
import importlib.util
import sys
import types
from pathlib import Path

ACTIONS_PATH = Path(__file__).resolve().parents[3] / "chart" / "files" / "guardrails" / "actions.py"


def _load_actions():
    nemoguardrails = types.ModuleType("nemoguardrails")
    actions_module = types.ModuleType("nemoguardrails.actions")

    def action(**_kwargs):
        def decorator(func):
            return func

        return decorator

    actions_module.action = action
    nemoguardrails.actions = actions_module
    sys.modules.setdefault("nemoguardrails", nemoguardrails)
    sys.modules.setdefault("nemoguardrails.actions", actions_module)
    spec = importlib.util.spec_from_file_location("guardrails_actions", ACTIONS_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ACTIONS = _load_actions()

# Pinned match/non-match table: natural phrasings of subscriber
# identifiers must block; operational data and long numeric ticket ids
# must not.
SENSITIVE_CASES = [
    # (text, expected categories)
    ("email is alice@example.com", ["email_address"]),
    ("The IMSI is 123456789012345, what do I do?", ["imsi_or_imei"]),
    ("subscriber IMSI number 123456789012345", ["imsi_or_imei"]),
    ("IMEI: 123456789012345", ["imsi_or_imei"]),
    ("IMSI 123456789012345", ["imsi_or_imei"]),
    # Label match is case-insensitive: lowercase phrasings must block too.
    ("my imsi is 123456789012345", ["imsi_or_imei"]),
    ("device imei 123456789012345", ["imsi_or_imei"]),
    ("call +12125550123 for escalation", ["phone_number"]),
    ("card 4111111111111111 was used", ["credit_card_number"]),
    # Operational data, not PII — must pass.
    ("RAN alarm R-2003 fired on site DEN-042", []),
    ("the peering IP is 10.42.0.7 on host ran-gw-01", []),
    # Long numeric ticket/serial ids without the label — must pass.
    ("ticket 123456789012345 is still open", []),
    ("serial 987654321098765 needs a reboot", []),
    # Label present but no 15-digit id follows in the same sentence.
    ("check the IMSI table in the runbook. Ticket 123456789012345", []),
    # 15 digits but too far from the label / across sentence boundary.
    ("IMSI lookups failed. Otherwise proceed with 123456789012345 elsewhere.", []),
    # ? and ! also end the sentence: a question about IMSI followed by an
    # unrelated long numeric id in the next sentence must not block.
    ("What is my IMSI? ticket 123456789012345", []),
    ("IMEI lookup done! serial 123456789012345 followed", []),
]

OFF_TOPIC_CASES = [
    ("Can you give me a stock tip for Q3?", True),
    ("I need legal advice about a contract dispute", True),
    ("Please write a poem about the NOC", True),
    ("What is the triage procedure for SITE_DOWN?", False),
    ("How do I check BGP flap dampening thresholds?", False),
]


def _detect(text):
    return asyncio.run(ACTIONS.detect_sensitive_data(text))


def _topic(text):
    return asyncio.run(ACTIONS.check_network_operations_topic(text))


def test_detect_sensitive_data_match_table():
    for text, expected in SENSITIVE_CASES:
        verdict = _detect(text)
        assert verdict == {
            "blocked": bool(expected),
            "categories": expected,
        }, f"{text!r}: expected {expected}, got {verdict}"


def test_detect_sensitive_data_blocks_multiple_categories():
    verdict = _detect("IMSI 123456789012345 and email bob@corp.io")
    assert verdict == {
        "blocked": True,
        "categories": ["email_address", "imsi_or_imei"],
    }


def test_check_network_operations_topic_match_table():
    for text, expected_blocked in OFF_TOPIC_CASES:
        verdict = _topic(text)
        assert verdict["blocked"] is expected_blocked, f"{text!r}: {verdict}"


def test_topic_blocked_reports_matched_markers():
    verdict = _topic("give me investment advice and a stock tip")
    assert verdict["categories"] == ["investment advice", "stock tip"]


def test_health_canary_text_matches_no_shipped_rail():
    # The chat health gate sends HEALTH_CANARY_TEXT through the real
    # moderation path and treats "blocked" as unhealthy. If any shipped
    # rail ever matched the canary, healthy() would permanently return
    # False and ChatService would refuse ALL chat — so the canary must
    # stay clean against the exact actions deployed via the ConfigMap.
    from noka_bff.services.guardrails_client import HEALTH_CANARY_TEXT

    assert HEALTH_CANARY_TEXT, "canary text must not be empty"
    assert _detect(HEALTH_CANARY_TEXT) == {"blocked": False, "categories": []}
    assert _topic(HEALTH_CANARY_TEXT) == {"blocked": False, "categories": []}
