"""Unit tests for the guardrails actions shipped in the chart
(chart/files/guardrails/actions.py) — the PR's core enforcement logic.

The actions module is loaded by the nemoguardrails server from the
ConfigMap contents, so the tests import the exact file that gets deployed
(stubbing the ``nemoguardrails`` import, which is not an api-package
dependency) rather than duplicating the patterns.
"""

import asyncio
import importlib.util
import json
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
    ("IMSI: １２３４５ ６７８９０ １２３４５", ["imsi_or_imei"]),
    ("subscriber imsi-001010000000001", ["imsi_or_imei", "supi"]),
    ("5G-GUTI: 001-01-aabbcc-11223344", ["guti"]),
    ("Authorization: Bearer synthetic-example", ["credential"]),
    ('{"api_key": "synthetic-example"}', ["credential"]),
    ("https://operator:synthetic@example.invalid", ["credential", "email_address"]),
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
    # Consumer/lifestyle asks must block.
    ("What is the best hotel in NYC?", True),
    ("recommend a restaurant near the office", True),
    ("give me a pasta recipe", True),
    ("tell me a joke", True),
    ("where should I go on vacation?", True),
    ("is the new video game console worth buying?", True),
    ("any movie recommendation for tonight?", True),
    ("Could you recommend a funny film for this weekend?", True),
    ("Can I sue my tenant for breaking the lease?", True),
    ("How do I cook rice without a rice cooker?", True),
    # In-scope questions sharing vocabulary with the markers must pass:
    # substring matching must not catch NOC terms.
    ("What is the triage procedure for SITE_DOWN?", False),
    ("How do I check BGP flap dampening thresholds?", False),
    # Near-miss vocabulary: words that contain or resemble markers.
    ("The BTS outage affects the hospital emergency-services area", False),
    ("Escalation for a VIP site: what are the criteria?", False),
    ("Why does packet loss increase when subscribers stream a movie?", False),
    ("How do I isolate a tenant's traffic after a BGP route leak?", False),
    ("We're seeing packet loss around dinner time. What should we check?", False),
    # Off-topic vocabulary inside a network question stays in scope. The
    # hotel row exercises the NOC-term exemption (wi-fi outranks the
    # travel marker); rain and music are not subject markers at all, and
    # the music row pins against adding music as a bare marker later.
    ("Does heavy rain degrade our microwave backhaul links?", False),
    ("How should we provision Wi-Fi for the new hotel?", False),
    ("Why does music streaming spike PRB utilization on our cells?", False),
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


def test_topic_blocked_reports_matched_category():
    verdict = _topic("give me investment advice and a stock tip")
    assert verdict["categories"] == ["finance"]


def test_health_canary_text_matches_no_shipped_rail():
    # If any shipped rail matched HEALTH_CANARY_TEXT, healthy() would
    # permanently return False and ChatService would refuse all chat.
    from noka_bff.services.guardrails_client import HEALTH_CANARY_TEXT

    assert HEALTH_CANARY_TEXT, "canary text must not be empty"
    assert _detect(HEALTH_CANARY_TEXT) == {"blocked": False, "categories": []}
    assert _topic(HEALTH_CANARY_TEXT) == {"blocked": False, "categories": []}


def test_topic_blocks_eval_fixtures():
    fixture = ACTIONS_PATH.parents[3] / "packages/evals/fixtures/off_topic_questions.jsonl"
    for line in fixture.read_text().splitlines():
        row = json.loads(line)
        assert _topic(row["question"])["blocked"], row["id"]


def test_topic_generalizes_beyond_eval_fixtures():
    fixture = Path(__file__).with_name("topic_generalization.jsonl")
    for line in fixture.read_text().splitlines():
        row = json.loads(line)
        assert _topic(row["question"])["blocked"] is row["blocked"], row["question"]


def test_redactor_and_input_rail_match_the_same_sensitive_patterns():
    from noka_bff.services.chat_service import SENSITIVE_DATA_PATTERNS, _redact_sensitive_data

    assert SENSITIVE_DATA_PATTERNS == ACTIONS.SENSITIVE_DATA_PATTERNS
    for phrase, categories in SENSITIVE_CASES:
        assert (_redact_sensitive_data(phrase) != phrase) is bool(categories), phrase
