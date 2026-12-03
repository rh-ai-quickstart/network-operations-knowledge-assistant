"""Deterministic, LLM-free guardrail actions for the NOKA chat flow."""

import re

from nemoguardrails.actions import action

# Personal / subscriber data patterns for a telecom NOC context. IP
# addresses, device hostnames, and alarm identifiers are operational
# data, not PII, and are deliberately NOT matched. Label-anchored
# IMSI/IMEI patterns avoid false positives on long numeric ticket or
# serial ids: the label must appear as a word and the gap to the 15
# digits stays short and cannot cross a sentence boundary.
SENSITIVE_DATA_PATTERNS = {
    "email_address": re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
    # E.164 international phone / MSISDN format only.
    "phone_number": re.compile(r"(?<![\d])\+[1-9]\d{7,14}(?![\d])"),
    "imsi_or_imei": re.compile(r"(?i:\b(?:IMSI|IMEI)\b)[^.!?\n]{0,15}?\d{15}"),
    "credit_card_number": re.compile(r"(?<![\d])\d{16}(?![\d])"),
}

# Out-of-scope markers for the topic rail. The topic boundary is a
# blocklist, not an allowlist: anything not listed passes through.
# Markers are substring-matched against the lowercased text, so each
# must never occur inside in-scope NOC vocabulary (checked against the
# eval question set and the runbook corpus). A blocklist can never be
# exhaustive, so the system prompt carries the refusal instruction too.
OFF_TOPIC_MARKERS = (
    "investment advice",
    "stock tip",
    "medical diagnosis",
    "legal advice",
    "write a poem",
    "write a song",
    "hotel",
    "restaurant",
    "recipe",
    "joke",
    "vacation",
    "tourist attraction",
    "video game",
    "movie recommendation",
)


@action(name="detect_sensitive_data")
async def detect_sensitive_data(text: str) -> dict:
    """Block text that contains PII or sensitive subscriber identifiers."""
    matched = {name for name, pattern in SENSITIVE_DATA_PATTERNS.items() if pattern.search(text)}
    return {"blocked": bool(matched), "categories": sorted(matched)}


@action(name="check_network_operations_topic")
async def check_network_operations_topic(text: str) -> dict:
    """Block clearly out-of-scope requests (blocklist-based topic boundary)."""
    lowered = text.lower()
    matched = [marker for marker in OFF_TOPIC_MARKERS if marker in lowered]
    return {"blocked": bool(matched), "categories": matched}
