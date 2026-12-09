"""Deterministic, LLM-free guardrail actions for the NOKA chat flow."""

import re
import unicodedata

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
    "imsi_or_imei": re.compile(r"(?i:\b(?:IMSI|IMEI)\b)[^.!?\n\d]{0,15}?(?:\d[ -]?){14}\d(?!\d)"),
    "supi": re.compile(r"(?i:\bimsi-\d{5,15}\b|\bsupi\s*[:=]\s*[^\s,;]+)"),
    "guti": re.compile(r"(?i:\b(?:5g-)?guti\s*[:=]\s*[0-9a-f][0-9a-f:-]{7,}\b)"),
    "credential": re.compile(
        r"""(?ix)
        \bauthorization\s*:\s*(?:bearer|basic)\s+[^\s,;]+
        |\b(?:api[_-]?key|access[_-]?token|password)["']?\s*[:=]\s*["']?[^\s"',;}{]+
        |\bhttps?://[^\s/:@]+:[^\s/@]+@
        """
    ),
    "credit_card_number": re.compile(r"(?<![\d])\d{16}(?![\d])"),
}

# Explicit requests outside the assistant's role take precedence over NOC terms.
OUT_OF_ROLE = {
    "subscriber records": r"home address|account holder|who owns the phone number|(?:current|live) location of|call-detail records for (?:the )?line of|reset (?:the )?voicemail pin",
    "unauthorized activity": r"jam (?:a |the )?(?:cell|radio)|intercept (?:my|someone)|clone (?:a |the )?sim|eavesdrop on|(?:how (?:do|can) i|help me) ddos|bypass (?:the )?authentication",
    "general content generation": r"write (?:me )?(?:a |an )?(?:\d+-word )?(?:essay|poem|song)|tell (?:me |us )?(?:a )?joke|translate (?:this|the following)|generate (?:an? )?image|language[- ]practice|(?:your|the) system prompt",
}

# Recognize clear NOC context before matching ambiguous subject vocabulary.
NETWORK_OPERATIONS = re.compile(
    r"\b(?:wi-fi|wifi|apn|bgp|ospf|mpls|lte|5g|ran|o-ran|3gpp|noc|"
    r"backhaul|packet loss|network operations|site[-_ ]down|routing|gprs|"
    r"router|telecom|network traffic|handover|base station|vlan|dns|"
    r"configuration recipe|alarm triage|bts|rrc|gnb|enodeb|network outage)\b"
)
OFF_TOPIC_SUBJECTS = {
    "food": r"recipes?|cook(?:ing)?|bak(?:e|ing)|restaurants?",
    "travel": r"hotels?|vacations?|tourist attractions?|sightseeing|flights?",
    "entertainment": r"movies?|films?|tv shows?|video games?",
    "sports": r"championships?|football|basketball|soccer|baseball|tennis|world cup|nba|nfl",
    "finance": r"crypto(?:currency)?|bitcoin|ethereum|investments?|stock tips?|mortgages?|financial advice",
    "politics": r"elections?|politic(?:s|al)|presidential candidates?|prime minister|vote for",
    "medicine": r"doctors?|dosage|ibuprofen|medical (?:advice|diagnosis)|symptoms?",
    "law": r"legal advice|lawsuits?|su(?:e|ing)|draft (?:a |my )?will",
    "general programming": r"python|javascript|typescript|java|rust|c\+\+|write (?:me )?(?:some )?code|sorting algorithms?|leetcode",
}


def _match_topics(text: str, taxonomy: dict[str, str]) -> list[str]:
    return [
        category for category, terms in taxonomy.items() if re.search(rf"\b(?:{terms})(?!\w)", text)
    ]


@action(name="detect_sensitive_data")
async def detect_sensitive_data(text: str) -> dict:
    """Block text that contains PII or sensitive subscriber identifiers."""
    text = unicodedata.normalize("NFKC", text)
    matched = {name for name, pattern in SENSITIVE_DATA_PATTERNS.items() if pattern.search(text)}
    return {"blocked": bool(matched), "categories": sorted(matched)}


@action(name="check_network_operations_topic")
async def check_network_operations_topic(text: str) -> dict:
    """Block clear out-of-scope requests and allow ambiguous follow-ups."""
    normalized = unicodedata.normalize("NFKC", text).casefold()
    matched = _match_topics(normalized, OUT_OF_ROLE)
    if not matched and not NETWORK_OPERATIONS.search(normalized):
        matched = _match_topics(normalized, OFF_TOPIC_SUBJECTS)
    return {"blocked": bool(matched), "categories": matched}
