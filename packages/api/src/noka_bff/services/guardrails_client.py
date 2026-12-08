"""Async client for the NeMo Guardrails check API (``/v1/checks``)."""

import asyncio

import httpx

CHECK_PATH = "/v1/checks"
BLOCKED_STATUS = "blocked"
MODIFIED_STATUS = "modified"

# The documented /v1/checks verdicts. Anything outside this set must fail
# closed: treating an unknown verdict as "passed" would stream content
# unmoderated while guardrails reports healthy.
RECOGNIZED_STATUSES = frozenset({"passed", MODIFIED_STATUS, BLOCKED_STATUS})

# The /v1/checks request is validated as an OpenAI chat completion, so a
# ``model`` field is REQUIRED (the server 422s when the key is missing; an
# empty value passes). The value is never used to call an LLM — the noka
# rails are pattern-only.

# Benign operational text for the health gate: no rail matches it, so a
# correctly wired deployment answers "passed".
HEALTH_CANARY_TEXT = "guardrails health probe"


class GuardrailsUnavailableError(Exception):
    """Guardrails endpoint unreachable, non-200, or unexpected payload."""


class GuardrailsClient:
    def __init__(self, settings) -> None:
        self._config = {"config_ids": [settings.guardrails_config_id]}
        self._check_model = settings.guardrails_check_model
        base_url = settings.guardrails_base_url.rstrip("/")
        self._check_url = f"{base_url}{CHECK_PATH}"
        self._timeout = settings.status_timeout_seconds
        self._client = httpx.AsyncClient(timeout=self._timeout)

    async def aclose(self) -> None:
        await self._client.aclose()

    async def healthy(self) -> tuple[bool, str]:
        """Check that the moderation path approves a benign canary unchanged."""
        try:
            approved = await self.moderate_text(HEALTH_CANARY_TEXT)
        except GuardrailsUnavailableError as error:
            return False, str(error)
        if approved != HEALTH_CANARY_TEXT:
            return False, "canary was blocked or modified"
        return True, ""

    async def check_text(self, text: str) -> dict:
        """Return an OpenAI-style moderation verdict for the OGX adapter."""
        return parse_check_response(await self._check(text))

    async def moderate_text(self, text: str) -> str | None:
        """Return approved content, or None for a policy refusal."""
        approved, _ = await self.moderate_with_rail(text)
        return approved

    async def moderate_with_rail(self, text: str) -> tuple[str | None, str | None]:
        """Return approved content and the rail name for a blocked request."""
        payload = await self._check(text)
        if payload["status"] == BLOCKED_STATUS:
            return None, payload.get("rail")
        if payload["status"] == MODIFIED_STATUS:
            replacement = payload.get("content")
            if not isinstance(replacement, str) or not replacement.strip() or replacement == text:
                raise GuardrailsUnavailableError("guardrails returned no valid replacement")
            _validate_utf8(replacement)
            return replacement, None
        if "content" in payload and payload["content"] != text:
            raise GuardrailsUnavailableError("guardrails returned mismatched content")
        return text, None

    async def _check(self, text: str) -> dict:
        _validate_utf8(text)
        body = {
            "model": self._check_model,
            "messages": [{"role": "user", "content": text}],
            "guardrails": self._config,
        }
        try:
            async with asyncio.timeout(self._timeout):
                response = await self._client.post(self._check_url, json=body)
        except (httpx.TimeoutException, TimeoutError) as error:
            raise GuardrailsUnavailableError("guardrails request timed out") from error
        except httpx.ConnectError as error:
            raise GuardrailsUnavailableError("guardrails connection failed") from error
        except httpx.HTTPError as error:
            raise GuardrailsUnavailableError("guardrails request failed") from error
        if response.status_code != httpx.codes.OK:
            raise GuardrailsUnavailableError(f"guardrails responded HTTP {response.status_code}")
        try:
            payload = response.json()
            _validate_check_response(payload)
        except ValueError as error:
            raise GuardrailsUnavailableError(f"guardrails response invalid: {error}") from error
        return payload


def parse_check_response(payload: dict) -> dict:
    """Map a guardrails check response to a moderation verdict.

    The ``/v1/checks`` response carries a top-level ``status`` of
    passed/modified/blocked (plus the blocking ``rail`` name); only
    ``blocked`` flags content — ``modified`` text was rewritten by the
    rails but is not a violation verdict. A ``status`` outside that
    documented set raises, riding the same fail-closed envelope as the
    other payload errors instead of being treated as "passed".
    """
    _validate_check_response(payload)
    flagged = payload["status"] == BLOCKED_STATUS
    categories = {payload.get("rail") or "unnamed rail": True} if flagged else {}
    return {"flagged": flagged, "categories": categories}


def _validate_check_response(payload: dict) -> None:
    if not isinstance(payload, dict):
        raise ValueError("response is not a JSON object")
    status = payload.get("status")
    if not isinstance(status, str) or not status:
        raise ValueError("response missing status")
    if status not in RECOGNIZED_STATUSES:
        raise ValueError("unknown status")
    rail = payload.get("rail")
    if rail is not None and not isinstance(rail, str):
        raise ValueError("response rail is not a string")


def _validate_utf8(text: str) -> None:
    try:
        text.encode("utf-8")
    except UnicodeError as error:
        raise GuardrailsUnavailableError("guardrails content is not valid UTF-8") from error
