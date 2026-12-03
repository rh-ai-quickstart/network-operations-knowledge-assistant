"""Async client for the NeMo Guardrails check API (``/v1/checks``).

The guardrails server runs the Colang rails from the guardrails-config
ConfigMap; a user-role message runs the input rails, which cover both the
user prompt and the model output (OGX forwards both through the same
moderation call — see routes/moderations.py).

IMPORTANT (fail-open OGX): the pinned OGX image (odh-ogx-core
rhoai-v3.5-ea1-latest = ogx-ai v1.0.2, as of 2026-11) swallows
moderation-endpoint
errors in ``run_guardrails()`` and treats them as "no violation" —
content passes through unmoderated. OGX only started failing closed in
v1.1.0+. The BFF therefore cannot rely on OGX for fail-closed behavior:
when guardrails is enabled, ChatService refuses to proxy chat unless
``healthy()`` passes, and the moderation adapter still returns non-200
on guardrails failures so fail-closed OGX builds block too.
"""

import httpx

CHECK_PATH = "/v1/checks"
BLOCKED_STATUS = "blocked"

# The documented /v1/checks verdicts. Anything outside this set (e.g.
# "error" from a rail execution failure, or a capitalized variant from a
# server version change) must fail closed: treating an unknown verdict as
# "passed" would stream content unmoderated while guardrails reports
# healthy — a silent failure worse than the loud 502/degradation it
# replaces.
RECOGNIZED_STATUSES = frozenset({"passed", "modified", BLOCKED_STATUS})

# The /v1/checks request is validated as an OpenAI chat completion
# (GuardrailCheckRequest extends OpenAIChatCompletionRequest in
# nemoguardrails), so a non-empty ``model`` is REQUIRED — the server
# returns 422 without it. The value is never used to call an LLM: the
# noka rails are pattern-only (see chart/files/guardrails/actions.py).
# It comes from settings.guardrails_check_model (the chart derives it
# from serving.modelId's short name so it tracks the served model).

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
        self._client = httpx.AsyncClient(timeout=settings.status_timeout_seconds)

    async def aclose(self) -> None:
        await self._client.aclose()

    async def healthy(self) -> tuple[bool, str]:
        """Canary check through the real moderation path (``/v1/checks``).

        Bare liveness (``/healthz``) stays green while every check fails —
        an unknown ``config_ids`` entry 422s, a rails/Colang mismatch makes
        checks error — so the gate must exercise the same call the
        moderation adapter makes. Healthy means a benign canary text runs
        through the rails and is NOT blocked. Used by ChatService to close
        the fail-open gap in the pinned OGX: when guardrails is enabled,
        chat is refused while this probe fails instead of streaming
        unmoderated content.

        Returns ``(healthy, reason)``; reason is "" when healthy, else the
        failure cause (unreachable / non-200 / invalid payload / canary
        blocked by a rail) so callers can surface WHY the gate closed
        instead of a bare "failed".
        """
        try:
            verdict = await self.check_text(HEALTH_CANARY_TEXT)
        except GuardrailsUnavailableError as error:
            return False, str(error)
        if verdict["flagged"]:
            rails = ", ".join(sorted(verdict["categories"]))
            return False, f"canary blocked by rail: {rails}"
        return True, ""

    async def check_text(self, text: str) -> dict:
        """Check text against the configured rails.

        Returns ``{"flagged": bool, "categories": dict[str, bool]}``. Raises
        GuardrailsUnavailableError on connection/HTTP/payload failures —
        callers must fail closed (return non-200) so that fail-closed OGX
        builds (v1.1.0+) block the content; on the pinned fail-open OGX,
        the chat-time ``healthy()`` gate is what enforces moderation.
        """
        body = {
            "model": self._check_model,
            "messages": [{"role": "user", "content": text}],
            "guardrails": self._config,
        }
        try:
            response = await self._client.post(self._check_url, json=body)
        except httpx.HTTPError as error:
            raise GuardrailsUnavailableError(f"guardrails unreachable: {error}") from error
        if response.status_code != httpx.codes.OK:
            raise GuardrailsUnavailableError(f"guardrails responded HTTP {response.status_code}")
        try:
            return parse_check_response(response.json())
        except ValueError as error:
            raise GuardrailsUnavailableError(f"guardrails response invalid: {error}") from error


def parse_check_response(payload: dict) -> dict:
    """Map a guardrails check response to a moderation verdict.

    The ``/v1/checks`` response carries a top-level ``status`` of
    passed/modified/blocked (plus the blocking ``rail`` name); only
    ``blocked`` flags content — ``modified`` text was rewritten by the
    rails but is not a violation verdict. A ``status`` outside that
    documented set raises, riding the same fail-closed envelope as the
    other payload errors instead of being treated as "passed".
    """
    if not isinstance(payload, dict):
        raise ValueError("response is not a JSON object")
    status = payload.get("status")
    if not isinstance(status, str) or not status:
        raise ValueError("response missing status")
    if status not in RECOGNIZED_STATUSES:
        raise ValueError(f"unknown status {status!r}")
    rail = payload.get("rail")
    if rail is not None and not isinstance(rail, str):
        # Before this check, only an UNHASHABLE rail (e.g. a list)
        # crashed: the dict construction below raised TypeError, which
        # is NOT a ValueError, so it escaped the fail-closed wrapping in
        # check_text() and surfaced as a 500 / truncated SSE stream.
        # Hashable non-strings misbehaved quietly instead (a truthy
        # ``rail: 5`` leaked a non-string categories key; a falsy
        # ``rail: 0`` / ``[]`` coerced to "unnamed rail"). The check
        # deliberately rejects all non-strings uniformly.
        raise ValueError("response rail is not a string")
    flagged = status == BLOCKED_STATUS
    categories = {rail or "unnamed rail": True} if flagged else {}
    return {"flagged": flagged, "categories": categories}
