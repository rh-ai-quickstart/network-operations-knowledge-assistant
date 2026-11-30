"""Async client for the NeMo Guardrails check API (``/v1/checks``).

The guardrails server runs the Colang rails from the guardrails-config
ConfigMap; a user-role message runs the input rails, which cover both the
user prompt and the model output (OGX forwards both through the same
moderation call — see routes/moderations.py).
"""

import httpx

CHECK_PATH = "/v1/checks"
BLOCKED_STATUS = "blocked"


class GuardrailsUnavailableError(Exception):
    """Guardrails endpoint unreachable, non-200, or unexpected payload."""


class GuardrailsClient:
    def __init__(self, settings) -> None:
        self._config = {"config_ids": [settings.guardrails_config_id]}
        self._check_url = f"{settings.guardrails_base_url.rstrip('/')}{CHECK_PATH}"
        self._client = httpx.AsyncClient(timeout=settings.status_timeout_seconds)

    async def aclose(self) -> None:
        await self._client.aclose()

    async def check_text(self, text: str) -> dict:
        """Check text against the configured rails.

        Returns ``{"flagged": bool, "categories": dict[str, bool]}``. Raises
        GuardrailsUnavailableError on connection/HTTP/payload failures —
        callers must fail closed (OGX blocks content when the moderation
        endpoint errors).
        """
        body = {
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

    Handles both response generations: the current ``/v1/checks`` shape
    (``status`` passed/modified/blocked plus the blocking ``rail``) and the
    deprecated ``/v1/guardrail/checks`` shape (``status`` success/blocked
    plus per-rail ``rails_status``). Only ``blocked`` flags content.
    """
    status = payload.get("status")
    if not isinstance(status, str) or not status:
        raise ValueError("response missing status")
    flagged = status == BLOCKED_STATUS
    categories: dict[str, bool] = {}
    rails_status = payload.get("rails_status")
    if isinstance(rails_status, dict):
        categories = {
            name: entry.get("status") == BLOCKED_STATUS
            for name, entry in rails_status.items()
            if isinstance(entry, dict)
        }
    if flagged and not categories:
        categories = {payload.get("rail") or status: True}
    return {"flagged": flagged, "categories": categories}
