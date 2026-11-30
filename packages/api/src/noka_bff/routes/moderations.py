"""OpenAI-compatible moderation endpoint called by OGX.

OGX's responses provider posts ``{"input": <text>}`` to the configured
``moderation_endpoint`` and expects an OpenAI Moderations response
(``{"results": [{"flagged": bool, "categories": {...}}]}``). This adapter
forwards the text to the NeMo Guardrails check API and translates the
verdict.

CAUTION — the pinned OGX image FAILS OPEN here: its ``run_guardrails()``
(quay.io/opendatahub/odh-ogx-core:rhoai-v3.5-ea1-latest = ogx-ai v1.0.2,
as of 2026-11) swallows moderation-endpoint errors and treats them as
"no violation", so
the 502 below does NOT block content on that build (fail-closed
moderation landed in ogx-ai v1.1.0+). The BFF closes the loop itself:
when guardrails is enabled, ChatService refuses to proxy chat unless the
guardrails canary check passes (see services/guardrails_client.py and
services/chat_service.py).

OGX submits both user prompts and model output text through this endpoint
with the same payload shape, so the guardrails input rails run on both.
"""

import logging

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from noka_bff.services.guardrails_client import GuardrailsUnavailableError

logger = logging.getLogger(__name__)

router = APIRouter()


class ModerationRequest(BaseModel):
    input: str | list[str]


def _input_text(value: str | list[str]) -> str:
    return value if isinstance(value, str) else "\n".join(value)


@router.post("/moderations")
async def moderations(request: ModerationRequest, app_request: Request) -> dict:
    text = _input_text(request.input)
    try:
        verdict = await app_request.app.state.guardrails.check_text(text)
    except GuardrailsUnavailableError as error:
        # Non-200 so fail-closed OGX builds (v1.1.0+) block the content.
        # The pinned OGX (v1.0.2, fail-open) ignores this error — the
        # chat-time health gate in ChatService is what enforces moderation
        # there.
        logger.warning("moderation check failed: %s", error)
        raise HTTPException(status_code=502, detail=str(error)) from error
    return {"results": [verdict]}
