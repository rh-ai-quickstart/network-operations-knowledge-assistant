"""OpenAI-compatible moderation endpoint called by OGX.

OGX's responses provider posts ``{"input": <text>}`` to the configured
``moderation_endpoint`` and expects an OpenAI Moderations response
(``{"results": [{"flagged": bool, "categories": {...}}]}``). This adapter
forwards the text to the NeMo Guardrails check API and translates the
verdict.

The pinned OGX image can treat errors from this endpoint as "no
violation". ChatService also checks the prompt and complete candidate
directly before forwarding or disclosing content.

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
        # Report failure to OGX. The BFF checks content independently.
        logger.warning("moderation check failed: %s", error)
        raise HTTPException(status_code=502, detail=str(error)) from error
    return {"results": [verdict]}
