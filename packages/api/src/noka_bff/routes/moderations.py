"""OpenAI-compatible moderation endpoint called by OGX.

OGX's responses provider posts ``{"input": <text>}`` to the configured
``moderation_endpoint`` and expects an OpenAI Moderations response
(``{"results": [{"flagged": bool, "categories": {...}}]}``). This adapter
forwards the text to the NeMo Guardrails check API and translates the
verdict. OGX fails closed on non-200 responses, so adapter failures block
the content instead of passing it through.

OGX submits both user prompts and model output text through this endpoint
with the same payload shape, so the guardrails input rails run on both.
"""

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from noka_bff.services.guardrails_client import GuardrailsUnavailableError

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
        # Fail closed: a 502 makes OGX block the content under moderation.
        raise HTTPException(status_code=502, detail=str(error)) from error
    return {"results": [verdict]}
