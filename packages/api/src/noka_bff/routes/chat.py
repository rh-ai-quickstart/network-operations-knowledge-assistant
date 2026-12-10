"""Streaming chat endpoint (SSE) fronting OGX /v1/responses."""

import json
from collections.abc import AsyncGenerator
from contextlib import aclosing
from uuid import UUID

from anyio import CancelScope
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from starlette.types import Send

from noka_bff.schemas.chat import ChatRequest
from noka_bff.services.chat_service import ChatService
from noka_bff.services.identity import current_user

router = APIRouter(prefix="/api")

SSE_MEDIA_TYPE = "text/event-stream"
EVAL_REQUEST_HEADER = "X-NOKA-Eval-Request-ID"


class ChatStreamingResponse(StreamingResponse):
    body_iterator: AsyncGenerator[str, None]

    async def stream_response(self, send: Send) -> None:
        try:
            await super().stream_response(send)
        finally:
            # A disconnect while sending may leave the iterator suspended at a yield.
            with CancelScope(shield=True):
                await self.body_iterator.aclose()


@router.post("/chat")
async def chat(chat_request: ChatRequest, request: Request) -> StreamingResponse:
    eval_request_id = _evidence_request_id(chat_request, request)
    chat_service = ChatService(
        settings=request.app.state.settings,
        sessions=request.app.state.sessions,
        ogx=request.app.state.ogx,
        guardrails=request.app.state.guardrails,
        owner=current_user(request),
    )
    events = chat_service.stream_chat_events(
        message=chat_request.message,
        session_id=chat_request.session_id,
        eval_request_id=eval_request_id,
    )
    return ChatStreamingResponse(_as_sse(events), media_type=SSE_MEDIA_TYPE)


def _evidence_request_id(chat_request: ChatRequest, request: Request) -> str | None:
    settings = request.app.state.settings
    if not settings.eval_evidence_enabled:
        return None
    request_id = request.headers.get(EVAL_REQUEST_HEADER)
    if request_id is None:
        return None
    if not settings.guardrails_enabled or chat_request.session_id:
        raise HTTPException(400, "Evaluation evidence requires a new guarded session")
    try:
        return str(UUID(request_id))
    except ValueError as error:
        raise HTTPException(400, "Invalid evaluation request ID") from error


async def _as_sse(events: AsyncGenerator[dict, None]) -> AsyncGenerator[str, None]:
    async with aclosing(events):
        async for event in events:
            yield f"data: {json.dumps(event)}\n\n"
