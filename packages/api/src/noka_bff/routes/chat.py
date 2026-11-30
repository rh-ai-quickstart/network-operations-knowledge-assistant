"""Streaming chat endpoint (SSE) fronting OGX /v1/responses."""

import json
from collections.abc import AsyncIterator

from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse

from noka_bff.schemas.chat import ChatRequest
from noka_bff.services.chat_service import ChatService

router = APIRouter(prefix="/api")

SSE_MEDIA_TYPE = "text/event-stream"


@router.post("/chat")
async def chat(chat_request: ChatRequest, request: Request) -> StreamingResponse:
    chat_service = ChatService(
        settings=request.app.state.settings,
        sessions=request.app.state.sessions,
        ogx=request.app.state.ogx,
        guardrails=request.app.state.guardrails,
    )
    events = chat_service.stream_chat_events(
        message=chat_request.message, session_id=chat_request.session_id
    )
    return StreamingResponse(_as_sse(events), media_type=SSE_MEDIA_TYPE)


async def _as_sse(events: AsyncIterator[dict]) -> AsyncIterator[str]:
    async for event in events:
        yield f"data: {json.dumps(event)}\n\n"
