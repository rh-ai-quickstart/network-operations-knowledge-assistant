"""Conversation-session REST endpoints backing the chat history sidebar.

Sessions are scoped to the requesting user (see ``services.identity``): a
session owned by someone else behaves as if it does not exist, so its
content is never disclosed.
"""

from fastapi import APIRouter, HTTPException, Request

from noka_bff.services.identity import current_user

router = APIRouter(prefix="/api/sessions")

SESSION_NOT_FOUND = "session not found"


@router.get("")
async def list_sessions(request: Request) -> list[dict]:
    return request.app.state.sessions.summary(current_user(request))


@router.get("/{session_id}")
async def get_session(session_id: str, request: Request) -> dict:
    messages = request.app.state.sessions.get(current_user(request), session_id)
    if messages is None:
        raise HTTPException(status_code=404, detail=SESSION_NOT_FOUND)
    return {"session_id": session_id, "messages": messages}


@router.delete("/{session_id}")
async def delete_session(session_id: str, request: Request) -> dict:
    if not request.app.state.sessions.delete(current_user(request), session_id):
        raise HTTPException(status_code=404, detail=SESSION_NOT_FOUND)
    return {"status": "deleted", "session_id": session_id}
