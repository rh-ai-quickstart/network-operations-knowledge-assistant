"""Chat orchestration: session history, OGX proxying, graceful degradation."""

from collections.abc import AsyncIterator

from noka_bff.services.ogx_client import OgxUnavailableError
from noka_bff.services.sessions import ROLE_ASSISTANT, ROLE_USER

EVENT_SESSION = "session"
EVENT_DELTA = "delta"
EVENT_CITATIONS = "citations"
EVENT_DONE = "done"

DEP_MODEL = "model"
DEP_OGX = "ogx"
DEP_VECTOR_STORE = "vector-store"
DEP_GUARDRAILS = "guardrails"

FALLBACK_REPLY = (
    "The knowledge assistant model backend is currently unavailable. "
    "I could not retrieve an answer. Please retry in a few minutes or "
    "consult the NOC runbooks directly."
)


def build_deps(checks: dict[str, bool]) -> dict:
    unavailable = sorted(name for name, ok in checks.items() if not ok)
    if not unavailable:
        return {"status": "ok"}
    return {"status": "degraded", "unavailable": unavailable}


class ChatService:
    """Streams chat events for one request, managing history and degradation."""

    def __init__(self, settings, sessions, ogx, guardrails) -> None:
        self._settings = settings
        self._sessions = sessions
        self._ogx = ogx
        self._guardrails = guardrails

    async def stream_chat_events(self, message: str, session_id: str | None) -> AsyncIterator[dict]:
        session_id = session_id or self._sessions.create()
        yield {"type": EVENT_SESSION, "session_id": session_id}

        self._sessions.append(session_id, {"role": ROLE_USER, "content": message})
        checks = {
            DEP_MODEL: bool(self._settings.ogx_model),
            DEP_VECTOR_STORE: await self._ogx.vector_store_ready(),
        }
        if self._settings.guardrails_enabled and not await self._guardrails.healthy():
            # Fail closed in the BFF: the pinned OGX (ogx-ai v1.0.2) fails
            # OPEN on moderation-endpoint errors, so a guardrails outage
            # would otherwise stream unmoderated content with every probe
            # green. Refuse chat while the guardrails canary check fails
            # (healthy() runs a benign check through /v1/checks, so a
            # broken rails config fails the gate too, not just an outage).
            checks[DEP_GUARDRAILS] = False
            for event in self._fallback(checks):
                yield event
            return
        if not checks[DEP_MODEL]:
            for event in self._fallback(checks):
                yield event
            return

        assistant_text: list[str] = []
        try:
            async for event in self._ogx.stream_chat(self._messages(session_id)):
                if event["type"] == EVENT_DELTA:
                    assistant_text.append(event["text"])
                yield event
        except OgxUnavailableError:
            checks[DEP_MODEL] = False
            checks[DEP_OGX] = False
            for event in self._fallback(checks):
                yield event
            return

        if assistant_text:
            self._sessions.append(
                session_id, {"role": ROLE_ASSISTANT, "content": "".join(assistant_text)}
            )
        yield {
            "type": EVENT_DONE,
            "model": self._settings.ogx_model,
            "deps": build_deps(checks),
        }

    def _messages(self, session_id: str) -> list[dict]:
        history = self._sessions.history(session_id)
        messages = [{"role": "system", "content": self._settings.chat_system_prompt}]
        messages.extend({"role": m["role"], "content": m["content"]} for m in history)
        return messages

    @staticmethod
    def _fallback(checks: dict[str, bool]) -> list[dict]:
        return [
            {"type": EVENT_DELTA, "text": FALLBACK_REPLY},
            {"type": EVENT_DONE, "model": None, "deps": build_deps(checks)},
        ]
