"""Chat orchestration: session history, OGX proxying, graceful degradation."""

import asyncio
import logging
from collections.abc import AsyncGenerator, AsyncIterator

from noka_bff.services.guardrails_client import GuardrailsUnavailableError
from noka_bff.services.ogx_client import OgxUnavailableError
from noka_bff.services.sessions import ROLE_ASSISTANT, ROLE_USER

logger = logging.getLogger(__name__)

EVENT_SESSION = "session"
EVENT_DELTA = "delta"
EVENT_CITATIONS = "citations"
EVENT_DONE = "done"
EVENT_PING = "ping"

# SSE keepalive: CPU-served models spend minutes between the session event
# and the first delta (RAG prompt evaluation), and silent streams get cut by
# every intermediary with an idle timeout — the OpenShift router (30s
# default, raised via the ui Route annotation), site-to-cluster VPNs and
# browser proxies (~60s observed). A ping every 15s keeps them all alive;
# clients ignore event types they do not handle.
KEEPALIVE_INTERVAL_SECONDS = 15.0

DEP_MODEL = "model"
DEP_OGX = "ogx"
DEP_VECTOR_STORE = "vector-store"
DEP_GUARDRAILS = "guardrails"

FALLBACK_REPLY = (
    "The knowledge assistant model backend is currently unavailable. "
    "I could not retrieve an answer. Please retry in a few minutes or "
    "consult the NOC runbooks directly."
)

BLOCKED_REPLY = (
    "Your message was blocked by the chat moderation policy — it may "
    "contain sensitive data such as subscriber identifiers or credentials. "
    "Please rephrase the question without those values and retry."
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

        checks = {
            DEP_MODEL: bool(self._settings.ogx_model),
            DEP_VECTOR_STORE: await self._ogx.vector_store_ready(),
        }
        if self._settings.guardrails_enabled:
            if not await self._gate_open(checks):
                for event in self._fallback(checks):
                    yield event
                return
            # Moderate the user message BEFORE persisting it: a blocked
            # message must not enter the session history, where it would
            # be replayed as context on every followup. The canary in the
            # gate cannot stand in for this — it proves the rails are
            # wired, not the verdict for this text.
            try:
                verdict = await self._guardrails.check_text(message)
            except GuardrailsUnavailableError as error:
                # Guardrails died between the canary and this check —
                # same fail-closed handling as the gate.
                logger.warning("guardrails check failed after canary: %s", error)
                checks[DEP_GUARDRAILS] = False
                for event in self._fallback(checks):
                    yield event
                return
            if verdict["flagged"]:
                # Not persisted, not proxied to OGX. Guardrails itself is
                # healthy (the canary passed), so guardrails is not
                # reported unavailable — model/vector-store still can be.
                for event in self._blocked(checks):
                    yield event
                return
        self._sessions.append(session_id, {"role": ROLE_USER, "content": message})
        if not checks[DEP_MODEL]:
            for event in self._fallback(checks):
                yield event
            return

        assistant_text: list[str] = []
        try:
            async for event in self._keepalive_wrapped(self._messages(session_id)):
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

    async def _keepalive_wrapped(self, messages: list[dict]) -> AsyncIterator[dict]:
        """Yield OGX events, emitting ping events during generation gaps.

        Waiting on ``__anext__`` directly cannot produce pings mid-wait, so
        each next-event read runs as a task raced against the keepalive
        interval. The read task is never cancelled by the race (asyncio.wait
        leaves it running), so the underlying httpx stream is undisturbed.
        """
        stream = self._ogx.stream_chat(messages)
        next_event: asyncio.Task = asyncio.ensure_future(_next_or_end(stream))
        try:
            while True:
                done, _ = await asyncio.wait({next_event}, timeout=KEEPALIVE_INTERVAL_SECONDS)
                if not done:
                    yield {"type": EVENT_PING}
                    continue
                event = next_event.result()
                if event is STREAM_END:
                    return
                yield event
                next_event = asyncio.ensure_future(_next_or_end(stream))
        finally:
            next_event.cancel()

    async def _gate_open(self, checks: dict[str, bool]) -> bool:
        """Run the guardrails canary gate; close it (and log why) on failure.

        Fail closed in the BFF: the pinned OGX (ogx-ai v1.0.2 as of
        2026-11) fails OPEN on moderation-endpoint errors, so a guardrails
        outage would otherwise stream unmoderated content with every probe
        green. Refuse chat while the guardrails canary check fails
        (healthy() runs a benign check through /v1/checks, so a broken
        rails config fails the gate too, not just an outage).
        """
        healthy, reason = await self._guardrails.healthy()
        if not healthy:
            logger.warning("guardrails gate closed: %s", reason)
            checks[DEP_GUARDRAILS] = False
            return False
        return True

    @staticmethod
    def _blocked(checks: dict[str, bool]) -> list[dict]:
        return [
            {"type": EVENT_DELTA, "text": BLOCKED_REPLY},
            {"type": EVENT_DONE, "model": None, "deps": build_deps(checks)},
        ]

    @staticmethod
    def _fallback(checks: dict[str, bool]) -> list[dict]:
        return [
            {"type": EVENT_DELTA, "text": FALLBACK_REPLY},
            {"type": EVENT_DONE, "model": None, "deps": build_deps(checks)},
        ]


# Sentinel returned when the wrapped OGX stream finishes. Distinct from None
# (a legitimate, if unlikely, event) and from StopAsyncIteration (which must
# not cross a Task boundary — asyncio converts it to RuntimeError).
STREAM_END = object()


async def _next_or_end(stream: AsyncGenerator[dict, None]) -> dict | object:
    try:
        return await stream.__anext__()
    except StopAsyncIteration:
        return STREAM_END
