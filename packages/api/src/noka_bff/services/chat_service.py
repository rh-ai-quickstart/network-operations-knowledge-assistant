"""Chat orchestration: session history, OGX proxying, graceful degradation."""

import asyncio
import logging
from collections.abc import AsyncGenerator
from contextlib import aclosing

from anyio import CancelScope

from noka_bff.services.guardrails_client import GuardrailsUnavailableError
from noka_bff.services.ogx_client import (
    EVENT_RETRIEVED_CONTEXTS,
    OgxGenerationError,
    OgxUnavailableError,
)
from noka_bff.services.sessions import ROLE_ASSISTANT, ROLE_USER

logger = logging.getLogger(__name__)

EVENT_SESSION = "session"
EVENT_DELTA = "delta"
EVENT_CITATIONS = "citations"
EVENT_DONE = "done"
EVENT_PING = "ping"
EVENT_EVAL_EVIDENCE = "eval_evidence"
EVAL_OK = "ok"
EVAL_POLICY_REFUSAL = "policy_refusal"
EVAL_ERROR = "error"

# SSE keepalive: silent streams get cut by intermediaries with idle timeouts
# (OpenShift router 30s default, VPNs/proxies ~60s); a ping every 15s keeps
# them alive. Clients ignore event types they do not handle.
KEEPALIVE_INTERVAL_SECONDS = 15.0
MAX_GUARDED_OUTPUT_BYTES = 128 * 1024
MAX_GUARDED_CITATIONS = 32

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

BLOCKED_OUTPUT_REPLY = "The answer was blocked by the chat moderation policy."
OFF_TOPIC_RAIL = "check_network_operations_topic"
OFF_TOPIC_REPLY = (
    "This assistant covers network operations only. "
    "Please rephrase your question around a network operations issue."
)
CITATION_TEXT_FIELDS = ("filename", "quote")


class ModerationBlockedError(Exception):
    """The moderation policy blocked input or output."""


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

    async def stream_chat_events(
        self, message: str, session_id: str | None, eval_request_id: str | None = None
    ) -> AsyncGenerator[dict, None]:
        if not session_id or (
            self._settings.guardrails_enabled and not self._sessions.exists(session_id)
        ):
            session_id = self._sessions.create()
        yield {"type": EVENT_SESSION, "session_id": session_id}

        checks = {
            DEP_MODEL: bool(self._settings.ogx_model),
            DEP_VECTOR_STORE: await self._ogx.vector_store_ready(),
        }
        stream = self._chat_response(session_id, message, checks, eval_request_id)
        try:
            async for event in stream:
                yield event
        except (
            ModerationBlockedError,
            GuardrailsUnavailableError,
            OgxUnavailableError,
            TimeoutError,
        ) as error:
            for event in self._failure_events(checks, error, eval_request_id):
                yield event
        finally:
            await stream.aclose()

    async def _chat_response(
        self,
        session_id: str,
        message: str,
        checks: dict[str, bool],
        eval_request_id: str | None,
    ) -> AsyncGenerator[dict, None]:
        if self._settings.guardrails_enabled:
            message = await self._approved_input(message)
        self._sessions.append(session_id, {"role": ROLE_USER, "content": message})
        if not checks[DEP_MODEL]:
            for event in self._terminal_reply(checks, FALLBACK_REPLY, eval_request_id, EVAL_ERROR):
                yield event
            return

        assistant_text, citations = [], []
        stream = self._keepalive_wrapped(
            self._response_events(self._messages(session_id), eval_request_id)
        )
        async with aclosing(stream):
            async for event in stream:
                if event["type"] == EVENT_DELTA:
                    assistant_text.append(event["text"])
                elif event["type"] == EVENT_CITATIONS:
                    citations.extend(event["citations"])
                yield event
        if assistant_text:
            answer = {
                "role": ROLE_ASSISTANT,
                "content": "".join(assistant_text),
                "citations": citations,
            }
            self._sessions.append(session_id, answer)
        yield _done_event(checks, self._settings.ogx_model, eval_request_id, EVAL_OK)

    async def _response_events(
        self, messages: list[dict], eval_request_id: str | None
    ) -> AsyncGenerator[dict, None]:
        if not self._settings.guardrails_enabled:
            async with aclosing(self._ogx.stream_chat(messages)) as stream:
                async for event in stream:
                    yield event
            return

        # Keepalives continue during buffering and review. The first model
        # text is sent only after the moderator approves the entire reply.
        async with asyncio.timeout(self._settings.model_timeout_seconds):
            try:
                answer, citations, contexts = await self._collect_output(messages, eval_request_id)
            except OgxGenerationError:
                logger.info("Retrying failed OGX generation before publishing any reply")
                answer, citations, contexts = await self._collect_output(messages, eval_request_id)
        citation_text = _citation_text(citations)
        candidate = "\n".join([answer, *citation_text])
        approved = await self._guardrails.moderate_text(candidate)
        # The legacy text-only contract can't map a combined rewrite back to each field.
        if approved is None or (citation_text and approved != candidate):
            raise ModerationBlockedError(BLOCKED_OUTPUT_REPLY)
        approved_answer = answer if citation_text else approved
        if _utf8_size(approved_answer) > MAX_GUARDED_OUTPUT_BYTES:
            raise GuardrailsUnavailableError("approved reply exceeds output budget")
        if eval_request_id:
            await self._approve_contexts(contexts)
        if approved_answer:
            yield {"type": EVENT_DELTA, "text": approved_answer}
        if citations:
            yield {"type": EVENT_CITATIONS, "citations": citations}
        if eval_request_id:
            yield {
                "type": EVENT_EVAL_EVIDENCE,
                "request_id": eval_request_id,
                "retrieved_contexts": contexts,
            }

    async def _approve_contexts(self, contexts: list[str] | None) -> None:
        if contexts is None:
            raise OgxUnavailableError("OGX returned no evaluation retrieval telemetry")
        if not contexts:
            return
        payload = "\n".join(contexts)
        if await self._guardrails.moderate_text(payload) != payload:
            raise GuardrailsUnavailableError("retrieval evidence was not approved verbatim")

    async def _collect_output(
        self, messages: list[dict], eval_request_id: str | None
    ) -> tuple[str, list[dict], list[str] | None]:
        fragments: list[str] = []
        citations: list[dict] = []
        contexts: list[str] | None = None
        output_bytes = 0
        stream = (
            self._ogx.stream_chat(messages, include_eval_evidence=True)
            if eval_request_id
            else self._ogx.stream_chat(messages)
        )
        async with aclosing(stream):
            async for event in stream:
                if event["type"] == EVENT_DELTA:
                    output_bytes += _utf8_size(event["text"])
                    fragments.append(event["text"])
                elif event["type"] == EVENT_CITATIONS:
                    new_citations = _safe_citations(event["citations"], len(citations))
                    output_bytes += sum(
                        _utf8_size(value) + 1 for value in _citation_text(new_citations)
                    )
                    citations.extend(new_citations)
                elif event["type"] == EVENT_RETRIEVED_CONTEXTS:
                    contexts = event["contexts"]
                    output_bytes += sum(_utf8_size(context) + 1 for context in contexts)
                if output_bytes > MAX_GUARDED_OUTPUT_BYTES:
                    raise OgxUnavailableError("OGX reply exceeds output budget")
        answer = "".join(fragments)
        if not answer.strip():
            raise OgxGenerationError("OGX completed without a visible answer")
        return answer, citations, contexts

    def _messages(self, session_id: str) -> list[dict]:
        history = self._sessions.history(session_id)
        messages = [{"role": "system", "content": self._settings.chat_system_prompt}]
        messages.extend({"role": m["role"], "content": m["content"]} for m in history)
        return messages

    async def _keepalive_wrapped(
        self, stream: AsyncGenerator[dict, None]
    ) -> AsyncGenerator[dict, None]:
        """Emit pings while waiting for the next publishable response event."""
        async with aclosing(stream):
            next_event = asyncio.create_task(_next_or_end(stream))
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
                    next_event = asyncio.create_task(_next_or_end(stream))
            finally:
                next_event.cancel()
                with CancelScope(shield=True):
                    await asyncio.gather(next_event, return_exceptions=True)

    async def _approved_input(self, message: str) -> str:
        healthy, _ = await self._guardrails.healthy()
        if not healthy:
            logger.warning("guardrails readiness check failed")
            raise GuardrailsUnavailableError("guardrails readiness check failed")
        approved, blocking_rail = await self._guardrails.moderate_with_rail(message)
        if approved is None:
            reply = OFF_TOPIC_REPLY if blocking_rail == OFF_TOPIC_RAIL else BLOCKED_REPLY
            raise ModerationBlockedError(reply)
        return approved

    @staticmethod
    def _terminal_reply(
        checks: dict[str, bool], reply: str, eval_request_id: str | None, status: str
    ) -> list[dict]:
        return [
            {"type": EVENT_DELTA, "text": reply},
            _done_event(checks, None, eval_request_id, status),
        ]

    def _failure_events(
        self, checks: dict[str, bool], error: Exception, eval_request_id: str | None
    ) -> list[dict]:
        if isinstance(error, ModerationBlockedError):
            return self._terminal_reply(checks, str(error), eval_request_id, EVAL_POLICY_REFUSAL)
        if isinstance(error, GuardrailsUnavailableError):
            checks[DEP_GUARDRAILS] = False
        else:
            checks[DEP_MODEL] = False
            checks[DEP_OGX] = False
        return self._terminal_reply(checks, FALLBACK_REPLY, eval_request_id, EVAL_ERROR)


def _done_event(
    checks: dict[str, bool], model: str | None, request_id: str | None, status: str
) -> dict:
    event = {"type": EVENT_DONE, "model": model, "deps": build_deps(checks)}
    if request_id:
        event.update(request_id=request_id, eval_status=status)
    return event


def _citation_text(citations: list[dict]) -> list[str]:
    return [
        citation[field]
        for citation in citations
        for field in CITATION_TEXT_FIELDS
        if citation[field]
    ]


def _safe_citations(raw_citations: list[dict], offset: int) -> list[dict]:
    if offset + len(raw_citations) > MAX_GUARDED_CITATIONS:
        raise OgxUnavailableError("OGX reply exceeds citation budget")
    return [
        _safe_citation(citation, index)
        for index, citation in enumerate(raw_citations, start=offset + 1)
    ]


def _safe_citation(citation: dict, index: int) -> dict:
    text_fields = {field: citation.get(field) for field in CITATION_TEXT_FIELDS}
    if any(value is not None and not isinstance(value, str) for value in text_fields.values()):
        raise OgxUnavailableError("OGX returned an invalid citation")
    score = citation.get("score")
    if type(score) not in (int, float) or not 0 <= score <= 1:
        score = None
    return {"file_id": f"citation-{index}", **text_fields, "score": score}


def _utf8_size(value: str) -> int:
    try:
        return len(value.encode("utf-8"))
    except UnicodeError as error:
        raise OgxUnavailableError("OGX returned invalid UTF-8 text") from error


# Stream-end sentinel: distinct from None (a legitimate event) and from
# StopAsyncIteration, which must not cross a Task boundary (asyncio
# converts it to RuntimeError).
STREAM_END = object()


async def _next_or_end(stream: AsyncGenerator[dict, None]) -> dict | object:
    try:
        return await stream.__anext__()
    except StopAsyncIteration:
        return STREAM_END
