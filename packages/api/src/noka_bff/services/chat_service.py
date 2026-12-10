"""Chat orchestration: session history, OGX proxying, graceful degradation."""

import asyncio
import logging
import re
import unicodedata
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

OFF_TOPIC_RAIL = "check_network_operations_topic"
OFF_TOPIC_REPLY = (
    "This assistant covers network operations only. "
    "Please rephrase your question around a network operations issue."
)
CITATION_TEXT_FIELDS = ("filename", "quote")
REDACTED = "[REDACTED]"

# The fine-tuned model occasionally self-refuses an on-topic question with
# an apology opener ("I'm sorry, I can't help with that.") even though the
# guardrails did not flag the input. Matched only at the start of a reply so
# legitimate answers that merely contain an apology never trip it.
MODEL_SELF_REFUSAL = re.compile(
    r"""(?xi)
    ^[\s>*\-#"']*
    (?:
        i['’]m\s+(?:very\s+|so\s+|truly\s+)?(?:sorry|afraid)[\s,!.;\-—]+(?:but[,.]?\s+)?
      | i\s+apologize[,!.]?\s+(?:but[,.]?\s+)?
    )?
    i\s+(?:cannot|can['’]t)\s+(?:help|assist)\s+(?:you\s+)?with\s+(?:that|this)
    """
)

# Keep output matching aligned with chart/files/guardrails/actions.py.
SENSITIVE_DATA_PATTERNS = {
    "email_address": re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
    # E.164 international phone / MSISDN format only.
    "phone_number": re.compile(r"(?<![\d])\+[1-9]\d{7,14}(?![\d])"),
    "imsi_or_imei": re.compile(r"(?i:\b(?:IMSI|IMEI)\b)[^.!?\n\d]{0,15}?(?:\d[ -]?){14}\d(?!\d)"),
    "supi": re.compile(r"(?i:\bimsi-\d{5,15}\b|\bsupi\s*[:=]\s*[^\s,;]+)"),
    "guti": re.compile(r"(?i:\b(?:5g-)?guti\s*[:=]\s*[0-9a-f][0-9a-f:-]{7,}\b)"),
    "credential": re.compile(
        r"""(?ix)
        \bauthorization\s*:\s*(?:bearer|basic)\s+[^\s,;]+
        |\b(?:api[_-]?key|access[_-]?token|password)["']?\s*[:=]\s*["']?[^\s"',;}{]+
        |\bhttps?://[^\s/:@]+:[^\s/@]+@
        """
    ),
    "credit_card_number": re.compile(r"(?<![\d])\d{16}(?![\d])"),
}


class ModerationBlockedError(Exception):
    """The moderation policy blocked input."""


def build_deps(checks: dict[str, bool]) -> dict:
    unavailable = sorted(name for name, ok in checks.items() if not ok)
    if not unavailable:
        return {"status": "ok"}
    return {"status": "degraded", "unavailable": unavailable}


class ChatService:
    """Streams chat events for one request, managing history and degradation."""

    def __init__(self, settings, sessions, ogx, guardrails, owner: str) -> None:
        self._settings = settings
        self._sessions = sessions
        self._ogx = ogx
        self._guardrails = guardrails
        self._owner = owner

    async def stream_chat_events(
        self, message: str, session_id: str | None, eval_request_id: str | None = None
    ) -> AsyncGenerator[dict, None]:
        # A session id the caller does not own is treated as unknown: never
        # write into (or continue) someone else's conversation.
        if not session_id or not self._sessions.exists(self._owner, session_id):
            session_id = self._sessions.create(self._owner)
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
        self._sessions.append(self._owner, session_id, {"role": ROLE_USER, "content": message})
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
            self._sessions.append(self._owner, session_id, answer)
        yield _done_event(checks, self._settings.ogx_model, eval_request_id, EVAL_OK)

    async def _response_events(
        self, messages: list[dict], eval_request_id: str | None
    ) -> AsyncGenerator[dict, None]:
        if not self._settings.guardrails_enabled:
            async with aclosing(self._ogx.stream_chat(messages)) as stream:
                async for event in stream:
                    yield event
            return

        # Buffer until completion so PII split across deltas can be redacted
        # before any text is published. Keepalives continue during collection.
        async with asyncio.timeout(self._settings.model_timeout_seconds):
            answer, citations, contexts = await self._generate_answer(messages, eval_request_id)
        approved_answer = _redact_sensitive_data(answer)
        citations = [_redact_citation(citation) for citation in citations]
        if eval_request_id:
            contexts = self._approve_contexts(contexts)
        approved_bytes = sum(
            _utf8_size(value) + 1
            for value in [approved_answer, *_citation_text(citations), *(contexts or [])]
        )
        if approved_bytes - 1 > MAX_GUARDED_OUTPUT_BYTES:
            raise OgxUnavailableError("redacted reply exceeds output budget")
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

    async def _generate_answer(
        self, messages: list[dict], eval_request_id: str | None
    ) -> tuple[str, list[dict], list[str] | None]:
        try:
            answer, citations, contexts = await self._collect_output(messages, eval_request_id)
        except OgxGenerationError:
            logger.info("Retrying failed OGX generation before publishing any reply")
            answer, citations, contexts = await self._collect_output(messages, eval_request_id)
        # A model self-refusal ("I'm sorry, I can't help with that.") is not
        # an answer: regenerate. Sampling variance makes an intermittent
        # self-refusal succeed on retry with the same prompt.
        for retries_done in range(self._settings.self_refusal_max_retries + 1):
            if not MODEL_SELF_REFUSAL.match(answer):
                break
            if retries_done == self._settings.self_refusal_max_retries:
                raise OgxGenerationError("model self-refused a guarded reply after retries")
            logger.warning(
                "Model self-refused a guarded reply; regenerating (reply starts %r)",
                answer[:80],
            )
            answer, citations, contexts = await self._collect_output(messages, eval_request_id)
        return answer, citations, contexts

    @staticmethod
    def _approve_contexts(contexts: list[str] | None) -> list[str]:
        if contexts is None:
            raise OgxUnavailableError("OGX returned no evaluation retrieval telemetry")
        return [_redact_sensitive_data(context) for context in contexts]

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
        history = self._sessions.history(self._owner, session_id)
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


def _redact_sensitive_data(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text)
    spans = sorted(
        match.span()
        for pattern in SENSITIVE_DATA_PATTERNS.values()
        for match in pattern.finditer(normalized)
    )
    if not spans:
        return text
    parts = []
    cursor = 0
    for start, end in spans:
        if start >= cursor:
            parts.extend((normalized[cursor:start], REDACTED))
        cursor = max(cursor, end)
    parts.append(normalized[cursor:])
    return "".join(parts)


def _redact_citation(citation: dict) -> dict:
    return {
        **citation,
        **{
            field: _redact_sensitive_data(citation[field])
            for field in CITATION_TEXT_FIELDS
            if citation[field]
        },
    }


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
    return [_safe_citation(citation) for citation in raw_citations]


def _safe_citation(citation: dict) -> dict:
    # Keep the real OGX file_id: the UI de-dupes citation cards and re-indexes
    # inline [n] anchors per distinct (file_id, quote), so a synthetic id
    # breaks dedup and misaligns anchors when one file is cited repeatedly.
    file_id = citation.get("file_id")
    text_fields = {field: citation.get(field) for field in CITATION_TEXT_FIELDS}
    if not isinstance(file_id, str) or not file_id:
        raise OgxUnavailableError("OGX returned an invalid citation")
    if any(value is not None and not isinstance(value, str) for value in text_fields.values()):
        raise OgxUnavailableError("OGX returned an invalid citation")
    score = citation.get("score")
    if type(score) not in (int, float) or not 0 <= score <= 1:
        score = None
    return {"file_id": file_id, **text_fields, "score": score}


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
