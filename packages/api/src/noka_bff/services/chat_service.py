"""Chat orchestration: session history, OGX proxying, graceful degradation."""

import asyncio
import logging
import re
import unicodedata
from collections.abc import AsyncGenerator
from contextlib import aclosing

from anyio import CancelScope

from noka_bff.config import FALLBACK_MODE_TOOLS_DISABLED
from noka_bff.services.guardrails_client import GuardrailsUnavailableError
from noka_bff.services.ogx_client import (
    EVENT_RETRIEVED_CONTEXTS,
    OgxGenerationError,
    OgxIncompleteError,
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
# Internal stream marker (never forwarded to clients): the model completed
# without visible answer text, so the terminal event must carry
# EVAL_POLICY_REFUSAL instead of EVAL_OK.
EVENT_MODEL_REFUSAL = "model_refusal"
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
# The model finished its response without visible answer text (a
# refusal-shaped completion — gpt-oss can end in the analysis channel with no
# final answer). Evaluation requests record this as a policy_refusal outcome so
# the quality gate scores it; human users never reach this reply — the
# production path degrades to FALLBACK_REPLY instead (see _response_events).
REFUSAL_REPLY = (
    "I could not produce a grounded answer for this question from the "
    "knowledge base. Please try rephrasing the question, or consult the "
    "NOC runbooks directly."
)
# Pre-generation retrieval gate reply: the corpus has no coverage for the
# question (top retrieved chunk below the MIN_RELEVANCE floor), so the
# model is never asked. Distinct from REFUSAL_REPLY, which the model earns
# after being given the chance to answer.
NOT_DOCUMENTED_REPLY = (
    "The NOC runbooks available to me do not cover that question, so I "
    "cannot answer it from the knowledge base. Try rephrasing the "
    "question, or consult the runbook index directly."
)
CITATION_TEXT_FIELDS = ("filename", "quote")
REDACTED = "[REDACTED]"
# Passages retrieved for the tools-disabled retry: generous enough to cover
# a multi-incident answer, small enough to keep the injected prompt bounded.
DEGRADED_SEARCH_TOP_K = 8
# Sampling overrides on the tools-disabled retry: lowering reasoning effort
# and nudging temperature breaks deterministic analysis-channel loops even
# when tools are already absent.
DEGRADED_RETRY_REASONING_EFFORT = "low"
DEGRADED_RETRY_TEMPERATURE = 0.3
# Grounding clause appended to the system message on the degraded retry:
# the model must answer from the injected passages (citing each by its
# file_id marker) instead of re-entering the tool loop.
DEGRADED_GROUNDING = (
    "Passages retrieved from the NOC runbooks for the user's question:\n\n"
    "{passages}\n\n"
    "Answer the user's question now, using these passages where they apply. "
    "Cite each passage you use by writing its <|file_id|> marker, and do "
    "not call any tools."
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

    # Process-wide trigger count of the degraded retry — the log line carries
    # it so the mitigation's firing rate is measurable from oc logs.
    degraded_retries_fired = 0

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

        gate_reply = await self._retrieval_gate_reply(message)
        if gate_reply is not None:
            for event in self._terminal_reply(checks, gate_reply, eval_request_id, EVAL_OK):
                yield event
            return

        assistant_text, citations = [], []
        status = EVAL_OK
        stream = self._keepalive_wrapped(
            self._response_events(self._messages(session_id), eval_request_id)
        )
        async with aclosing(stream):
            async for event in stream:
                if event["type"] == EVENT_DELTA:
                    assistant_text.append(event["text"])
                elif event["type"] == EVENT_CITATIONS:
                    citations.extend(event["citations"])
                elif event["type"] == EVENT_MODEL_REFUSAL:
                    status = EVAL_POLICY_REFUSAL
                    continue
                yield event
        if assistant_text:
            answer = {
                "role": ROLE_ASSISTANT,
                "content": "".join(assistant_text),
                "citations": citations,
            }
            self._sessions.append(self._owner, session_id, answer)
        yield _done_event(checks, self._settings.ogx_model, eval_request_id, status)

    async def _retrieval_gate_reply(self, message: str) -> str | None:
        """Pre-generation off-corpus gate: None proceeds to the model.

        Calibrated against the live corpus (2026-12-16): off-corpus
        questions retrieve weak chunks (~0.66 normalized) while topical
        ones clear ~0.85, so a floor of 0.75 answers them as not
        documented without a model call. Topical-but-uncovered questions
        pass the gate — those need claim grounding, not a retrieval floor.
        """
        threshold = getattr(self._settings, "min_relevance", None)
        if threshold is None:
            return None
        try:
            chunks = await self._ogx.search(query=message, top_k=1)
        except OgxUnavailableError:
            # Fail open: a search outage must not block chat.
            logger.warning("retrieval gate skipped: search unavailable")
            return None
        top_score = chunks[0]["score"] if chunks else None
        if top_score is None or top_score < threshold:
            logger.info(
                "retrieval gate fired: top relevance %s below floor %s",
                top_score,
                threshold,
            )
            return NOT_DOCUMENTED_REPLY
        return None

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
            answer, citations, contexts = await self._collected_reply(messages, eval_request_id)
            if not answer.strip():
                if not eval_request_id:
                    # Production chat never publishes an empty assistant turn:
                    # degrade the request instead.
                    raise OgxGenerationError("OGX completed without a visible answer")
                # Both attempts finished without visible answer text — a
                # refusal-shaped completion. Publish the standard refusal
                # reply and mark the request so the terminal event carries
                # policy_refusal: the quality gate scores the outcome instead
                # of the collection leg retrying it to death (2026-12-11: the
                # tuned candidate did this deterministically on RAG fixture
                # noc-005 after its file_search results, and the leg failed
                # 3/3 draws despite healthy infrastructure).
                logger.warning(
                    "OGX completed without a visible answer (request=%s); "
                    "recording a refusal for scoring",
                    eval_request_id,
                )
                yield {"type": EVENT_DELTA, "text": REFUSAL_REPLY}
                # Retrieval telemetry survives the refusal: the rag-up
                # probe proves stack readiness from it, and the collected
                # row keeps the passages the model refused to answer on
                # (empty when it refused before searching).
                yield {
                    "type": EVENT_EVAL_EVIDENCE,
                    "request_id": eval_request_id,
                    "retrieved_contexts": [
                        _redact_sensitive_data(context) for context in (contexts or [])
                    ],
                }
                yield {"type": EVENT_MODEL_REFUSAL}
                return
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

    @staticmethod
    def _approve_contexts(contexts: list[str] | None) -> list[str]:
        if contexts is None:
            raise OgxUnavailableError("OGX returned no evaluation retrieval telemetry")
        return [_redact_sensitive_data(context) for context in contexts]

    async def _collected_reply(
        self, messages: list[dict], eval_request_id: str | None
    ) -> tuple[str, list[dict], list[str] | None]:
        """Buffered generation with one retry for transient failures.

        Retries both a failed generation (stream error / response failed) and
        a refusal-shaped completion that ends without visible answer text —
        empty output is occasionally transient, never publishable. A second
        empty result is handled by the caller (policy_refusal for evaluation
        requests, degradation otherwise)."""

        try:
            answer, citations, contexts = await self._collect_output(messages, eval_request_id)
        except OgxGenerationError as error:
            logger.info("Retrying failed OGX generation before publishing any reply: %s", error)
            return await self._fallback_retry(messages, eval_request_id, reason="generation failed")
        if not answer.strip():
            return await self._fallback_retry(messages, eval_request_id, reason="empty completion")
        return answer, citations, contexts

    async def _fallback_retry(
        self, messages: list[dict], eval_request_id: str | None, *, reason: str
    ) -> tuple[str, list[dict], list[str] | None]:
        """Second attempt after a failed or refusal-shaped first attempt.

        An identical retry is pointless against a deterministic loop
        (tool-budget exhaustion rambling to the output cap — 4/4 empty on
        the reproducing fixture) and re-rolls the same dice against the
        served checkpoint's intermittent empty-argument tool calls, which
        crash OGX's tool executor (APPENG-7375). When the fallback knob
        arms a mode, the retry carries knobs that break the loop instead:
        tools_disabled answers from pre-retrieved passages with no tools in
        the request, so the tool executor never runs. "" keeps the
        historical identical retry."""
        mode = getattr(self._settings, "empty_completion_fallback", "")
        if mode != FALLBACK_MODE_TOOLS_DISABLED:
            # Warning level: nothing configures the app logger, so INFO
            # records never reach oc logs (uvicorn's log_level only
            # configures uvicorn's own loggers). Worst case doubles the
            # request — ~2 min per analysis-channel ramble to the token cap
            # — acceptable for a single-user deployment; revisit if that
            # changes.
            logger.warning("OGX %s on the first attempt; retrying once identically", reason)
            return await self._collect_output(messages, eval_request_id)
        return await self._tools_disabled_retry(messages, eval_request_id, reason=reason)

    async def _tools_disabled_retry(
        self, messages: list[dict], eval_request_id: str | None, *, reason: str
    ) -> tuple[str, list[dict], list[str] | None]:
        """Degraded second chance: answer from retrieved context, no tools.

        The tool-exhaustion loop cannot re-trigger when the file_search tool
        is absent from the request: retrieve the passages ourselves, inject
        them into the prompt (with their file_id markers so the model can
        cite them), and ask for the final answer. A retrieval outage disarms
        the fallback — the identical retry is the best remaining second
        chance."""
        query = next(
            (message["content"] for message in reversed(messages) if message["role"] == ROLE_USER),
            "",
        )
        try:
            passages = await self._ogx.search_passages(query=query, top_k=DEGRADED_SEARCH_TOP_K)
        except OgxUnavailableError:
            logger.warning(
                "%s fallback disarmed: retrieval unavailable; retrying identically", reason
            )
            return await self._collect_output(messages, eval_request_id)
        ChatService.degraded_retries_fired += 1
        logger.warning(
            "OGX %s on the first attempt; degraded retry #%d "
            "(mode=tools_disabled, passages=%d, request=%s)",
            reason,
            ChatService.degraded_retries_fired,
            len(passages),
            eval_request_id,
        )
        grounded = _with_degraded_grounding(messages, passages)
        answer, citations, contexts = await self._collect_output(
            grounded,
            eval_request_id,
            disable_tools=True,
            reasoning_effort=DEGRADED_RETRY_REASONING_EFFORT,
            temperature=DEGRADED_RETRY_TEMPERATURE,
        )
        if answer.strip():
            citations = _passage_enriched_citations(citations, passages)
        if eval_request_id and not contexts:
            # The degraded completion carries no file_search telemetry; the
            # injected passages are the retrieval evidence.
            contexts = [passage["text"] for passage in passages]
        return answer, citations, contexts

    async def _collect_output(
        self,
        messages: list[dict],
        eval_request_id: str | None,
        *,
        disable_tools: bool = False,
        reasoning_effort: str | None = None,
        temperature: float | None = None,
    ) -> tuple[str, list[dict], list[str] | None]:
        fragments: list[str] = []
        citations: list[dict] = []
        contexts: list[str] | None = None
        output_bytes = 0
        stream_kwargs: dict = {
            "include_eval_evidence": bool(eval_request_id),
            "disable_tools": disable_tools,
        }
        if reasoning_effort is not None:
            stream_kwargs["reasoning_effort"] = reasoning_effort
        if temperature is not None:
            stream_kwargs["temperature"] = temperature
        stream = self._ogx.stream_chat(messages, **stream_kwargs)
        async with aclosing(stream):
            try:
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
            except OgxIncompleteError as error:
                # The server deliberately ended the response without an
                # answer (accumulated-budget/length/iteration cut, or a
                # truncated tool-call stream that OGX hands back as a
                # client-side call). Salvage the collection as an empty
                # answer: the caller's retry-then-refusal (evaluation) /
                # retry-then-degradation (production) flow decides what it
                # means. Transport and stream failures keep raising and stay
                # infra-fatal.
                logger.info("OGX ended the response without completing it: %s", error)
                return "", citations, contexts
        # An empty answer is NOT an error here: the caller (_collected_reply /
        # _response_events) retries it once and then either records a
        # policy_refusal (evaluation) or degrades the request (production).
        return "".join(fragments), citations, contexts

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
        # The terminal event is intentionally terse on the wire; log the
        # cause here so a failing request is diagnosable from the BFF log
        # alone (the 2026-12-10 eval outage was a black box without this).
        logger.warning(
            "chat request ended by %s: %s (request=%s)",
            type(error).__name__,
            error,
            eval_request_id,
        )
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


def _with_degraded_grounding(messages: list[dict], passages: list[dict]) -> list[dict]:
    """Append the retrieved-passages grounding clause to the system message.

    Mirrors the follow-up grounding build in ogx_client: the clause rides the
    first system message (creating one when absent) instead of a new turn,
    so the request shape stays what OGX already accepts."""
    blocks = [
        f"<|{passage['file_id']}|> {passage['filename']}\n{passage['text']}" for passage in passages
    ]
    clause = DEGRADED_GROUNDING.format(passages="\n\n".join(blocks))
    if messages and messages[0]["role"] == "system":
        system = {**messages[0], "content": f"{messages[0]['content']}\n\n{clause}"}
        return [system, *messages[1:]]
    return [{"role": "system", "content": clause}, *messages]


def _passage_enriched_citations(citations: list[dict], passages: list[dict]) -> list[dict]:
    """Backfill citation cards from the injected passages.

    With tools disabled the completed response carries no file_search
    results, so cards the model cited by marker would render without a
    filename, quote, or score. The injected passages (keyed by file_id)
    supply them. When the model answers without emitting any file_id
    markers, attach hedged (consulted=True) cards for the injected
    passages so the user still sees which runbooks grounded the answer."""
    if not citations and passages:
        seen_keys: set[str] = set()
        fallback: list[dict] = []
        for passage in passages:
            file_id = passage.get("file_id")
            if not file_id:
                continue
            dedup_key = passage.get("filename") or file_id
            if dedup_key in seen_keys:
                continue
            seen_keys.add(dedup_key)
            fallback.append(
                _safe_citation(
                    {
                        "file_id": file_id,
                        "filename": passage.get("filename"),
                        "quote": passage.get("text"),
                        "score": passage.get("score"),
                        "consulted": True,
                    }
                )
            )
        return fallback

    passages_by_id = {passage["file_id"]: passage for passage in passages}
    for citation in citations:
        passage = passages_by_id.get(citation["file_id"])
        if passage is None:
            continue
        citation["filename"] = citation["filename"] or passage["filename"]
        citation["quote"] = citation["quote"] or passage["text"]
        if citation["score"] is None:
            citation["score"] = passage["score"]
    return citations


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
    # Keep the [n] anchor the BFF stamped (when present): the UI needs it
    # to leave unannotated anchors unbound instead of shifting them onto
    # the next citation card.
    anchor = citation.get("anchor")
    if type(anchor) is not int or anchor < 1:
        anchor = None
    # All [n] anchors stamped for the document's chunks bind to its card.
    raw_anchors = citation.get("anchors")
    anchors = (
        sorted({a for a in raw_anchors if type(a) is int and a >= 1})
        if isinstance(raw_anchors, list)
        else []
    )
    if anchor is not None and anchor not in anchors:
        anchors = sorted(set(anchors) | {anchor})
    # The hedged "may also relate" flag survives sanitization: the UI needs
    # it to keep un-cited retrieved files out of the numbered card list.
    consulted = bool(citation.get("consulted"))
    return {
        "file_id": file_id,
        **text_fields,
        "score": score,
        "anchor": anchor,
        "anchors": anchors,
        "consulted": consulted,
    }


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
