"""Async client for OGX (OpenAI-compatible Responses API + vector search).

All retrieval and generation goes through OGX — the BFF never contacts
pgvector or the embedding model directly.
"""

import json
import math
import re
import time
from collections.abc import AsyncGenerator
from contextlib import aclosing

import httpx

EVENT_OUTPUT_TEXT_DELTA = "response.output_text.delta"
EVENT_COMPLETED = "response.completed"
EVENT_RESPONSE_FAILED = "response.failed"
EVENT_RESPONSE_INCOMPLETE = "response.incomplete"
EVENT_ERROR = "error"
SSE_DATA_PREFIX = "data: "
SSE_DONE_SENTINEL = "data: [DONE]"
FILE_SEARCH_TOOL_TYPE = "file_search"
FILE_SEARCH_CALL_TYPE = "file_search_call"
# Ask /v1/responses to return the retrieved passages (file_id, filename,
# score, text) on the completed response — annotations alone omit the
# relevance score and usually the quote.
FILE_SEARCH_RESULTS_INCLUDE = "file_search_call.results"
# Historical default for max_tool_calls (see Settings.max_file_search_calls;
# kept for importers/tests). Production renders keep this value unless the
# overlay raises it.
MAX_FILE_SEARCH_CALLS = 1
FOLLOW_UP_GROUNDING = (
    "Answer the latest user message. Use file search for new facts or runbook details. "
    "If the user only asks to reformat or summarize the previous answer, use that answer."
)
EVENT_RETRIEVED_CONTEXTS = "retrieved_contexts"
VECTOR_STORES_PATH = "/v1/vector_stores"
VECTOR_STORE_LIST_PAGE_SIZE = 100
UUID_MARKER_START = "<|"
UUID_MARKER_LENGTH = len("<|00000000-0000-0000-0000-000000000000|>")
# The captured id is the cited chunk's file_id — the model stamps it as a
# <|uuid|> marker, and citation cards are ordered to match the anchors.
UUID_MARKER_PATTERN = re.compile(
    r"<\|(?P<file_id>[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12})\|>", re.IGNORECASE
)
# The OSFT fine-tune sometimes emits a fabricated citation marker: a
# random alphanumeric id in <|...|> that matches no retrieved chunk and
# can never be rendered as a real citation. Observed ids
# are 20-23 base62 chars; real <|uuid|> markers always contain hyphens,
# so pure-alnum ids in this range are safe to strip — plus the space
# that usually precedes the marker.
BOGUS_CITATION_PATTERN = re.compile(r" ?<\|[A-Za-z0-9]{18,32}\|>")
# Truncated tail of the same marker when the stream ends mid-token.
DEAD_MARKER_PATTERN = re.compile(r"<\|[A-Za-z0-9]{18,32}\|?")
# Seeder-stamped filenames carry a chunk suffix
# ("ran/gnb#chunk-0003-1a2b3c4d.md") — strip it so users see the source
# runbook name. Mirrors bootstrap.docling_parse.chunk_filename.
CHUNK_FILENAME_PATTERN = re.compile(
    r"^(?P<source>.+?)[#_]chunk-\d{4}-[0-9a-f]{8}(?P<extension>\.\w+)$"
)


class OgxUnavailableError(Exception):
    """OGX endpoint unreachable or returned a non-200 response."""


class OgxGenerationError(OgxUnavailableError):
    """OGX explicitly failed an in-progress generation."""


class OgxIncompleteError(OgxUnavailableError):
    """OGX deliberately ended the response incomplete.

    The server decided the response cannot continue — accumulated output
    budget exhausted, per-call length cut, iteration ceiling, or a pending
    client-side tool call (a truncated tool-call stream surfaces as an
    unrecognized tool name that ogx returns to the caller). Distinguishable
    from transport failures: evaluation callers score the no-answer outcome
    instead of treating it as a dependency failure (2026-12-11: the tuned
    candidate spends > the accumulated budget on some RAG fixtures and ends
    mid-tool-call; those rows belong in the quality gate, not the leg's
    fatal path)."""


class OgxClient:
    def __init__(self, settings) -> None:
        self._settings = settings
        self._client = httpx.AsyncClient(timeout=settings.model_timeout_seconds)
        self._resolved_store_id: str | None = None
        self._resolved_at: float = 0.0

    async def aclose(self) -> None:
        await self._client.aclose()

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self._settings.ogx_api_key:
            headers["Authorization"] = f"Bearer {self._settings.ogx_api_key}"
        return headers

    def _responses_url(self) -> str:
        return f"{self._settings.ogx_base_url.rstrip('/')}{self._settings.ogx_responses_path}"

    def _vector_stores_url(self) -> str:
        return f"{self._settings.ogx_base_url.rstrip('/')}{VECTOR_STORES_PATH}"

    async def resolve_vector_store_id(self) -> str | None:
        """Id of the configured OGX vector store, resolved by name.

        OGX assigns ids (``vs_<uuid4>``) at creation; the seed job creates
        the store with a fixed name, so the BFF looks it up. An explicit
        ``ogx_vector_store_id`` setting short-circuits the lookup. Returns
        None when the store is absent (seed job not finished yet).

        The name→id mapping is cached for
        ``ogx_vector_store_ttl_seconds``: a re-seed recreates the store
        under a new id, and serving the stale id forever would break
        retrieval until a BFF restart.
        """
        if self._settings.ogx_vector_store_id:
            return self._settings.ogx_vector_store_id
        if self._resolved_store_id and not self._resolution_expired():
            return self._resolved_store_id
        params: dict = {"limit": VECTOR_STORE_LIST_PAGE_SIZE}
        while True:
            response = await self._client.get(
                self._vector_stores_url(), params=params, headers=self._headers()
            )
            if response.status_code != httpx.codes.OK:
                raise OgxUnavailableError(f"OGX responded HTTP {response.status_code}")
            page = response.json()
            for store in page.get("data", []):
                if store.get("name") == self._settings.ogx_vector_store_name:
                    self._resolved_store_id = store["id"]
                    self._resolved_at = time.monotonic()
                    return self._resolved_store_id
            after = page.get("next_page")
            if not after or not page.get("has_more"):
                return None
            params["after"] = after

    def _resolution_expired(self) -> bool:
        return (time.monotonic() - self._resolved_at) >= (
            self._settings.ogx_vector_store_ttl_seconds
        )

    def _invalidate_resolved_store_id(self) -> None:
        """Drop the cached id so the next use re-resolves it by name."""
        self._resolved_store_id = None
        self._resolved_at = 0.0

    async def vector_store_ready(self) -> bool:
        """True when the configured vector store exists and is reachable."""
        try:
            return await self.resolve_vector_store_id() is not None
        except (OgxUnavailableError, httpx.HTTPError):
            return False

    def _request_body(
        self,
        messages: list[dict],
        vector_store_id: str | None,
        disable_tools: bool = False,
        *,
        reasoning_effort: str | None = None,
        temperature: float | None = None,
    ) -> dict:
        body: dict = {
            "model": self._settings.ogx_model,
            "input": messages,
            "stream": True,
            # Explicit budget: OGX derives the completion cap as budget minus
            # prompt tokens, so the server-side default (4096) goes negative
            # once file-search results inflate the prompt.
            "max_output_tokens": self._settings.ogx_max_output_tokens,
        }
        effective_reasoning_effort = (
            reasoning_effort
            if reasoning_effort is not None
            else self._settings.ogx_reasoning_effort
        )
        if effective_reasoning_effort:
            body["reasoning"] = {"effort": effective_reasoning_effort}
        if self._settings.ogx_verbosity:
            body["text"] = {"verbosity": self._settings.ogx_verbosity}
        effective_temperature = (
            temperature
            if temperature is not None
            else getattr(self._settings, "ogx_temperature", None)
        )
        if effective_temperature is not None:
            body["temperature"] = effective_temperature
        # The tools-disabled degraded retry injects the retrieved passages
        # directly (see chat_service._tools_disabled_retry): without the
        # file_search tool the model cannot re-enter the tool-budget
        # exhaustion loop and must answer from the injected context.
        if vector_store_id and not disable_tools:
            file_search_tool: dict = {
                "type": FILE_SEARCH_TOOL_TYPE,
                "vector_store_ids": [vector_store_id],
            }
            # Without max_num_results OGX applies its default result window,
            # which can cut off secondary-domain runbooks on multi-incident
            # questions; unset keeps that default (purely additive knob).
            if (
                max_results := getattr(self._settings, "max_file_search_results", None)
            ) is not None:
                file_search_tool["max_num_results"] = max_results
            body["tools"] = [file_search_tool]
            if any(message["role"] == "assistant" for message in messages):
                body["tool_choice"] = "auto"
                body["input"] = _with_follow_up_grounding(messages)
            else:
                body["tool_choice"] = {"type": FILE_SEARCH_TOOL_TYPE}
            body["max_tool_calls"] = self._settings.max_file_search_calls
            # Without this the completed response carries only bare
            # annotations — no passage scores, usually no quotes.
            body["include"] = [FILE_SEARCH_RESULTS_INCLUDE]
        # OGX's moderation opt-in routes output through the input topic gate.
        # The BFF explicitly checks user input and redacts completed output.
        return body

    async def stream_chat(
        self,
        messages: list[dict],
        *,
        include_eval_evidence: bool = False,
        disable_tools: bool = False,
        reasoning_effort: str | None = None,
        temperature: float | None = None,
    ) -> AsyncGenerator[dict, None]:
        """Yield parsed events from OGX ``/v1/responses``.

        Yields ``{"type": "delta", "text": ...}`` for token deltas and
        ``{"type": "citations", "citations": [...]}`` once the response
        completes. Raises OgxUnavailableError on connection or HTTP failure.
        """
        try:
            vector_store_id = await self.resolve_vector_store_id()
        except (OgxUnavailableError, httpx.HTTPError):
            vector_store_id = None
        if include_eval_evidence and not vector_store_id:
            raise OgxUnavailableError("OGX vector store is unavailable for evaluation")
        try:
            async with aclosing(
                self._stream_with_store_retry(
                    messages,
                    vector_store_id,
                    include_eval_evidence,
                    disable_tools,
                    reasoning_effort=reasoning_effort,
                    temperature=temperature,
                )
            ) as events:
                async for event in events:
                    yield event
        except httpx.HTTPError as error:
            raise OgxUnavailableError(f"OGX unreachable: {error}") from error
        except (ValueError, AttributeError, TypeError) as error:
            raise OgxUnavailableError("OGX returned an invalid response stream") from error

    async def _stream_with_store_retry(
        self,
        messages: list[dict],
        vector_store_id: str | None,
        include_eval_evidence: bool,
        disable_tools: bool,
        *,
        reasoning_effort: str | None = None,
        temperature: float | None = None,
    ) -> AsyncGenerator[dict, None]:
        can_retry = bool(vector_store_id and not self._settings.ogx_vector_store_id)
        while True:
            async with self._client.stream(
                "POST",
                self._responses_url(),
                json=self._request_body(
                    messages,
                    vector_store_id,
                    disable_tools,
                    reasoning_effort=reasoning_effort,
                    temperature=temperature,
                ),
                headers=self._headers(),
            ) as response:
                if response.status_code != httpx.codes.NOT_FOUND or not can_retry:
                    if response.status_code != httpx.codes.OK:
                        raise OgxUnavailableError(f"OGX responded HTTP {response.status_code}")
                    async with aclosing(self._parse_sse(response, include_eval_evidence)) as events:
                        async for event in events:
                            yield event
                    return
            if self._resolved_store_id == vector_store_id:
                self._invalidate_resolved_store_id()
            vector_store_id = await self._required_store_id()
            can_retry = False

    async def _parse_sse(
        self, response: httpx.Response, include_eval_evidence: bool = False
    ) -> AsyncGenerator[dict, None]:
        pending_text = ""
        has_text = False
        # Cited file_id -> [n] anchor number, in order of first appearance.
        # Per-stream state, so concurrent chats number anchors independently.
        anchors: dict[str, int] = {}
        async for line in response.aiter_lines():
            if not line.startswith(SSE_DATA_PREFIX) or line == SSE_DONE_SENTINEL:
                continue
            payload = json.loads(line[len(SSE_DATA_PREFIX) :])
            event_type = payload.get("type", "")
            if event_type == EVENT_OUTPUT_TEXT_DELTA:
                text, pending_text = _convert_uuid_markers(
                    pending_text + payload.get("delta", ""), anchors
                )
                if text:
                    has_text = has_text or bool(text.strip())
                    yield {"type": "delta", "text": text}
            elif event_type == EVENT_COMPLETED:
                completed = payload.get("response", {})
                if self._settings.guardrails_enabled:
                    _validate_completed_response(completed)
                    if not has_text and not pending_text.strip():
                        text = _completed_assistant_text(completed)
                        if text:
                            yield {"type": "delta", "text": _substitute_anchors(text, anchors)}
                if pending_text:
                    flushed = _flush_pending(pending_text)
                    pending_text = ""
                    if flushed:
                        yield {"type": "delta", "text": flushed}
                citations = extract_citations(completed, list(anchors))
                if citations:
                    yield {"type": "citations", "citations": citations}
                if include_eval_evidence:
                    yield {
                        "type": EVENT_RETRIEVED_CONTEXTS,
                        "contexts": _retrieved_contexts(completed),
                    }
                if self._settings.guardrails_enabled:
                    return
            elif event_type == EVENT_RESPONSE_INCOMPLETE and self._settings.guardrails_enabled:
                response = payload.get("response") or {}
                reason = response.get("incomplete_reason") or "unknown"
                raise OgxIncompleteError(f"OGX response did not complete ({reason})")
            elif event_type == EVENT_RESPONSE_FAILED:
                # Server-side generation failure after the stream opened —
                # surface it so chat degrades instead of an empty answer.
                error = payload.get("response", {}).get("error") or {}
                raise OgxGenerationError(
                    f"OGX response failed: {error.get('message') or 'unknown error'}"
                )
            elif event_type == EVENT_ERROR:
                # Request-level failures (e.g. unknown model) arrive as error
                # events inside an HTTP-200 stream.
                raise OgxGenerationError(f"OGX stream error: {payload.get('message', 'unknown')}")
        if self._settings.guardrails_enabled:
            raise OgxUnavailableError("OGX closed the stream before response completion")
        if pending_text:
            flushed = _flush_pending(pending_text)
            if flushed:
                yield {"type": "delta", "text": flushed}

    async def search(self, query: str, top_k: int) -> list[dict]:
        """Vector search over the configured OGX vector store.

        Raises OgxUnavailableError when the store is not resolvable (seed
        job not finished) or OGX is unreachable — callers degrade gracefully.

        A 404 means the cached store id went stale (the store was deleted
        and re-created by a re-seed): the id is invalidated, re-resolved by
        name, and the search retried once before failing.
        """
        return normalize_chunks(await self._search_results(query, top_k))

    async def search_passages(self, query: str, top_k: int) -> list[dict]:
        """Passage-shaped search results: ``{file_id, filename, score, text}``.

        The empty-completion fallback injects these into the prompt (the
        ``<|file_id|>`` marker lets the model cite each passage) and
        backfills the citation cards, which have no file_search results to
        draw on when tools are disabled. Results without a file_id cannot
        be cited and are dropped.
        """
        return [
            {
                "file_id": result["file_id"],
                "filename": _passage_display_filename(result) or result["file_id"],
                "score": _relevance_score(result.get("score")),
                "text": _chunk_text(result),
            }
            for result in await self._search_results(query, top_k)
            if result.get("file_id")
        ]

    async def _search_results(self, query: str, top_k: int) -> list[dict]:
        """Raw ``/search`` data, with the stale-id 404 re-resolve retry."""
        vector_store_id = await self._required_store_id()
        response = await self._post_search(vector_store_id, query, top_k)
        # An explicitly configured id cannot be re-resolved by name, so a
        # 404 there fails straight through.
        if response.status_code == httpx.codes.NOT_FOUND and not self._settings.ogx_vector_store_id:
            self._invalidate_resolved_store_id()
            vector_store_id = await self._required_store_id()
            response = await self._post_search(vector_store_id, query, top_k)
        if response.status_code != httpx.codes.OK:
            raise OgxUnavailableError(f"OGX responded HTTP {response.status_code}")
        return response.json().get("data", [])

    async def _required_store_id(self) -> str:
        vector_store_id = await self.resolve_vector_store_id()
        if not vector_store_id:
            raise OgxUnavailableError(
                f"vector store '{self._settings.ogx_vector_store_name}' not found"
            )
        return vector_store_id

    async def _post_search(self, vector_store_id: str, query: str, top_k: int) -> httpx.Response:
        body = {"query": query, "max_num_results": top_k}
        url = f"{self._vector_stores_url()}/{vector_store_id}/search"
        try:
            return await self._client.post(url, json=body, headers=self._headers())
        except httpx.HTTPError as error:
            raise OgxUnavailableError(f"OGX unreachable: {error}") from error


def _with_follow_up_grounding(messages: list[dict]) -> list[dict]:
    if messages[0]["role"] == "system":
        system = {**messages[0], "content": f"{messages[0]['content']}\n\n{FOLLOW_UP_GROUNDING}"}
        return [system, *messages[1:]]
    return [{"role": "system", "content": FOLLOW_UP_GROUNDING}, *messages]


def _convert_uuid_markers(text: str, anchors: dict[str, int]) -> tuple[str, str]:
    """Replace complete ``<|uuid|>`` markers with ``[n]`` anchors.

    The model cites passages by stamping the retrieved chunk's file_id as
    a ``<|uuid|>`` marker; converting (not stripping) them lets the UI
    render inline reference anchors. Fabricated ``<|[A-Za-z0-9]{20}|>``
    markers map to nothing and are stripped instead. Returns the visible
    text plus a trailing suffix that may complete into a marker in the
    next delta (markers can split across stream deltas).
    """
    # Strip complete bogus markers first: without this, a bogus marker at
    # the end of the text would be mistaken for an in-progress marker and
    # held in the suffix (then flushed raw at stream end).
    text = BOGUS_CITATION_PATTERN.sub("", text)
    # Find the suffix before substituting complete markers so text on
    # either side of a marker cannot turn into a new marker across deltas.
    marker_start = text.rfind(UUID_MARKER_START[0])
    if marker_start != -1:
        suffix = text[marker_start:]
        if len(suffix) < UUID_MARKER_LENGTH and (
            UUID_MARKER_START.startswith(suffix) or suffix.startswith(UUID_MARKER_START)
        ):
            return _substitute_anchors(text[:marker_start], anchors), suffix
    return _substitute_anchors(text, anchors), ""


def _substitute_anchors(text: str, anchors: dict[str, int]) -> str:
    """Anchor numbers are keyed by the marker's inner file_id, 1-based."""
    # Also covers the no-streamed-text fallback (_completed_assistant_text),
    # which never passes through _convert_uuid_markers.
    text = BOGUS_CITATION_PATTERN.sub("", text)

    def to_anchor(match: re.Match) -> str:
        file_id = match.group("file_id")
        if file_id not in anchors:
            anchors[file_id] = len(anchors) + 1
        return f"[{anchors[file_id]}]"

    return UUID_MARKER_PATTERN.sub(to_anchor, text)


def _flush_pending(pending: str) -> str:
    """Final stream tail: drop a truncated fabricated marker, keep the rest.

    Once the stream ends, a partial ``<|[A-Za-z0-9]{20}`` tail can no
    longer complete into anything meaningful — but shorter fragments stay
    untouched (``Keep <|example`` may yet be ordinary text).
    """
    if DEAD_MARKER_PATTERN.fullmatch(pending):
        return ""
    return pending


def _validate_completed_response(response: object) -> None:
    if not isinstance(response, dict) or not response:
        raise OgxUnavailableError("OGX returned an invalid completion")
    if response.get("status", "completed") != "completed":
        raise OgxUnavailableError("OGX response did not complete")
    if "output" in response and not isinstance(response["output"], list):
        raise OgxUnavailableError("OGX returned invalid completed output")
    if "status" not in response and "output" not in response:
        raise OgxUnavailableError("OGX returned an invalid completion")


def _completed_assistant_text(response: dict) -> str:
    fields = {"output_text": "text", "refusal": "refusal"}
    pieces = []
    for item in response.get("output", []):
        if item.get("type") != "message" or item.get("role") != "assistant":
            continue
        for part in item.get("content", []):
            field = fields.get(part.get("type"))
            text = part.get(field) if field else None
            if isinstance(text, str) and text.strip():
                pieces.append(text)
    return "\n".join(pieces)


def _retrieved_contexts(completion: dict) -> list[str]:
    output = completion.get("output")
    if not output:
        raise OgxUnavailableError("OGX completion is missing retrieval evidence")
    contexts: list[str] = []
    for response_item in output:
        if response_item.get("type") != FILE_SEARCH_CALL_TYPE:
            continue
        results = response_item.get("results")
        if response_item.get("status", "completed") != "completed" or not isinstance(results, list):
            raise OgxUnavailableError("OGX file search did not return completed evidence")
        for passage in results:
            text = passage.get("text")
            if not isinstance(text, str) or not text.strip():
                raise OgxUnavailableError("OGX returned an invalid retrieved passage")
            contexts.append(text)
    return contexts


def extract_citations(response: dict, marker_ids: list[str] | None = None) -> list[dict]:
    """One citation per source document, from a completed Responses payload.

    Chunks of the same runbook collapse into a single card: the first
    chunk seen (search results are score-ordered) supplies the evidence
    quote and relevance score, and every inline ``[n]`` anchor the BFF
    stamped for any of the document's chunks binds to that card through
    ``anchors`` (``anchor`` keeps the first of them for older clients).
    ``marker_ids`` are the ``<|uuid|>`` markers in anchor order; an
    annotation or a marker makes the document *cited*. A merely
    retrieved document is hedged (``consulted: True``) — the answer may
    draw on it, but a single file may equally be the only one that
    mattered. Nothing retrieved is dropped: every document appears
    exactly once, cited or hedged.
    """
    passages = _passages_by_file_id(response)
    marker_order = {file_id: index for index, file_id in enumerate(marker_ids or [])}
    annotated = _annotations_by_file_id(response)
    documents: dict[str, dict] = {}

    def document_for(file_id: str, annotation: dict | None = None) -> dict:
        passage = passages.get(file_id)
        name = _passage_display_filename(passage) if passage else None
        key = name or (annotation or {}).get("filename") or file_id
        document = documents.get(key)
        if document is None:
            document = {
                "file_id": file_id,
                "filename": name or (annotation or {}).get("filename"),
                "quote": _verified_quote(annotation, passage),
                "score": _relevance_score((passage or {}).get("score")),
                "anchors": [],
                "cited": False,
            }
            documents[key] = document
        if annotation is not None:
            document["cited"] = True
        return document

    # Marker-stamped chunks first: the earliest [n] anchor seeds each
    # document, so the card's evidence is the chunk the model cited first.
    for file_id in marker_order:
        document = document_for(file_id, annotated.get(file_id))
        document["anchors"].append(marker_order[file_id] + 1)
        document["cited"] = True
    for file_id, annotation in annotated.items():
        document_for(file_id, annotation)
    for file_id, _passage in passages.items():
        document_for(file_id, None)

    citations = []
    for document in documents.values():
        anchors = sorted(set(document["anchors"]))
        citations.append(
            {
                "file_id": document["file_id"],
                "filename": document["filename"],
                "quote": document["quote"],
                "score": document["score"],
                "anchor": anchors[0] if anchors else None,
                "anchors": anchors,
                "consulted": not document["cited"],
            }
        )
    # Cited documents first (anchored ones in anchor order), then hedged
    # documents in retrieval order.
    citations.sort(key=lambda c: (c["consulted"], c["anchor"] is None, c["anchor"] or 0))
    return citations


def _quote_in_text(quote: str, text: str) -> bool:
    """Whitespace-insensitive containment: annotation quotes reflow across
    the chunk's line breaks, so compare on collapsed whitespace."""
    return " ".join(quote.split()) in " ".join(text.split())


def _verified_quote(annotation: dict | None, passage: dict | None) -> str | None:
    """The card's evidence text: the model's citation quote only when the
    retrieved chunk actually contains it.

    A quote the chunk cannot support is a fabrication signal — the model
    may cite a document while asserting something it does not say
    (observed live: a "4-hour restoration deadline" quote attached to a
    chunk that only mentions a 4-hour escalation step). Fall back to the
    chunk's own text so every card shows genuine corpus content. Without
    a passage there is nothing to verify against, so the annotation quote
    stands.
    """
    annotation_quote = (annotation or {}).get("quote")
    passage_text = (passage or {}).get("text")
    if annotation_quote and passage_text and not _quote_in_text(annotation_quote, passage_text):
        return passage_text
    return annotation_quote or passage_text


def _relevance_score(raw_score: object) -> float | None:
    """Squash OGX's unbounded BM25 scores into the 0..1 relevance scale.

    OGX file_search scores are BM25 (observed 1.9-4.0 on live queries), not
    the 0..1 similarities the citation schema assumes, so every live score
    used to be nulled by the downstream 0..1 validation and the UI relevance
    badge never rendered. ``1 - exp(-score)`` is monotone and maps any
    non-negative score into 0..1; against the observed live range it reads
    as a confidence level (a mid match ~1.9 -> 0.85, a top match 4.0 -> 0.98)
    instead of underselling retrieved chunks as merely relevant. Anything
    else (strings, negatives, NaN, infinity) carries no relevance meaning
    and drops out.
    """
    if type(raw_score) not in (int, float) or not math.isfinite(raw_score) or raw_score < 0:
        return None
    return 1.0 - math.exp(-raw_score)


def _annotations_by_file_id(response: dict) -> dict[str, dict]:
    """First file_citation annotation per chunk file_id, in output order."""
    annotated: dict[str, dict] = {}
    for item in response.get("output", []):
        if item.get("type") != "message":
            continue
        for part in item.get("content", []):
            for annotation in part.get("annotations", []):
                if annotation.get("type") != "file_citation":
                    continue
                citation = _citation_from_annotation(annotation)
                annotated.setdefault(citation["file_id"], citation)
    return annotated


def _passages_by_file_id(response: dict) -> dict[str, dict]:
    """Index file_search_call results by file_id (first result per file)."""
    passages: dict[str, dict] = {}
    for item in response.get("output", []):
        if item.get("type") != FILE_SEARCH_CALL_TYPE:
            continue
        for result in item.get("results") or []:
            file_id = result.get("file_id")
            if file_id and file_id not in passages:
                passages[file_id] = result
    return passages


def _passage_display_filename(passage: dict) -> str | None:
    """Prefer the runbook source path; fall back to the chunk filename.

    OGX puts a document UUID on the result's top-level ``filename``; the
    human-readable source path lives in ``attributes.source`` (the seeder
    records it per chunk) with the chunk filename as a second choice.
    """
    attributes = passage.get("attributes") or {}
    return _display_filename(
        attributes.get("source") or attributes.get("filename") or passage.get("filename")
    )


def _citation_from_annotation(annotation: dict) -> dict:
    file_citation = annotation.get("file_citation", {})
    return {
        # OGX puts the id on the annotation itself when the nested
        # file_citation object omits it; without the fallback distinct
        # citations collapse to "" and dedupe onto each other.
        "file_id": file_citation.get("file_id") or annotation.get("file_id", ""),
        "filename": _display_filename(file_citation.get("filename") or annotation.get("filename")),
        "quote": file_citation.get("quote") or annotation.get("text"),
        "score": None,
    }


def _display_filename(filename: str | None) -> str | None:
    """Strip the seeder's chunk suffix; plain filenames pass through."""
    if not filename:
        return filename
    match = CHUNK_FILENAME_PATTERN.match(filename)
    if not match:
        return filename
    return f"{match['source']}{match['extension']}"


def _chunk_text(result: dict) -> str:
    """Chunk text from a search result's content parts (file_search_call
    results use a flat text field; /search results wrap it in content)."""
    return "".join(
        part.get("text", "") for part in result.get("content", []) if part.get("type") == "text"
    )


def normalize_chunks(results: list[dict]) -> list[dict]:
    """Normalize OGX vector-store search results to the BFF retrieval schema.

    OGX returns ``data: [{file_id, filename, score, content: [{type: "text",
    text, ...}]}]`` per VectorStoreSearchResponsePage.
    """
    normalized = []
    for result in results:
        normalized.append(
            {
                "content": _chunk_text(result),
                "document_name": _display_filename(result.get("filename")) or result.get("file_id"),
                "score": _relevance_score(result.get("score")),
            }
        )
    return normalized
