"""Async client for OGX (OpenAI-compatible Responses API + vector search).

All retrieval and generation goes through OGX — the BFF never contacts
pgvector or the embedding model directly.
"""

import json
import re
from collections.abc import AsyncIterator

import httpx

EVENT_OUTPUT_TEXT_DELTA = "response.output_text.delta"
EVENT_COMPLETED = "response.completed"
EVENT_RESPONSE_FAILED = "response.failed"
EVENT_ERROR = "error"
SSE_DATA_PREFIX = "data: "
SSE_DONE_SENTINEL = "data: [DONE]"
FILE_SEARCH_TOOL_TYPE = "file_search"
VECTOR_STORES_PATH = "/v1/vector_stores"
VECTOR_STORE_LIST_PAGE_SIZE = 100
UUID_MARKER_START = "<|"
UUID_MARKER_LENGTH = len("<|00000000-0000-0000-0000-000000000000|>")
UUID_MARKER_PATTERN = re.compile(
    r"<\|[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}\|>", re.IGNORECASE
)
# Seeder-stamped filenames carry a chunk suffix
# ("ran/gnb#chunk-0003-1a2b3c4d.md") — strip it so users see the source
# runbook name. Mirrors bootstrap.docling_parse.chunk_filename.
CHUNK_FILENAME_PATTERN = re.compile(r"^(?P<source>.+)#chunk-\d{4}-[0-9a-f]{8}(?P<extension>\.\w+)$")


class OgxUnavailableError(Exception):
    """OGX endpoint unreachable or returned a non-200 response."""


class OgxClient:
    def __init__(self, settings) -> None:
        self._settings = settings
        self._client = httpx.AsyncClient(timeout=settings.model_timeout_seconds)
        self._resolved_store_id: str | None = None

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
        """
        if self._settings.ogx_vector_store_id:
            return self._settings.ogx_vector_store_id
        if self._resolved_store_id:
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
                    return self._resolved_store_id
            after = page.get("next_page")
            if not after or not page.get("has_more"):
                return None
            params["after"] = after

    async def vector_store_ready(self) -> bool:
        """True when the configured vector store exists and is reachable."""
        try:
            return await self.resolve_vector_store_id() is not None
        except (OgxUnavailableError, httpx.HTTPError):
            return False

    def _request_body(self, messages: list[dict], vector_store_id: str | None) -> dict:
        body: dict = {
            "model": self._settings.ogx_model,
            "input": messages,
            "stream": True,
            # Explicit budget: OGX derives the completion cap as budget minus
            # prompt tokens, so the server-side default (4096) goes negative
            # once file-search results inflate the prompt.
            "max_output_tokens": self._settings.ogx_max_output_tokens,
        }
        if vector_store_id:
            body["tools"] = [
                {
                    "type": FILE_SEARCH_TOOL_TYPE,
                    "vector_store_ids": [vector_store_id],
                }
            ]
        if self._settings.guardrails_enabled:
            # OGX moderates only requests that opt in via this flag; the
            # moderation endpoint itself is server-side config.
            body["guardrails"] = True
        return body

    async def stream_chat(self, messages: list[dict]) -> AsyncIterator[dict]:
        """Yield parsed events from OGX ``/v1/responses``.

        Yields ``{"type": "delta", "text": ...}`` for token deltas and
        ``{"type": "citations", "citations": [...]}`` once the response
        completes. Raises OgxUnavailableError on connection or HTTP failure.
        """
        try:
            vector_store_id = await self.resolve_vector_store_id()
        except (OgxUnavailableError, httpx.HTTPError):
            vector_store_id = None
        try:
            async with self._client.stream(
                "POST",
                self._responses_url(),
                json=self._request_body(messages, vector_store_id),
                headers=self._headers(),
            ) as response:
                if response.status_code != httpx.codes.OK:
                    raise OgxUnavailableError(f"OGX responded HTTP {response.status_code}")
                async for event in self._parse_sse(response):
                    yield event
        except httpx.HTTPError as error:
            raise OgxUnavailableError(f"OGX unreachable: {error}") from error

    async def _parse_sse(self, response: httpx.Response) -> AsyncIterator[dict]:
        pending_text = ""
        async for line in response.aiter_lines():
            if not line.startswith(SSE_DATA_PREFIX) or line == SSE_DONE_SENTINEL:
                continue
            payload = json.loads(line[len(SSE_DATA_PREFIX) :])
            event_type = payload.get("type", "")
            if event_type == EVENT_OUTPUT_TEXT_DELTA:
                text, pending_text = _filter_uuid_markers(pending_text + payload.get("delta", ""))
                if text:
                    yield {"type": "delta", "text": text}
            elif event_type == EVENT_COMPLETED:
                if pending_text:
                    yield {"type": "delta", "text": pending_text}
                    pending_text = ""
                citations = extract_citations(payload.get("response", {}))
                if citations:
                    yield {"type": "citations", "citations": citations}
            elif event_type == EVENT_RESPONSE_FAILED:
                # Server-side generation failure after the stream opened —
                # surface it so chat degrades instead of an empty answer.
                error = payload.get("response", {}).get("error") or {}
                raise OgxUnavailableError(
                    f"OGX response failed: {error.get('message') or 'unknown error'}"
                )
            elif event_type == EVENT_ERROR:
                # Request-level failures (e.g. unknown model) arrive as error
                # events inside an HTTP-200 stream.
                raise OgxUnavailableError(f"OGX stream error: {payload.get('message', 'unknown')}")
        if pending_text:
            yield {"type": "delta", "text": pending_text}

    async def search(self, query: str, top_k: int) -> list[dict]:
        """Vector search over the configured OGX vector store.

        Raises OgxUnavailableError when the store is not resolvable (seed
        job not finished) or OGX is unreachable — callers degrade gracefully.
        """
        vector_store_id = await self.resolve_vector_store_id()
        if not vector_store_id:
            raise OgxUnavailableError(
                f"vector store '{self._settings.ogx_vector_store_name}' not found"
            )
        body = {"query": query, "max_num_results": top_k}
        url = f"{self._vector_stores_url()}/{vector_store_id}/search"
        try:
            response = await self._client.post(url, json=body, headers=self._headers())
        except httpx.HTTPError as error:
            raise OgxUnavailableError(f"OGX unreachable: {error}") from error
        if response.status_code != httpx.codes.OK:
            raise OgxUnavailableError(f"OGX responded HTTP {response.status_code}")
        return normalize_chunks(response.json().get("data", []))


def _filter_uuid_markers(text: str) -> tuple[str, str]:
    """Return visible text and a suffix that may complete in the next delta."""
    # Find the suffix before stripping complete markers so text on either side
    # of a removed marker cannot turn into a new marker across deltas.
    marker_start = text.rfind(UUID_MARKER_START[0])
    if marker_start != -1:
        suffix = text[marker_start:]
        if len(suffix) < UUID_MARKER_LENGTH and (
            UUID_MARKER_START.startswith(suffix) or suffix.startswith(UUID_MARKER_START)
        ):
            return UUID_MARKER_PATTERN.sub("", text[:marker_start]), suffix
    return UUID_MARKER_PATTERN.sub("", text), ""


def extract_citations(response: dict) -> list[dict]:
    """Pull file_citation annotations out of a completed Responses payload."""
    citations: list[dict] = []
    seen: set[tuple[str, str]] = set()
    for item in response.get("output", []):
        if item.get("type") != "message":
            continue
        for part in item.get("content", []):
            for annotation in part.get("annotations", []):
                if annotation.get("type") != "file_citation":
                    continue
                citation = _citation_from_annotation(annotation)
                key = (citation["file_id"], citation.get("quote") or "")
                if key in seen:
                    continue
                seen.add(key)
                citations.append(citation)
    return citations


def _citation_from_annotation(annotation: dict) -> dict:
    file_citation = annotation.get("file_citation", {})
    return {
        "file_id": file_citation.get("file_id", ""),
        "filename": _display_filename(file_citation.get("filename") or annotation.get("filename")),
        "quote": file_citation.get("quote") or annotation.get("text"),
    }


def _display_filename(filename: str | None) -> str | None:
    """Strip the seeder's chunk suffix; plain filenames pass through."""
    if not filename:
        return filename
    match = CHUNK_FILENAME_PATTERN.match(filename)
    if not match:
        return filename
    return f"{match['source']}{match['extension']}"


def normalize_chunks(results: list[dict]) -> list[dict]:
    """Normalize OGX vector-store search results to the BFF retrieval schema.

    OGX returns ``data: [{file_id, filename, score, content: [{type: "text",
    text, ...}]}]`` per VectorStoreSearchResponsePage.
    """
    normalized = []
    for result in results:
        text = "".join(
            part.get("text", "") for part in result.get("content", []) if part.get("type") == "text"
        )
        normalized.append(
            {
                "content": text,
                "document_name": _display_filename(result.get("filename")) or result.get("file_id"),
                "score": result.get("score"),
            }
        )
    return normalized
