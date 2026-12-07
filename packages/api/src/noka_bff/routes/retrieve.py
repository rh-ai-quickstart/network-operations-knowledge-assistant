"""Retrieval endpoint exposing OGX vector search for eval tooling.

The RAGAS runner uses this to collect retrieved contexts per question.
Returns HTTP 200 with a degraded envelope when retrieval is unavailable —
eval tooling should treat degraded responses as zero-context, not retry.
"""

from fastapi import APIRouter, Request
from pydantic import ValidationError

from noka_bff.schemas.chat import RetrievedChunk, RetrieveRequest
from noka_bff.services.chat_service import DEP_GUARDRAILS, build_deps
from noka_bff.services.guardrails_client import GuardrailsClient, GuardrailsUnavailableError
from noka_bff.services.ogx_client import OgxUnavailableError

router = APIRouter(prefix="/api")
MAX_RETRIEVAL_REVIEW_CHARS = 64 * 1024


@router.post("/retrieve")
async def retrieve(retrieve_request: RetrieveRequest, request: Request) -> dict:
    app = request.app
    settings = app.state.settings
    checks = {"vector-store": settings.vector_store_configured}
    if not checks["vector-store"]:
        return _retrieve_response([], checks)

    guardrails = app.state.guardrails if settings.guardrails_enabled else None
    try:
        query = retrieve_request.query
        if guardrails is not None:
            query = await guardrails.moderate_text(query)
            if query is None:
                return _retrieve_response([], checks)
        chunks = await app.state.ogx.search(query=query, top_k=retrieve_request.top_k)
        checks["ogx"] = True
        if guardrails is not None and chunks:
            chunks = await _moderate_chunks(guardrails, chunks)
        return _retrieve_response(chunks, checks)
    except GuardrailsUnavailableError:
        checks[DEP_GUARDRAILS] = False
    except OgxUnavailableError:
        checks["ogx"] = False
    return _retrieve_response([], checks)


async def _moderate_chunks(guardrails: GuardrailsClient, chunks: list[dict]) -> list[dict]:
    try:
        public_chunks = [RetrievedChunk.model_validate(chunk) for chunk in chunks]
    except ValidationError as error:
        raise OgxUnavailableError("OGX returned an invalid retrieval chunk") from error
    candidate = "\n".join(
        field for chunk in public_chunks for field in (chunk.content, chunk.document_name or "")
    )
    if len(candidate) > MAX_RETRIEVAL_REVIEW_CHARS:
        raise GuardrailsUnavailableError("retrieval output exceeds the moderation limit")
    # A rewrite of the combined text cannot safely be mapped back to individual chunks.
    if await guardrails.moderate_text(candidate) != candidate:
        return []
    for chunk in public_chunks:
        if chunk.score is not None and not -1 <= chunk.score <= 1:
            chunk.score = None
    return [chunk.model_dump() for chunk in public_chunks]


def _retrieve_response(chunks: list[dict], checks: dict[str, bool]) -> dict:
    return {"chunks": chunks, "deps": build_deps(checks)}
