"""OgxClient vector-store resolution tests: caching, TTL, 404 invalidation."""

from types import SimpleNamespace

import pytest
import respx
from httpx import Response
from noka_bff.services.ogx_client import OgxClient, OgxUnavailableError

VECTOR_STORES_URL = "http://ogx-test:8321/v1/vector_stores"


def make_settings(**overrides) -> SimpleNamespace:
    settings = dict(
        ogx_base_url="http://ogx-test:8321",
        ogx_responses_path="/v1/responses",
        ogx_model="test-model",
        ogx_vector_store_name="noc-corpus",
        ogx_vector_store_id="",
        ogx_api_key="",
        ogx_max_output_tokens=32768,
        guardrails_enabled=False,
        model_timeout_seconds=60.0,
        ogx_vector_store_ttl_seconds=300.0,
    )
    settings.update(overrides)
    return SimpleNamespace(**settings)


def store_page(store_id: str) -> dict:
    return {"data": [{"id": store_id, "name": "noc-corpus"}], "has_more": False}


@pytest.fixture()
async def make_ogx():
    created: list[OgxClient] = []

    def factory(**settings_overrides) -> OgxClient:
        ogx = OgxClient(make_settings(**settings_overrides))
        created.append(ogx)
        return ogx

    yield factory
    for ogx in created:
        await ogx.aclose()


@respx.mock
async def test_resolve_caches_store_id_within_ttl(make_ogx):
    ogx = make_ogx()
    listing = respx.get(VECTOR_STORES_URL).mock(return_value=Response(200, json=store_page("vs-1")))

    assert await ogx.resolve_vector_store_id() == "vs-1"
    assert await ogx.resolve_vector_store_id() == "vs-1"

    assert listing.call_count == 1


@respx.mock
async def test_resolve_re_resolves_after_ttl_expiry(make_ogx):
    # A re-seed recreates the store under a new id; the BFF must pick it
    # up without a restart once the cached resolution expires.
    ogx = make_ogx()
    listing = respx.get(VECTOR_STORES_URL).mock(
        side_effect=[Response(200, json=store_page("vs-1")), Response(200, json=store_page("vs-2"))]
    )

    assert await ogx.resolve_vector_store_id() == "vs-1"
    ogx._resolved_at -= 301  # rewind past the 300s TTL
    assert await ogx.resolve_vector_store_id() == "vs-2"

    assert listing.call_count == 2


@respx.mock
async def test_search_recovers_from_stale_store_id_on_404(make_ogx):
    ogx = make_ogx()
    listing = respx.get(VECTOR_STORES_URL).mock(
        side_effect=[Response(200, json=store_page("vs-1")), Response(200, json=store_page("vs-2"))]
    )
    stale = respx.post(f"{VECTOR_STORES_URL}/vs-1/search").mock(return_value=Response(404))
    fresh = respx.post(f"{VECTOR_STORES_URL}/vs-2/search").mock(
        return_value=Response(
            200,
            json={
                "data": [
                    {
                        "file_id": "file-1",
                        "filename": "runbook.md",
                        "score": 0.9,
                        "content": [{"type": "text", "text": "chunk text"}],
                    }
                ]
            },
        )
    )

    chunks = await ogx.search("query", top_k=3)

    assert chunks == [{"content": "chunk text", "document_name": "runbook.md", "score": 0.9}]
    assert listing.call_count == 2
    assert stale.call_count == 1
    assert fresh.call_count == 1


@respx.mock
async def test_search_does_not_retry_when_store_id_is_explicit(make_ogx):
    # An explicitly configured id cannot be re-resolved by name; a 404
    # must fail straight through instead of retrying the same id.
    ogx = make_ogx(ogx_vector_store_id="vs-fixed")
    route = respx.post(f"{VECTOR_STORES_URL}/vs-fixed/search").mock(return_value=Response(404))

    with pytest.raises(OgxUnavailableError):
        await ogx.search("query", top_k=3)

    assert route.call_count == 1


@respx.mock
async def test_search_raises_when_refreshed_id_also_404s(make_ogx):
    # The retry happens exactly once: if the re-resolved id still 404s,
    # the search fails rather than looping.
    ogx = make_ogx()
    respx.get(VECTOR_STORES_URL).mock(return_value=Response(200, json=store_page("vs-1")))
    route = respx.post(f"{VECTOR_STORES_URL}/vs-1/search").mock(return_value=Response(404))

    with pytest.raises(OgxUnavailableError):
        await ogx.search("query", top_k=3)

    assert route.call_count == 2
