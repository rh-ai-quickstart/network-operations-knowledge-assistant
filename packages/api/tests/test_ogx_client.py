"""OgxClient vector-store resolution tests: caching, TTL, 404 invalidation."""

import json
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
        ogx_reasoning_effort="",
        ogx_verbosity="",
        ogx_temperature=None,
        max_file_search_results=None,
        guardrails_enabled=False,
        model_timeout_seconds=60.0,
        ogx_vector_store_ttl_seconds=300.0,
        max_file_search_calls=1,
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
                        "score": 4.0,
                        "content": [{"type": "text", "text": "chunk text"}],
                    }
                ]
            },
        )
    )

    chunks = await ogx.search("query", top_k=3)

    assert chunks == [{"content": "chunk text", "document_name": "runbook.md", "score": 0.8}]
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


@pytest.mark.parametrize(
    ("explicit_id", "second_status"),
    [("", 200), ("", 404), ("vs-fixed", None)],
)
@respx.mock
async def test_chat_retries_a_stale_store_once(make_ogx, explicit_id, second_status):
    ogx = make_ogx(ogx_vector_store_id=explicit_id)
    listing = respx.get(VECTOR_STORES_URL).mock(
        side_effect=[Response(200, json=store_page("vs-1")), Response(200, json=store_page("vs-2"))]
    )
    responses = [Response(404)]
    if second_status:
        responses.append(
            Response(
                second_status, text='data: {"type":"response.output_text.delta","delta":"ok"}\n'
            )
        )
    route = respx.post("http://ogx-test:8321/v1/responses").mock(side_effect=responses)
    messages = [{"role": "user", "content": "BGP flap?"}]

    if second_status == 200:
        assert [event async for event in ogx.stream_chat(messages)] == [
            {"type": "delta", "text": "ok"},
        ]
    else:
        with pytest.raises(OgxUnavailableError, match="HTTP 404"):
            async for _ in ogx.stream_chat(messages):
                pytest.fail("failed requests must not emit events")
    assert listing.call_count == (0 if explicit_id else 2)
    store_ids = [
        json.loads(call.request.content)["tools"][0]["vector_store_ids"][0] for call in route.calls
    ]
    assert store_ids == ([explicit_id] if explicit_id else ["vs-1", "vs-2"])


@pytest.mark.parametrize(
    ("effort", "expected_field"),
    [("", None), ("low", {"effort": "low"}), ("high", {"effort": "high"})],
)
@respx.mock
async def test_request_body_reasoning_effort(make_ogx, effort, expected_field):
    """The reasoning.effort knob is forwarded when set, omitted when empty."""
    ogx = make_ogx(ogx_reasoning_effort=effort)
    respx.get(VECTOR_STORES_URL).mock(return_value=Response(200, json=store_page("vs-1")))
    route = respx.post("http://ogx-test:8321/v1/responses").mock(
        return_value=Response(
            200, text='data: {"type":"response.output_text.delta","delta":"ok"}\n'
        )
    )
    messages = [{"role": "user", "content": "BGP flap?"}]
    assert [event async for event in ogx.stream_chat(messages)] == [
        {"type": "delta", "text": "ok"},
    ]
    body = json.loads(route.calls.last.request.content)
    assert body.get("reasoning") == expected_field


@pytest.mark.parametrize(
    ("verbosity", "expected_field"),
    [("", None), ("low", {"verbosity": "low"}), ("high", {"verbosity": "high"})],
)
@respx.mock
async def test_request_body_verbosity(make_ogx, verbosity, expected_field):
    """The text.verbosity knob is forwarded when set, omitted when empty."""
    ogx = make_ogx(ogx_verbosity=verbosity)
    respx.get(VECTOR_STORES_URL).mock(return_value=Response(200, json=store_page("vs-1")))
    route = respx.post("http://ogx-test:8321/v1/responses").mock(
        return_value=Response(
            200, text='data: {"type":"response.output_text.delta","delta":"ok"}\n'
        )
    )
    messages = [{"role": "user", "content": "BGP flap?"}]
    assert [event async for event in ogx.stream_chat(messages)] == [
        {"type": "delta", "text": "ok"},
    ]
    body = json.loads(route.calls.last.request.content)
    assert body.get("text") == expected_field


@pytest.mark.parametrize(
    ("temperature", "expected_present", "expected_value"),
    [(None, False, None), (0.0, True, 0.0), (0.3, True, 0.3)],
)
@respx.mock
async def test_request_body_temperature(make_ogx, temperature, expected_present, expected_value):
    """Temperature is forwarded to OGX when configured (including 0.0) and omitted when None."""
    ogx = make_ogx(ogx_temperature=temperature)
    respx.get(VECTOR_STORES_URL).mock(return_value=Response(200, json=store_page("vs-1")))
    route = respx.post("http://ogx-test:8321/v1/responses").mock(
        return_value=Response(
            200, text='data: {"type":"response.output_text.delta","delta":"ok"}\n'
        )
    )
    messages = [{"role": "user", "content": "BGP flap?"}]
    assert [event async for event in ogx.stream_chat(messages)] == [
        {"type": "delta", "text": "ok"},
    ]
    body = json.loads(route.calls.last.request.content)
    assert ("temperature" in body) is expected_present
    assert body.get("temperature") == expected_value


@pytest.mark.parametrize(
    ("max_results", "expected_present", "expected_value"),
    [(None, False, None), (10, True, 10), (50, True, 50)],
)
@respx.mock
async def test_request_body_file_search_max_results(
    make_ogx, max_results, expected_present, expected_value
):
    """The file_search tool carries max_num_results when configured and omits it when unset."""
    ogx = make_ogx(max_file_search_results=max_results)
    respx.get(VECTOR_STORES_URL).mock(return_value=Response(200, json=store_page("vs-1")))
    route = respx.post("http://ogx-test:8321/v1/responses").mock(
        return_value=Response(
            200, text='data: {"type":"response.output_text.delta","delta":"ok"}\n'
        )
    )
    messages = [{"role": "user", "content": "BGP flap?"}]

    assert [event async for event in ogx.stream_chat(messages)] == [
        {"type": "delta", "text": "ok"},
    ]

    tool = json.loads(route.calls.last.request.content)["tools"][0]
    assert tool["type"] == "file_search"
    assert ("max_num_results" in tool) is expected_present
    assert tool.get("max_num_results") == expected_value
