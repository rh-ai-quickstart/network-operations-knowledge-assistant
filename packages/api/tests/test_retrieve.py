"""Retrieval endpoint tests."""

import json
import math

import pytest
import respx
from httpx import Response

# conftest pins OGX_VECTOR_STORE_ID=vs-test, so the id needs no lookup.
SEARCH_URL = "http://ogx-test:8321/v1/vector_stores/vs-test/search"
CHECKS_URL = "http://guardrails:8000/v1/checks"

SEARCH_BODY = {
    "data": [
        {
            "file_id": "file-1",
            "filename": "runbook-bgp-flap.md",
            "score": 4.0,
            "content": [{"type": "text", "text": "Dampen the flapping peer for 30 minutes."}],
        }
    ]
}


@respx.mock
def test_retrieve_returns_normalized_chunks(client):
    respx.post(SEARCH_URL).mock(return_value=Response(200, json=SEARCH_BODY))
    response = client.post("/api/retrieve", json={"query": "bgp flap", "top_k": 3})
    assert response.status_code == 200
    body = response.json()
    assert body["deps"] == {"status": "ok"}
    assert body["chunks"] == [
        {
            "content": "Dampen the flapping peer for 30 minutes.",
            "document_name": "runbook-bgp-flap.md",
            "score": pytest.approx(1 - math.exp(-4.0)),
        }
    ]


def test_retrieve_degrades_when_ogx_unreachable(client):
    # No respx route: httpx fails on the unresolvable test host, exercising
    # the transport-error degradation path.
    response = client.post("/api/retrieve", json={"query": "bgp flap"})
    assert response.status_code == 200
    body = response.json()
    assert body["chunks"] == []
    assert body["deps"] == {"status": "degraded", "unavailable": ["ogx"]}


def test_retrieve_degrades_when_vector_store_unconfigured(client):
    client.app.state.settings.ogx_vector_store_id = ""
    client.app.state.settings.ogx_vector_store_name = ""
    response = client.post("/api/retrieve", json={"query": "bgp flap"})
    assert response.status_code == 200
    body = response.json()
    assert body["chunks"] == []
    assert body["deps"] == {"status": "degraded", "unavailable": ["vector-store"]}


@respx.mock
def test_retrieve_degrades_when_store_not_yet_seeded(client):
    # Name configured but the store does not exist yet (seed job pending).
    client.app.state.settings.ogx_vector_store_id = ""
    client.app.state.settings.ogx_vector_store_name = "noc-corpus"
    respx.get("http://ogx-test:8321/v1/vector_stores").mock(
        return_value=Response(200, json={"data": [], "has_more": False})
    )
    response = client.post("/api/retrieve", json={"query": "bgp flap"})
    assert response.status_code == 200
    body = response.json()
    assert body["chunks"] == []
    assert body["deps"] == {"status": "degraded", "unavailable": ["ogx"]}


@respx.mock
def test_guarded_retrieve_blocks_query_before_search(client):
    client.app.state.settings.guardrails_enabled = True
    respx.post(CHECKS_URL).mock(return_value=Response(200, json={"status": "blocked"}))

    response = client.post("/api/retrieve", json={"query": "bgp flap"})

    assert response.status_code == 200
    assert response.json()["chunks"] == []
    assert len(respx.calls) == 1


@respx.mock
def test_guarded_retrieve_withholds_chunks_when_moderation_fails_after_search(client):
    client.app.state.settings.guardrails_enabled = True
    respx.post(SEARCH_URL).mock(return_value=Response(200, json=SEARCH_BODY))
    respx.post(CHECKS_URL).mock(
        side_effect=[Response(200, json={"status": "passed"}), Response(503)]
    )

    response = client.post("/api/retrieve", json={"query": "bgp flap"})

    assert response.status_code == 200
    assert response.json() == {
        "chunks": [],
        "deps": {"status": "degraded", "unavailable": ["guardrails"]},
    }
    assert "Dampen the flapping peer" not in response.text


@respx.mock
def test_guarded_retrieve_reviews_the_snippet_and_its_document_name(client):
    client.app.state.settings.guardrails_enabled = True
    respx.post(SEARCH_URL).mock(return_value=Response(200, json=SEARCH_BODY))

    def approve(request):
        text = json.loads(request.content)["messages"][0]["content"]
        return Response(200, json={"status": "passed", "content": text})

    checks = respx.post(CHECKS_URL).mock(side_effect=approve)

    response = client.post("/api/retrieve", json={"query": "bgp flap"})

    assert response.status_code == 200
    assert response.json()["chunks"][0]["score"] == pytest.approx(1 - math.exp(-4.0))
    output_review = json.loads(checks.calls.last.request.content)["messages"][0]["content"]
    assert output_review == "Dampen the flapping peer for 30 minutes.\nrunbook-bgp-flap.md"
