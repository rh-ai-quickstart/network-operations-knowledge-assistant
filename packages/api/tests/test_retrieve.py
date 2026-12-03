"""Retrieval endpoint tests."""

import respx
from httpx import Response

# conftest pins OGX_VECTOR_STORE_ID=vs-test, so the id needs no lookup.
SEARCH_URL = "http://ogx-test:8321/v1/vector_stores/vs-test/search"

SEARCH_BODY = {
    "data": [
        {
            "file_id": "file-1",
            "filename": "runbook-bgp-flap.md",
            "score": 0.87,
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
            "score": 0.87,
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
