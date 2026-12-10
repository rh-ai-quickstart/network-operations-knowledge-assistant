"""OpenShift oauth-proxy identity gating and per-user session isolation."""

import socket
import threading
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx
import uvicorn
from fastapi.testclient import TestClient
from noka_bff import build_uvicorn_config, create_app
from noka_bff.services.identity import (
    ANONYMOUS_USER,
    FORWARDED_USER_HEADER,
    FORWARDED_USERNAME_HEADER,
)

AUTH_ENVIRONMENT = {
    "AUTH_ENABLED": "true",
    "OGX_BASE_URL": "http://ogx-test:8321",
    "OGX_MODEL": "test-model",
    "OGX_VECTOR_STORE_ID": "vs-test",
}
LOOPBACK_CLIENT = ("127.0.0.1", 50000)
EXTERNAL_CLIENT = ("10.128.0.7", 50000)


def auth_client(client_address=LOOPBACK_CLIENT) -> TestClient:
    with patch.dict("os.environ", AUTH_ENVIRONMENT, clear=False):
        from noka_bff import create_app

        app = create_app()
    return TestClient(app, client=client_address)


def user_headers(user: str) -> dict[str, str]:
    return {FORWARDED_USER_HEADER: user}


def test_sessions_are_isolated_between_users():
    alice = auth_client()
    session_id = alice.app.state.sessions.create("alice")
    alice.app.state.sessions.append("alice", session_id, {"role": "user", "content": "R-2003"})

    bob = auth_client()
    assert bob.get("/api/sessions", headers=user_headers("bob")).json() == []
    assert bob.get(f"/api/sessions/{session_id}", headers=user_headers("bob")).status_code == 404
    assert bob.delete(f"/api/sessions/{session_id}", headers=user_headers("bob")).status_code == 404

    # Bob's rejected reads/deletes left Alice's conversation untouched.
    listed = alice.get("/api/sessions", headers=user_headers("alice")).json()
    assert [item["id"] for item in listed] == [session_id]
    fetched = alice.get(f"/api/sessions/{session_id}", headers=user_headers("alice"))
    assert fetched.status_code == 200
    assert fetched.json()["messages"] == [{"role": "user", "content": "R-2003"}]


def test_preferred_username_header_is_the_fallback_identity():
    client = auth_client()
    session_id = client.app.state.sessions.create("noc-user")
    headers = {FORWARDED_USERNAME_HEADER: "noc-user"}
    assert [item["id"] for item in client.get("/api/sessions", headers=headers).json()] == [
        session_id
    ]


def test_loopback_request_without_identity_is_unauthenticated():
    client = auth_client()
    assert client.get("/api/sessions").status_code == 401
    assert client.get("/api/sessions/any").status_code == 401


def test_forwarded_identity_is_ignored_off_the_proxy_hop():
    # A direct in-cluster caller must not impersonate a user by setting the header.
    client = auth_client(client_address=EXTERNAL_CLIENT)
    response = client.get("/api/sessions", headers=user_headers("alice"))
    assert response.status_code == 401


async def test_chat_never_continues_a_session_owned_by_another_user():
    from noka_bff.config import Settings
    from noka_bff.services.chat_service import ChatService
    from noka_bff.services.sessions import SessionStore

    sessions = SessionStore(max_sessions=10, max_messages=10)
    alices_session = sessions.create("alice")
    sessions.append("alice", alices_session, {"role": "user", "content": "private"})

    async def upstream(messages):
        yield {"type": "delta", "text": "answer"}

    service = ChatService(
        settings=Settings(ogx_model="test-model"),
        sessions=sessions,
        ogx=SimpleNamespace(vector_store_ready=AsyncMock(return_value=True), stream_chat=upstream),
        guardrails=SimpleNamespace(),
        owner="bob",
    )
    events = [event async for event in service.stream_chat_events("hi", alices_session)]

    issued = next(event["session_id"] for event in events if event["type"] == "session")
    assert issued != alices_session
    assert sessions.get("alice", alices_session) == [{"role": "user", "content": "private"}]
    assert sessions.get("bob", issued) == [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "answer", "citations": []},
    ]


def test_anonymous_sessions_do_not_leak_into_authenticated_mode(client):
    client.app.state.sessions.create(ANONYMOUS_USER)
    authenticated = auth_client()
    assert authenticated.get("/api/sessions", headers=user_headers("alice")).json() == []


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _get_through_real_server(
    config: uvicorn.Config, path: str, headers: dict[str, str]
) -> httpx.Response:
    """Serve ``config`` on loopback and issue one request through it.

    A real uvicorn server is required here: ``TestClient`` drives the ASGI app
    directly and never runs uvicorn's server-level proxy-header middleware,
    which is the layer this regression is about.
    """
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        deadline = time.monotonic() + 5.0
        while not server.started and time.monotonic() < deadline:
            time.sleep(0.01)
        assert server.started, "uvicorn server did not start"
        return httpx.get(f"http://127.0.0.1:{config.port}{path}", headers=headers, timeout=5.0)
    finally:
        server.should_exit = True
        thread.join(timeout=5.0)


def _authenticated_app():
    with patch.dict("os.environ", AUTH_ENVIRONMENT, clear=False):
        return create_app()


def test_forwarded_identity_resolves_through_the_real_uvicorn_stack():
    # Deployed path: sidecar connects from 127.0.0.1 and forwards the user plus
    # an X-Forwarded-For naming the upstream UI pod. With proxy headers disabled
    # request.client stays the loopback peer, so the user resolves.
    app = _authenticated_app()
    session_id = app.state.sessions.create("alice")
    config = build_uvicorn_config(app, host="127.0.0.1", port=_free_port())
    assert config.proxy_headers is False
    response = _get_through_real_server(
        config,
        "/api/sessions",
        {FORWARDED_USER_HEADER: "alice", "X-Forwarded-For": EXTERNAL_CLIENT[0]},
    )
    assert response.status_code == 200
    assert [item["id"] for item in response.json()] == [session_id]


def test_default_proxy_header_handling_would_401_authenticated_requests():
    # Documents the bug the production config removes: uvicorn's default
    # proxy-header handling rewrites request.client to the forwarded pod IP, so
    # the loopback-only identity check rejects every real request.
    app = _authenticated_app()
    config = uvicorn.Config(
        app, host="127.0.0.1", port=_free_port(), log_level="info", proxy_headers=True
    )
    response = _get_through_real_server(
        config,
        "/api/sessions",
        {FORWARDED_USER_HEADER: "alice", "X-Forwarded-For": EXTERNAL_CLIENT[0]},
    )
    assert response.status_code == 401
