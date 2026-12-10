"""Network Operations Knowledge Assistant — backend-for-frontend (BFF).

Proxies chat to OGX ``/v1/responses`` with ``file_search`` over the pre-seeded
pgvector store, reports health/readiness, and degrades gracefully when the
serving stack is unreachable. The BFF never contacts pgvector or the embedding
model directly — all retrieval goes through OGX.
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from noka_bff.config import Settings
from noka_bff.routes import chat, health, moderations, retrieve, sessions, status
from noka_bff.services.guardrails_client import GuardrailsClient
from noka_bff.services.ogx_client import OgxClient
from noka_bff.services.sessions import SessionStore
from noka_bff.services.status import create_status_client
from noka_bff.version import __version__


@asynccontextmanager
async def _lifespan(app: FastAPI) -> AsyncIterator[None]:
    yield
    # Close the shared httpx clients; try/finally so a failure closing one
    # does not leak the others' pools.
    try:
        await app.state.ogx.aclose()
    finally:
        try:
            await app.state.status_client.aclose()
        finally:
            await app.state.guardrails.aclose()


def create_app(settings: Settings | None = None) -> FastAPI:
    """Application factory. Settings/session store/OGX client live on app.state."""
    settings = settings or Settings()
    app = FastAPI(
        title="Network Operations Knowledge Assistant BFF",
        version=__version__,
        lifespan=_lifespan,
    )
    app.state.settings = settings
    app.state.sessions = SessionStore(
        max_sessions=settings.max_sessions,
        max_messages=settings.max_history_messages,
    )
    app.state.ogx = OgxClient(settings)
    app.state.guardrails = GuardrailsClient(settings)
    app.state.status_client = create_status_client(settings)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(health.router)
    app.include_router(chat.router)
    app.include_router(moderations.router)
    app.include_router(retrieve.router)
    app.include_router(sessions.router)
    app.include_router(status.router)
    return app


app = create_app()


def build_uvicorn_config(
    app: FastAPI, *, host: str = "0.0.0.0", port: int = 8000
) -> uvicorn.Config:
    """Uvicorn config for the BFF, with proxy-header rewriting disabled.

    ``proxy_headers=False`` is load-bearing for authentication. The app trusts
    ``X-Forwarded-User`` only when the request arrives from the oauth-proxy
    sidecar's loopback hop (see ``services.identity``), and that check reads
    ``request.client``. With uvicorn's default proxy-header handling the trusted
    loopback peer's ``X-Forwarded-For`` rewrites ``request.client`` to the
    upstream UI-nginx pod IP, so every authenticated request would 401. Leaving
    it off keeps ``request.client`` the true socket peer (127.0.0.1 from the
    sidecar) — and an in-cluster caller on any other address cannot forge it.
    """
    return uvicorn.Config(app, host=host, port=port, log_level="info", proxy_headers=False)


def main() -> None:
    uvicorn.Server(build_uvicorn_config(app)).run()
