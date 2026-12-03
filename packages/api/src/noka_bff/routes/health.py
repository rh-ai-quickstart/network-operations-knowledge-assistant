"""Health and readiness probes.

The BFF degrades gracefully when dependencies are unavailable (fallback chat
replies, degraded citations), so readiness always passes — dependency status
is informational.
"""

from fastapi import APIRouter, Request

from noka_bff.version import __version__

router = APIRouter()

SERVICE_NAME = "noka-bff"


@router.get("/health")
async def health() -> dict:
    return {"status": "ok", "service": SERVICE_NAME, "version": __version__}


@router.get("/ready")
async def ready(request: Request) -> dict:
    settings = request.app.state.settings
    checks = {
        "ogx": bool(settings.ogx_base_url),
        "model": bool(settings.ogx_model),
        # Configured by explicit id or by name; the BFF resolves the id
        # by name at runtime.
        "vector-store": settings.vector_store_configured,
    }
    return {"status": "ready", "checks": checks}
