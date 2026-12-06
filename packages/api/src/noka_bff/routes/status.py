"""Services-status endpoint: live probes of the deployment's dependencies."""

from fastapi import APIRouter, Request

from noka_bff.services.status import collect_status

router = APIRouter(prefix="/api")


@router.get("/status")
async def status(request: Request) -> dict:
    return await collect_status(
        request.app.state.settings,
        request.app.state.ogx,
        request.app.state.guardrails,
        request.app.state.status_client,
    )
