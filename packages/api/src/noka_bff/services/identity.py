"""Per-request user identity derived from the OpenShift oauth-proxy sidecar.

When ``AUTH_ENABLED`` is false (the default) every request shares one
anonymous identity, so the single-user demo path and the Kind CI E2E behave
exactly as they did before authentication existed. When it is true the BFF
trusts the identity headers only when the request arrives from the proxy's
loopback hop (the sidecar shares the pod network namespace); headers on any
other connection are ignored, so an in-cluster caller cannot impersonate a
user by setting ``X-Forwarded-User``.
"""

from fastapi import HTTPException, Request

ANONYMOUS_USER = "anonymous"
FORWARDED_USER_HEADER = "X-Forwarded-User"
FORWARDED_USERNAME_HEADER = "X-Forwarded-Preferred-Username"
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1"})
UNAUTHENTICATED_DETAIL = "authentication required"


def current_user(request: Request) -> str:
    """Identity for the request; raises 401 when auth is required but unproven."""
    settings = request.app.state.settings
    if not settings.auth_enabled:
        return ANONYMOUS_USER
    user = _trusted_forwarded_user(request)
    if user is None:
        raise HTTPException(status_code=401, detail=UNAUTHENTICATED_DETAIL)
    return user


def _trusted_forwarded_user(request: Request) -> str | None:
    """Forwarded identity, only when the proxy-on-localhost hop vouches for it."""
    if not _from_loopback(request):
        return None
    user = request.headers.get(FORWARDED_USER_HEADER) or request.headers.get(
        FORWARDED_USERNAME_HEADER
    )
    return user or None


def _from_loopback(request: Request) -> bool:
    client = request.client
    return client is not None and client.host in LOOPBACK_HOSTS
