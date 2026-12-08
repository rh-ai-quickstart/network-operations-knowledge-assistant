"""In-memory Kubernetes API double for unit tests.

``patch_k8s`` swaps ``common.k8s.requests`` for a transport whose
Session answers from a ``FakeK8sServer`` holding plain object dicts —
the same requests-shaped surface (Request.prepare / Session.send /
Response.json) the real client uses, so tests exercise apply/get/delete
end to end without a cluster.
"""

import json
import types

import common.k8s


class FakeRequest:
    """Captures what K8sClient sends; prepare() is an identity stand-in."""

    def __init__(
        self,
        method: str,
        url: str,
        params: dict | None = None,
        headers: dict | None = None,
        data: bytes | None = None,
    ) -> None:
        self.method = method
        self.url = self._url_with_params(url, params or {})
        self.headers = headers or {}
        self.data = data

    def prepare(self) -> "FakeRequest":
        return self

    @staticmethod
    def _url_with_params(url: str, params: dict) -> str:
        if not params:
            return url
        query = "&".join(f"{key}={value}" for key, value in params.items())
        return f"{url}?{query}"


class FakeResponse:
    def __init__(self, status_code: int, payload: dict | None = None, text: str = "") -> None:
        self.status_code = status_code
        self.ok = 200 <= status_code < 300
        self._payload = payload
        self.text = text
        self.content = json.dumps(payload).encode() if payload is not None else b""

    def json(self) -> dict:
        return self._payload


class FakeTransportError(Exception):
    """Stand-in for requests.RequestException (connection-level failure)."""


class FakeSession:
    def __init__(self, server: "FakeK8sServer") -> None:
        self._server = server
        self.closed = False

    def send(
        self, request: FakeRequest, timeout: float | None = None, verify: bool | str = True
    ) -> FakeResponse:
        return self._server.handle(request)

    def close(self) -> None:
        self.closed = True


class FakeK8sServer:
    """Objects dict keyed (kind, name); serves GET/PATCH/DELETE on them."""

    def __init__(self, namespace: str = "noka") -> None:
        self.namespace = namespace
        self.objects: dict[tuple[str, str], dict] = {}
        # Optional hook: the next PATCH fails with this status.
        self.fail_posts_with: int | None = None
        self.requests_seen: list[FakeRequest] = []

    def store(self, *manifests: dict) -> "FakeK8sServer":
        for manifest in manifests:
            self.objects[(manifest["kind"], manifest["metadata"]["name"])] = manifest
        return self

    def handle(self, request: FakeRequest) -> FakeResponse:
        self.requests_seen.append(request)
        kind, name = self._parse_url(request.url)
        if request.method == "GET":
            if (kind, name) in self.objects:
                return FakeResponse(200, self.objects[(kind, name)])
            return FakeResponse(404, text="NotFound")
        if request.method == "PATCH":
            if self.fail_posts_with is not None:
                status, self.fail_posts_with = self.fail_posts_with, None
                return FakeResponse(status, text="Forbidden")
            self.objects[(kind, name)] = json.loads(request.data)
            return FakeResponse(201, self.objects[(kind, name)])
        if request.method == "DELETE":
            if self.objects.pop((kind, name), None) is not None:
                return FakeResponse(200, {})
            return FakeResponse(404, text="NotFound")
        raise AssertionError(f"unexpected {request.method} {request.url}")

    def _parse_url(self, url: str) -> tuple[str, str]:
        # .../namespaces/<ns>/<plural>/<name>[?query] — plural resolved
        # back to Kind so objects key by (kind, name).
        path = url.split("?")[0].rstrip("/")
        segments = path.split("/")
        plural, name = segments[-2], segments[-1]
        for kind, (_group, _version, kind_plural) in common.k8s.KIND_API.items():
            if kind_plural == plural:
                return kind, name
        return plural, name


def patch_k8s(monkeypatch, server: FakeK8sServer) -> None:
    """Point common.k8s's requests at ``server`` for this test."""
    fake_requests = types.SimpleNamespace(
        RequestException=FakeTransportError,
        Request=FakeRequest,
        Session=lambda: FakeSession(server),
    )
    monkeypatch.setattr(common.k8s, "requests", fake_requests)
    monkeypatch.setattr(common.k8s, "_read_file", lambda path: "")
    monkeypatch.setenv("K8S_API_URL", f"https://{server.namespace}-api.example")
    monkeypatch.setenv("K8S_TOKEN", "test-token")
    monkeypatch.setenv("K8S_NAMESPACE", server.namespace)
