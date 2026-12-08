"""Kubernetes API client tests: URL shapes, apply/get/delete, failures (no cluster)."""

import pytest
from common.k8s import K8sClient, K8sError

from tests.fake_k8s import FakeK8sServer, patch_k8s

NAMESPACE = "noka"


def make_client(
    monkeypatch, server: FakeK8sServer | None = None
) -> tuple[K8sClient, FakeK8sServer]:
    server = server or FakeK8sServer(NAMESPACE)
    patch_k8s(monkeypatch, server)
    return K8sClient(), server


def test_url_uses_group_and_plural_paths(monkeypatch):
    client, _ = make_client(monkeypatch)
    trainjob_url = client._url("TrainJob", "osft-train-r1")
    assert trainjob_url == (
        f"https://{NAMESPACE}-api.example/apis/trainer.kubeflow.org/v1alpha1"
        f"/namespaces/{NAMESPACE}/trainjobs/osft-train-r1"
    )
    configmap_url = client._url("ConfigMap", "run-config")
    assert configmap_url == (
        f"https://{NAMESPACE}-api.example/api/v1/namespaces/{NAMESPACE}/configmaps/run-config"
    )


def test_client_requires_api_url_token_and_namespace(monkeypatch):
    monkeypatch.delenv("K8S_API_URL", raising=False)
    monkeypatch.delenv("K8S_TOKEN", raising=False)
    monkeypatch.delenv("K8S_NAMESPACE", raising=False)
    with pytest.raises(K8sError, match="token, and namespace are all required"):
        K8sClient()


def test_client_without_an_api_host_fails_instead_of_building_an_empty_host_url(monkeypatch):
    """No KUBERNETES_SERVICE_HOST and no K8S_API_URL must be a clear
    configuration error — not a client pointed at "https://:443"."""
    monkeypatch.delenv("K8S_API_URL", raising=False)
    monkeypatch.delenv("KUBERNETES_SERVICE_HOST", raising=False)
    monkeypatch.delenv("KUBERNETES_SERVICE_PORT", raising=False)
    monkeypatch.setenv("K8S_TOKEN", "test-token")
    monkeypatch.setenv("K8S_NAMESPACE", NAMESPACE)

    with pytest.raises(K8sError, match="API address, token, and namespace are all required"):
        K8sClient()


def test_client_reuses_one_session_across_requests(monkeypatch):
    """Every API call used to mint a fresh requests.Session, leaking its
    connection pool; one client must hold one session."""
    import common.k8s

    server = FakeK8sServer(NAMESPACE)
    patch_k8s(monkeypatch, server)
    original_session = common.k8s.requests.Session
    created: list = []

    def counting_session():
        session = original_session()
        created.append(session)
        return session

    monkeypatch.setattr(common.k8s.requests, "Session", counting_session)
    client = K8sClient()
    client.apply({"kind": "ConfigMap", "metadata": {"name": "run-config"}, "data": {}})
    client.get("ConfigMap", "run-config")
    client.delete("ConfigMap", "run-config")

    assert len(created) == 1

    client.close()
    assert created[0].closed is True


def test_apply_stores_and_get_round_trips(monkeypatch):
    client, server = make_client(monkeypatch)
    manifest = {
        "apiVersion": "v1",
        "kind": "ConfigMap",
        "metadata": {"name": "run-config"},
        "data": {"key": "value"},
    }

    client.apply(manifest)

    assert client.get("ConfigMap", "run-config") == manifest
    # Server-side apply params reach the API server.
    apply_request = server.requests_seen[0]
    assert apply_request.method == "PATCH"
    assert "fieldManager=noka-bootstrap" in apply_request.url
    assert "force=true" in apply_request.url
    assert apply_request.headers["Content-Type"] == "application/apply-patch+yaml"


def test_get_missing_object_returns_none(monkeypatch):
    client, _ = make_client(monkeypatch)
    assert client.get("Service", "noka-tuned-llm") is None


def test_delete_missing_object_is_success(monkeypatch):
    client, _ = make_client(monkeypatch)
    assert client.delete("Service", "noka-tuned-llm") is True


def test_delete_removes_object(monkeypatch):
    client, _ = make_client(monkeypatch)
    server = FakeK8sServer(NAMESPACE).store(
        {"kind": "Deployment", "metadata": {"name": "noka-eval-bff-r1"}}
    )
    patch_k8s(monkeypatch, server)
    client = K8sClient()

    assert client.delete("Deployment", "noka-eval-bff-r1") is True
    assert client.get("Deployment", "noka-eval-bff-r1") is None


def test_apply_failure_raises_k8s_error(monkeypatch):
    server = FakeK8sServer(NAMESPACE)
    server.fail_posts_with = 403
    client, _ = make_client(monkeypatch, server)

    with pytest.raises(K8sError, match="HTTP 403"):
        client.apply({"kind": "Service", "metadata": {"name": "bridge"}})


def test_apply_rejects_unsupported_kind(monkeypatch):
    client, _ = make_client(monkeypatch)
    with pytest.raises(K8sError, match="unsupported kind"):
        client.apply({"kind": "ServingRuntime", "metadata": {"name": "x"}})


def test_apply_rejects_manifest_without_name(monkeypatch):
    client, _ = make_client(monkeypatch)
    with pytest.raises(K8sError, match="no metadata.name"):
        client.apply({"kind": "Service", "metadata": {}})
