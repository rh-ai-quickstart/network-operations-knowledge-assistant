"""MLflow registry client tests (fake urlopen, no network)."""

import io
import json
import logging
import urllib.error

import common.mlflow as mlflow_registry
import pytest
from common.mlflow import (
    MlflowRegistryError,
    register_model_version,
    resolve_model_version,
)

TRACKING_URI = "https://mlflow.example.svc:8443"
TOKEN = "sa-jwt"
WORKSPACE = "noka-test"


class FakeResponse:
    def __init__(self, payload: dict, status: int = 200) -> None:
        self._payload = payload
        self.status = status

    def read(self) -> bytes:
        return json.dumps(self._payload).encode()

    def __enter__(self) -> "FakeResponse":
        return self

    def __exit__(self, *exc_info) -> None:
        return None


class FakeUrlopen:
    """Records requests; replays scripted responses or HTTP errors."""

    def __init__(self, outcomes: list) -> None:
        self.outcomes = outcomes
        self.requests: list[dict] = []

    def __call__(self, request, timeout=None, context=None):
        import urllib.parse

        self.requests.append(
            {
                "url": request.full_url,
                "method": request.get_method(),
                "authorization": request.get_header("Authorization"),
                "workspace": request.get_header("X-mlflow-workspace"),
                "body": json.loads(request.data.decode()) if request.data else None,
                "context": context,
            }
        )
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, urllib.error.HTTPError):
            raise outcome
        return outcome


def http_error(code: str, status: int = 400) -> urllib.error.HTTPError:
    body = io.BytesIO(json.dumps({"error_code": code, "message": code}).encode())
    return urllib.error.HTTPError("url", status, code, hdrs=None, fp=body)


def test_register_appends_static_prefix_and_headers(monkeypatch):
    fake = FakeUrlopen(
        [FakeResponse({"registered_model": {}}), FakeResponse({"model_version": {"version": "3"}})]
    )
    monkeypatch.setattr(mlflow_registry.urllib.request, "urlopen", fake)

    version = register_model_version(
        name="gpt-oss-20b",
        source="s3://bucket/models/openai/gpt-oss-20b",
        tracking_uri=TRACKING_URI,
        token=TOKEN,
        workspace=WORKSPACE,
    )

    assert version == "3"
    create_model, create_version = fake.requests
    assert create_model["url"] == TRACKING_URI + "/mlflow/api/2.0/mlflow/registered-models/create"
    assert create_version["url"] == TRACKING_URI + "/mlflow/api/2.0/mlflow/model-versions/create"
    for request in fake.requests:
        assert request["method"] == "POST"
        assert request["authorization"] == f"Bearer {TOKEN}"
        assert request["workspace"] == WORKSPACE
        assert request["context"] is None  # no MLFLOW_CA_FILE -> default TLS
    assert create_version["body"] == {
        "name": "gpt-oss-20b",
        "source": "s3://bucket/models/openai/gpt-oss-20b",
    }


def test_register_tolerates_existing_registered_model(monkeypatch):
    fake = FakeUrlopen(
        [http_error("RESOURCE_ALREADY_EXISTS"), FakeResponse({"model_version": {"version": "1"}})]
    )
    monkeypatch.setattr(mlflow_registry.urllib.request, "urlopen", fake)

    version = register_model_version(
        name="gpt-oss-20b",
        source="s3://bucket/models/openai/gpt-oss-20b",
        tracking_uri=TRACKING_URI,
        token=TOKEN,
        workspace=WORKSPACE,
    )

    assert version == "1"


def test_register_raises_on_other_errors(monkeypatch):
    fake = FakeUrlopen([http_error("PERMISSION_DENIED", status=403)])
    monkeypatch.setattr(mlflow_registry.urllib.request, "urlopen", fake)

    with pytest.raises(MlflowRegistryError, match="PERMISSION_DENIED"):
        register_model_version(
            name="gpt-oss-20b",
            source="s3://bucket/models/openai/gpt-oss-20b",
            tracking_uri=TRACKING_URI,
            token=TOKEN,
            workspace=WORKSPACE,
        )


def test_register_scopes_ca_file_to_mlflow_connection(monkeypatch):
    """MLFLOW_CA_FILE builds a per-connection context, not SSL_CERT_FILE."""
    fake = FakeUrlopen(
        [FakeResponse({"registered_model": {}}), FakeResponse({"model_version": {"version": "1"}})]
    )
    monkeypatch.setattr(mlflow_registry.urllib.request, "urlopen", fake)
    recorded = {}

    def fake_context(cafile=None, **_kwargs):
        recorded["cafile"] = cafile
        return "ssl-ctx"

    monkeypatch.setattr(mlflow_registry.ssl, "create_default_context", fake_context)
    monkeypatch.setenv(mlflow_registry.MLFLOW_CA_FILE_ENV, "/etc/mlflow-ca/service-ca.crt")

    version = register_model_version(
        name="gpt-oss-20b",
        source="s3://bucket/models/openai/gpt-oss-20b",
        tracking_uri=TRACKING_URI,
        token=TOKEN,
        workspace=WORKSPACE,
    )

    assert version == "1"
    assert recorded["cafile"] == "/etc/mlflow-ca/service-ca.crt"
    assert all(request["context"] == "ssl-ctx" for request in fake.requests)


def test_register_requires_uri_workspace_and_token(monkeypatch):
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    monkeypatch.delenv("MLFLOW_WORKSPACE", raising=False)
    monkeypatch.setattr(
        mlflow_registry, "SA_TOKEN_FILE", __import__("pathlib").Path("/nonexistent")
    )

    with pytest.raises(MlflowRegistryError, match="required"):
        register_model_version(name="gpt-oss-20b", source="s3://bucket/models/m")


def test_register_includes_lineage_tags_on_version(monkeypatch):
    """Lineage tags ride on the model-versions/create body."""
    fake = FakeUrlopen(
        [FakeResponse({"registered_model": {}}), FakeResponse({"model_version": {"version": "2"}})]
    )
    monkeypatch.setattr(mlflow_registry.urllib.request, "urlopen", fake)

    lineage_tags = {
        "base_model": "openai/gpt-oss-20b",
        "training_algorithm": "osft",
        "evaluation_score": "0.8200",
    }
    version = register_model_version(
        name="gpt-oss-20b-osft",
        source="s3://bucket/models/openai/gpt-oss-20b/osft/run-1",
        tracking_uri=TRACKING_URI,
        token=TOKEN,
        workspace=WORKSPACE,
        tags=lineage_tags,
    )

    assert version == "2"
    create_model, create_version = fake.requests
    assert create_model["body"] == {"name": "gpt-oss-20b-osft"}
    # The REST API takes tags as a [{"key", "value"}] array, not a dict.
    assert create_version["body"] == {
        "name": "gpt-oss-20b-osft",
        "source": "s3://bucket/models/openai/gpt-oss-20b/osft/run-1",
        "tags": [
            {"key": "base_model", "value": "openai/gpt-oss-20b"},
            {"key": "training_algorithm", "value": "osft"},
            {"key": "evaluation_score", "value": "0.8200"},
        ],
    }


def test_resolve_model_version_logs_warning_on_empty_workspace(monkeypatch, caplog):
    """A 0/0 search (workspace total 0, nothing matching) is the RBAC-drift
    signature the module docstring documents — it must not be lost in
    info-level hook noise."""
    fake = FakeUrlopen([FakeResponse({"model_versions": []})])
    monkeypatch.setattr(mlflow_registry.urllib.request, "urlopen", fake)

    with caplog.at_level(logging.WARNING, logger="common.mlflow"):
        version = resolve_model_version(
            name="gpt-oss-20b",
            tracking_uri=TRACKING_URI,
            token=TOKEN,
            workspace=WORKSPACE,
        )

    assert version is None
    warnings = [record for record in caplog.records if record.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "0 versions in the workspace" in warnings[0].message


def test_resolve_model_version_keeps_info_level_when_workspace_readable(monkeypatch, caplog):
    """N/0 (other models readable, this one absent) is unambiguous — the
    log line stays at info, only registering is correct."""
    fake = FakeUrlopen(
        [FakeResponse({"model_versions": [{"name": "other-model", "version": "1"}]})]
    )
    monkeypatch.setattr(mlflow_registry.urllib.request, "urlopen", fake)

    with caplog.at_level(logging.INFO, logger="common.mlflow"):
        version = resolve_model_version(
            name="gpt-oss-20b",
            tracking_uri=TRACKING_URI,
            token=TOKEN,
            workspace=WORKSPACE,
        )

    assert version is None
    assert [
        record.levelno for record in caplog.records if "versions in the workspace" in record.message
    ] == [logging.INFO]


def test_find_model_version_matches_name_and_source(monkeypatch):
    fake = FakeUrlopen(
        [
            FakeResponse(
                {
                    "model_versions": [
                        {"name": "other-model", "source": "s3://bucket/other", "version": "9"},
                        {"name": "gpt-oss-20b-osft", "source": "s3://bucket/run-1", "version": "2"},
                        {"name": "gpt-oss-20b-osft", "source": "s3://bucket/run-2", "version": "3"},
                    ]
                }
            )
        ]
    )
    monkeypatch.setattr(mlflow_registry.urllib.request, "urlopen", fake)

    version = mlflow_registry.find_model_version(
        name="gpt-oss-20b-osft",
        source="s3://bucket/run-1",
        tracking_uri=TRACKING_URI,
        token=TOKEN,
        workspace=WORKSPACE,
    )

    assert version == {"name": "gpt-oss-20b-osft", "source": "s3://bucket/run-1", "version": "2"}
    request = fake.requests[0]
    assert request["method"] == "GET"
    assert request["url"] == TRACKING_URI + "/mlflow/api/2.0/mlflow/model-versions/search"


def test_find_model_version_follows_search_pages(monkeypatch):
    """A workspace larger than one search page must not truncate the
    client-side name+source filter — a probe that cannot see its own
    version on a later page would duplicate the registration."""
    fake = FakeUrlopen(
        [
            FakeResponse(
                {
                    "model_versions": [
                        {"name": "other-model", "source": "s3://bucket/other", "version": "1"}
                    ],
                    "next_page_token": "page-2",
                }
            ),
            FakeResponse(
                {
                    "model_versions": [
                        {"name": "gpt-oss-20b-osft", "source": "s3://bucket/run-1", "version": "2"}
                    ]
                }
            ),
        ]
    )
    monkeypatch.setattr(mlflow_registry.urllib.request, "urlopen", fake)

    version = mlflow_registry.find_model_version(
        name="gpt-oss-20b-osft",
        source="s3://bucket/run-1",
        tracking_uri=TRACKING_URI,
        token=TOKEN,
        workspace=WORKSPACE,
    )

    assert version == {"name": "gpt-oss-20b-osft", "source": "s3://bucket/run-1", "version": "2"}
    first, second = fake.requests
    assert first["url"] == TRACKING_URI + "/mlflow/api/2.0/mlflow/model-versions/search"
    assert second["url"] == (
        TRACKING_URI + "/mlflow/api/2.0/mlflow/model-versions/search?page_token=page-2"
    )


def test_find_model_version_returns_none_when_absent(monkeypatch, caplog):
    """An empty workspace read on the name+source probe also logs the 0/0
    warning — the snapshot path consults through find_model_version, so
    the RBAC-drift signature must be visible there too."""
    fake = FakeUrlopen([FakeResponse({"model_versions": []})])
    monkeypatch.setattr(mlflow_registry.urllib.request, "urlopen", fake)

    with caplog.at_level(logging.WARNING, logger="common.mlflow"):
        version = mlflow_registry.find_model_version(
            name="gpt-oss-20b-osft",
            source="s3://bucket/run-1",
            tracking_uri=TRACKING_URI,
            token=TOKEN,
            workspace=WORKSPACE,
        )

    assert version is None
    assert any(
        record.levelno == logging.WARNING and "0 versions in the workspace" in record.message
        for record in caplog.records
    )


def test_find_model_version_requires_uri_workspace_and_token(monkeypatch):
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    monkeypatch.delenv("MLFLOW_WORKSPACE", raising=False)
    monkeypatch.setattr(
        mlflow_registry, "SA_TOKEN_FILE", __import__("pathlib").Path("/nonexistent")
    )

    with pytest.raises(MlflowRegistryError, match="required"):
        mlflow_registry.find_model_version(name="gpt-oss-20b-osft", source="s3://bucket/m")
