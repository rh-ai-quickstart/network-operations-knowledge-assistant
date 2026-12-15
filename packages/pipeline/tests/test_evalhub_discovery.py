from pathlib import Path
from unittest.mock import MagicMock, Mock

import pytest
from common.telecom_gate import PROVIDER_NAME, provider_definition
from noka_cli.cluster import UpError
from noka_cli.config import resolve
from noka_cli.evalhub_discovery import (
    EVALHUB_NAME,
    _evalhub_manifest,
    _register_provider,
    ensure_evalhub_url,
    register_evalhub_provider,
)

ROOT = Path(__file__).resolve().parents[3]
URL = "https://noka-evalhub-noka-ofridman.apps.example.test"
IMAGE = "quay.io/example/noka-evals@sha256:" + "a" * 64


def _cluster() -> Mock:
    return Mock()


def test_create_mode_resolves_the_gate_from_the_cluster(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "NAMESPACE=noka-ofridman\nSERVING_DEVICE=gpu\nRUN_FINETUNE_PIPELINE=true\n"
        "TEACHER_API_URL=https://teacher.example.test/v1\n"
        "EVAL_HUB_CREATE=true\nPIPELINE_GATE_MODE=report\n",
        encoding="utf-8",
    )
    config = resolve(ROOT, env_file)
    gate = config.values["pipelines"]["gate"]
    assert gate["create"] is True
    assert gate["url"] == ""
    assert gate["providerId"] == ""
    assert gate["mode"] == "report"


def test_create_mode_still_requires_matching_url_and_provider(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "EVAL_HUB_URL=" + URL + "\n"
        "SERVING_DEVICE=gpu\nRUN_FINETUNE_PIPELINE=true\n"
        "TEACHER_API_URL=https://teacher.example.test/v1\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="EVAL_HUB_PROVIDER_ID"):
        resolve(ROOT, env_file)


def test_a_provider_without_a_url_is_rejected_instead_of_disabling_the_gate(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "EVAL_HUB_PROVIDER_ID=provider-id\n"
        "SERVING_DEVICE=gpu\nRUN_FINETUNE_PIPELINE=true\n"
        "TEACHER_API_URL=https://teacher.example.test/v1\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="EVAL_HUB_PROVIDER_ID"):
        resolve(ROOT, env_file)


def test_create_mode_rejects_a_url_without_a_provider(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "EVAL_HUB_URL=" + URL + "\n"
        "EVAL_HUB_CREATE=true\n"
        "SERVING_DEVICE=gpu\nRUN_FINETUNE_PIPELINE=true\n"
        "TEACHER_API_URL=https://teacher.example.test/v1\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="EVAL_HUB_PROVIDER_ID"):
        resolve(ROOT, env_file)


def test_ensure_evalhub_url_applies_the_manifest_and_reads_the_route():
    cluster = _cluster()
    cluster.get.side_effect = [
        {},  # no EvalHub yet
        {  # after apply: ready
            "status": {
                "conditions": [{"type": "Ready", "status": "True"}],
            }
        },
        {"spec": {"host": URL.removeprefix("https://")}},  # route
    ]
    gate = {"url": "", "providerId": ""}
    ensure_evalhub_url(cluster, gate, "noka-ofridman")
    assert gate["url"] == URL
    applied = cluster.apply.call_args.args[0]
    assert applied == _evalhub_manifest("noka-ofridman")
    assert applied["metadata"]["name"] == EVALHUB_NAME


def test_ensure_evalhub_url_is_idempotent_when_already_resolved():
    cluster = _cluster()
    gate = {"url": URL, "providerId": "provider-id"}
    ensure_evalhub_url(cluster, gate, "noka-ofridman")
    cluster.apply.assert_not_called()


def test_register_provider_upserts_by_name():
    cluster = _cluster()
    cluster.oc.return_value = "token\n"
    client = MagicMock()
    client.__enter__.return_value = client
    client.get.return_value.json.return_value = {
        "items": [{"name": PROVIDER_NAME, "resource": {"id": "existing-id"}}]
    }
    client.put.return_value.json.return_value = {"resource": {"id": "existing-id"}}
    client.post.return_value = Mock()
    import httpx

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(httpx, "Client", lambda **kwargs: client)
        provider_id = _register_provider(cluster, URL, IMAGE, "noka-ofridman")
    assert provider_id == "existing-id"
    client.get.assert_called_once_with("/api/v1/evaluations/providers", params={"scope": "tenant"})
    client.put.assert_called_once_with(
        "/api/v1/evaluations/providers/existing-id", json=provider_definition(IMAGE)
    )
    client.post.assert_not_called()


def test_register_provider_requires_a_digest_pinned_image():
    with pytest.raises(UpError, match="digest-pinned"):
        _register_provider(_cluster(), URL, "quay.io/example/noka-evals:0.1.0", "noka-ofridman")


def test_register_evalhub_provider_skips_an_existing_registration():
    cluster = _cluster()
    gate = {"url": URL, "providerId": "provider-id"}
    register_evalhub_provider(cluster, gate, IMAGE, "noka-ofridman")
    cluster.oc.assert_not_called()


def test_register_provider_sends_the_tenant_header():
    cluster = _cluster()
    cluster.oc.return_value = "token\n"
    client = MagicMock()
    client.__enter__.return_value = client
    client.get.return_value.json.return_value = {"items": []}
    client.post.return_value.json.return_value = {"resource": {"id": "new-id"}}
    import httpx

    captured = {}

    def fake_client(**kwargs):
        captured.update(kwargs)
        return client

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(httpx, "Client", fake_client)
        provider_id = _register_provider(cluster, URL, IMAGE, "noka-ofridman")
    assert provider_id == "new-id"
    assert captured["headers"]["X-Tenant"] == "noka-ofridman"
    assert captured["base_url"] == URL
    assert captured["verify"] is True
    client.post.assert_called_once_with(
        "/api/v1/evaluations/providers", json=provider_definition(IMAGE)
    )


def test_register_provider_verifies_with_the_supplied_ca(tmp_path):
    cluster = _cluster()
    cluster.oc.return_value = "token\n"
    client = MagicMock()
    client.__enter__.return_value = client
    client.get.return_value.json.return_value = {"items": []}
    client.post.return_value.json.return_value = {"resource": {"id": "new-id"}}
    import httpx

    captured = {}

    def fake_client(**kwargs):
        captured.update(kwargs)
        return client

    ca_file = tmp_path / "ca.crt"
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(httpx, "Client", fake_client)
        provider_id = _register_provider(cluster, URL, IMAGE, "noka-ofridman", ca_file=ca_file)
    assert provider_id == "new-id"
    assert captured["verify"] == str(ca_file)


def test_register_provider_fails_fast_on_a_client_error():
    cluster = _cluster()
    cluster.oc.return_value = "token\n"
    client = MagicMock()
    client.__enter__.return_value = client
    import httpx

    failed = httpx.Response(404, request=httpx.Request("GET", URL))
    client.get.return_value = Mock(
        raise_for_status=Mock(
            side_effect=httpx.HTTPStatusError(
                "Client Error", request=failed.request, response=failed
            )
        )
    )
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(httpx, "Client", lambda **kwargs: client)
        with pytest.raises(UpError, match="HTTP 404"):
            _register_provider(cluster, URL, IMAGE, "noka-ofridman")
    client.post.assert_not_called()
