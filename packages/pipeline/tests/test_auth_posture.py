"""OAuth posture resolution and the authenticated chat verification."""

import json
from unittest.mock import Mock
from urllib.error import HTTPError

import pytest
from noka_cli import checks
from noka_cli.checks import configure_auth
from noka_cli.cluster import UpError

HOST = "chat.apps.test"
ASSIGNED_HOST = "ui-noka-test.apps.test"
CALLBACK = f"https://{HOST}/oauth2/callback"
SSE_ANSWER = (
    'data: {"type": "delta", "text": "Acknowledge the alarm."}\n\n'
    'data: {"type": "done", "model": "gpt-oss-20b", "deps": {"status": "ok"}}\n\n'
)
SITE_DOWN = "A cell site reports SITE_DOWN. What is the first triage step?"


def _config(auth_enabled=True, route_enabled=True, host=""):
    config = Mock()
    config.release = "noka"
    config.values = {
        "global": {"prefixedServiceNames": False},
        "auth": {
            "enabled": auth_enabled,
            "clientId": "noka",
            "secretName": "noka-oauth-proxy",
        },
        "ui": {"route": {"enabled": route_enabled, "host": host}},
    }
    return config


def _cluster(resources, *, allowed=True, whoami="operator", exec_output=SSE_ANSWER):
    cluster = Mock()
    cluster.namespace = "noka-test"

    def respond(*args, **kwargs):
        if args[0] == "whoami":
            return whoami
        if args[0] == "get":
            return json.dumps({"spec": {"domain": "apps.test"}})
        return exec_output

    cluster.oc = Mock(side_effect=respond)
    cluster.get = Mock(side_effect=lambda kind, name="": resources.get(kind, {}))
    cluster.allowed = Mock(return_value=allowed)
    return cluster


def _ready_cluster():
    return _cluster(
        {
            "route": {"spec": {"host": HOST}},
            "oauthclient": {"redirectURIs": [CALLBACK]},
            "secret": {"metadata": {"name": "noka-oauth-proxy"}},
        }
    )


def test_disabled_auth_leaves_the_values_untouched():
    config = _config(auth_enabled=False)
    configure_auth(_ready_cluster(), config)
    assert config.values["ui"]["route"]["host"] == ""


def test_auth_requires_the_ui_route():
    with pytest.raises(UpError, match="UI route"):
        configure_auth(_ready_cluster(), _config(route_enabled=False))


def test_auth_requires_exec_permission():
    cluster = _ready_cluster()
    cluster.allowed = Mock(return_value=False)
    with pytest.raises(UpError, match="pods/exec"):
        configure_auth(cluster, _config())


def test_existing_route_host_is_reused():
    config = _config()
    configure_auth(_ready_cluster(), config)
    assert config.values["ui"]["route"]["host"] == HOST


def test_missing_route_host_is_computed_from_the_cluster_domain():
    config = _config()
    cluster = _ready_cluster()
    cluster.get = Mock(
        side_effect=lambda kind, name="": {"oauthclient": {"redirectURIs": []}}.get(kind, {})
    )
    with pytest.raises(UpError, match="redirect URI"):
        configure_auth(cluster, config)
    assert config.values["ui"]["route"]["host"] == ASSIGNED_HOST


def test_missing_oauth_client_fails_with_setup_hint():
    config = _config()
    cluster = _ready_cluster()
    cluster.get = Mock(side_effect=lambda kind, name="": {})
    with pytest.raises(UpError, match="OAuthClient 'noka' is missing"):
        configure_auth(cluster, config)


def test_redirect_uri_must_match_the_route_host():
    config = _config()
    cluster = _ready_cluster()
    cluster.get = Mock(
        side_effect=lambda kind, name="": {
            "route": {"spec": {"host": HOST}},
            "oauthclient": {"redirectURIs": ["https://elsewhere.test/oauth2/callback"]},
            "secret": {"metadata": {"name": "noka-oauth-proxy"}},
        }.get(kind, {})
    )
    with pytest.raises(UpError, match=f"redirect URI {CALLBACK}"):
        configure_auth(cluster, config)


def test_missing_proxy_secret_fails():
    config = _config()
    cluster = _ready_cluster()
    cluster.get = Mock(
        side_effect=lambda kind, name="": {
            "route": {"spec": {"host": HOST}},
            "oauthclient": {"redirectURIs": [CALLBACK]},
        }.get(kind, {})
    )
    with pytest.raises(UpError, match="noka-oauth-proxy"):
        configure_auth(cluster, config)


def _authenticated_probes(rejected):
    side_effect = [b"", b"", b""]
    side_effect.append(
        HTTPError("https://chat/api/chat", 403, "Forbidden", None, None)
        if rejected
        else b"unauthenticated answer"
    )
    return Mock(side_effect=side_effect)


@pytest.mark.parametrize("rejected", [True, False])
def test_chat_verification_checks_the_barrier_and_execs_the_bff(monkeypatch, rejected):
    cluster = _ready_cluster()
    values = {
        "auth": {"enabled": True},
        "ui": {"route": {"enabled": True}},
        "global": {"prefixedServiceNames": False},
    }
    monkeypatch.setattr(checks, "request", _authenticated_probes(rejected))
    if rejected:
        checks._test_chat(cluster, f"https://{HOST}", values, "noka")
    else:
        with pytest.raises(UpError, match="Unauthenticated chat was served"):
            checks._test_chat(cluster, f"https://{HOST}", values, "noka")
    exec_calls = [call for call in cluster.oc.call_args_list if call.args[0] == "exec"]
    assert len(exec_calls) == (1 if rejected else 0)
    if rejected:
        assert exec_calls[0].args[-2:] == (SITE_DOWN, "operator")
