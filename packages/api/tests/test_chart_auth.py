"""Render the oauth-proxy profile and verify the auth wiring."""

import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

CHART = Path(__file__).resolve().parents[3] / "chart"
HELM = shutil.which("helm")
AUTH_FLAGS = (
    "--set",
    "auth.enabled=true,ui.route.host=noka.apps.example.com,auth.clientId=noka",
)


def render(*flags, check=True):
    if not HELM or not tuple((CHART / "charts").glob("ogx-ai-*.tgz")):
        pytest.skip("Helm and local chart dependencies are required")
    return subprocess.run(
        [HELM, "template", "policy-test", str(CHART), *flags],
        check=check,
        capture_output=True,
        text=True,
    )


def resources(*flags):
    rendered = render(*flags).stdout
    return [resource for resource in yaml.safe_load_all(rendered) if resource]


def by_kind(rendered, kind):
    return [resource for resource in rendered if resource["kind"] == kind]


def bff_deployment(rendered):
    (deployment,) = [
        item
        for item in by_kind(rendered, "Deployment")
        if item["metadata"].get("labels", {}).get("app") == "bff"
    ]
    return deployment["spec"]["template"]["spec"]


def test_default_render_has_no_auth_wiring():
    rendered = resources()
    pod = bff_deployment(rendered)
    assert [container["name"] for container in pod["containers"]] == ["bff"]
    # Explicitly the default account, never omitted: an omitted field
    # lets a live object's stale OAuth-era value survive every upgrade
    # (helm's three-way merge only patches rendered fields).
    assert pod["serviceAccountName"] == "default"
    env_names = [entry["name"] for entry in pod["containers"][0]["env"]]
    assert "AUTH_ENABLED" not in env_names
    assert by_kind(rendered, "OAuthClient") == []
    account_names = {item["metadata"]["name"] for item in by_kind(rendered, "ServiceAccount")}
    assert "noka-oauth-proxy" not in account_names
    (service,) = [
        item for item in by_kind(rendered, "Service") if item["metadata"]["name"] == "bff"
    ]
    assert service["spec"]["ports"][0]["port"] == 8000
    assert "auth_request /oauth2/auth;" not in nginx_conf(rendered)


def nginx_conf(rendered):
    (conf,) = [
        item
        for item in by_kind(rendered, "ConfigMap")
        if item["metadata"]["name"] == "ui-nginx-conf"
    ]
    return conf["data"]["noka.conf"]


def test_auth_profile_fronts_the_bff_with_the_oauth_proxy():
    rendered = resources(*AUTH_FLAGS)
    pod = bff_deployment(rendered)
    assert pod["serviceAccountName"] == "noka-oauth-proxy"
    assert [container["name"] for container in pod["containers"]] == ["bff", "oauth-proxy"]

    bff_env = {entry["name"]: entry for entry in pod["containers"][0]["env"]}
    assert bff_env["AUTH_ENABLED"]["value"] == "true"

    proxy = pod["containers"][1]
    args = proxy["args"]
    assert "--upstream=http://127.0.0.1:8000/" in args
    assert "--client-id=noka" in args
    assert "--redirect-url=https://noka.apps.example.com/oauth2/callback" in args
    assert "--openshift-service-account=noka-oauth-proxy" in args
    # HTTPS listener must be disabled: its :8443 default collides with the
    # HTTP port and log.Fatalf's without --tls-cert/--tls-key.
    assert "--https-address=" in args
    # --skip-provider-button makes oauth-proxy ignore the `rd` parameter, so
    # the post-login redirect lands back on /oauth2/start and loops forever.
    assert "--skip-provider-button" not in args
    assert proxy["ports"][0]["containerPort"] == 8443

    (service,) = [
        item for item in by_kind(rendered, "Service") if item["metadata"]["name"] == "bff"
    ]
    assert service["spec"]["ports"][0]["port"] == 8443

    conf = nginx_conf(rendered)
    assert "proxy_pass http://bff:8443;" in conf
    assert "oauth2" in conf
    # The SPA document is auth-gated so navigation triggers the OAuth login.
    assert "auth_request /oauth2/auth;" in conf
    assert "error_page 401 = /oauth2/start?rd=$request_uri;" in conf


def test_auth_profile_prefixed_names_follow_the_service_rename():
    rendered = resources(
        "--set",
        "global.prefixedServiceNames=true,auth.enabled=true,ui.route.host=noka.apps.example.com,auth.clientId=noka",
    )
    (nginx,) = [
        item
        for item in by_kind(rendered, "ConfigMap")
        if item["metadata"]["name"] == "policy-test-ui-nginx-conf"
    ]
    assert "proxy_pass http://policy-test-bff:8443;" in nginx["data"]["noka.conf"]


def test_auth_profile_network_policy_allows_the_proxy_port_only():
    rendered = resources(
        "--set",
        "guardrails.enabled=true,auth.enabled=true,ui.route.host=noka.apps.example.com,auth.clientId=noka",
    )
    (policy,) = [
        item
        for item in by_kind(rendered, "NetworkPolicy")
        if item["metadata"]["name"] == "bff-ingress"
    ]
    (rule,) = policy["spec"]["ingress"]
    assert rule["ports"] == [{"protocol": "TCP", "port": 8443}]


def test_auth_create_resources_renders_secret_and_oauth_client():
    rendered = resources(
        *AUTH_FLAGS,
        "--set",
        "auth.createResources=true,auth.clientSecret=client-secret-value,auth.cookieSecret=cookie-secret-value",
    )
    (secret,) = [
        item
        for item in by_kind(rendered, "Secret")
        if item["metadata"]["name"] == "noka-oauth-proxy"
    ]
    assert secret["stringData"] == {
        "client-secret": "client-secret-value",
        "cookie-secret": "cookie-secret-value",
    }
    (client,) = by_kind(rendered, "OAuthClient")
    assert client["metadata"]["name"] == "noka"
    assert client["secret"] == "client-secret-value"
    assert client["redirectURIs"] == ["https://noka.apps.example.com/oauth2/callback"]


def test_auth_without_route_host_fails_the_render():
    result = render("--set", "auth.enabled=true,auth.clientId=noka", check=False)
    assert result.returncode != 0
    assert "ui.route.host" in result.stderr


def test_auth_without_client_id_fails_the_render():
    result = render("--set", "auth.enabled=true,ui.route.host=noka.apps.example.com", check=False)
    assert result.returncode != 0
    assert "auth.clientId" in result.stderr
