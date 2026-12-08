"""The S4 gateway must run with a raised fd limit.

RGW exhausted the container's 1024 soft fd limit under sustained multipart
checkpoint traffic on 2026-12-08 and failed an otherwise-passed promotion
with errno 24 on every S3 upload. The chart mounts a supervisord config
with ``minfds`` over the image default.
"""

import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

CHART = Path(__file__).resolve().parents[3] / "chart"
HELM = shutil.which("helm")


def _render():
    if not HELM or not tuple((CHART / "charts").glob("aws-compatible-storage-*.tgz")):
        pytest.skip("Helm and local chart dependencies are required")
    rendered = subprocess.run(
        [HELM, "template", "s4-test", str(CHART)],
        check=True,
        capture_output=True,
        text=True,
    )
    return {
        (resource["kind"], resource["metadata"]["name"]): resource
        for resource in yaml.safe_load_all(rendered.stdout)
        if resource
    }


def test_s4_gateway_mounts_a_supervisord_config_with_raised_fd_limit():
    resources = _render()
    config = resources["ConfigMap", "s4-supervisord"]["data"]["supervisord.conf"]
    assert "minfds=65536" in config
    assert "[program:rgw]" in config
    assert "[program:nodejs]" in config

    (container,) = resources["Deployment", "s4"]["spec"]["template"]["spec"]["containers"]
    assert container["volumeMounts"][-1] == {
        "name": "supervisord-config",
        "mountPath": "/etc/supervisord.conf",
        "subPath": "supervisord.conf",
    }
    assert {
        "name": "supervisord-config",
        "configMap": {"name": "s4-supervisord"},
    } in resources["Deployment", "s4"]["spec"]["template"]["spec"]["volumes"]
