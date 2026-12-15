"""Pre-apply reconciliation: PVC growth and Helm orphan adoption."""

import json
from unittest.mock import Mock

import pytest
from noka_cli import release as release_module
from noka_cli.cluster import UpError
from noka_cli.release import Release, adopt_orphans, reconcile_storage, storage_bytes


def test_storage_bytes_parses_binary_suffixes_and_plain_bytes():
    assert storage_bytes("1Ki") == 1024
    assert storage_bytes("2Gi") == 2 * 1024**3
    assert storage_bytes("1024") == 1024


def _claim(name: str, size: str) -> dict:
    return {
        "kind": "PersistentVolumeClaim",
        "metadata": {"name": name},
        "spec": {"resources": {"requests": {"storage": size}}},
    }


def test_reconcile_storage_raises_the_chart_value_to_a_grown_claim():
    values = {"llm-service": {"modelCache": {"size": "30Gi"}}}
    manifests = [_claim("model-cache", "30Gi")]

    assert reconcile_storage(values, manifests, {"model-cache": _claim("model-cache", "60Gi")})
    assert values["llm-service"]["modelCache"]["size"] == "60Gi"


def test_reconcile_storage_leaves_matching_claims_alone():
    values = {"llm-service": {"modelCache": {"size": "60Gi"}}}
    manifests = [_claim("model-cache", "60Gi")]

    assert not reconcile_storage(values, manifests, {"model-cache": _claim("model-cache", "60Gi")})
    assert values["llm-service"]["modelCache"]["size"] == "60Gi"


def test_reconcile_storage_fails_loudly_for_unmappable_claims():
    with pytest.raises(UpError, match="pg-data-pgvector-0"):
        reconcile_storage(
            {},
            [_claim("pg-data-pgvector-0", "5Gi")],
            {"pg-data-pgvector-0": _claim("pg-data-pgvector-0", "20Gi")},
        )


def _existing(name: str, owner: str = "", namespace: str = "", managed_by: str = "") -> dict:
    metadata: dict = {"name": name, "resourceVersion": "123", "annotations": {}, "labels": {}}
    if owner:
        metadata["annotations"]["meta.helm.sh/release-name"] = owner
    if namespace:
        metadata["annotations"]["meta.helm.sh/release-namespace"] = namespace
    if managed_by:
        metadata["labels"]["app.kubernetes.io/managed-by"] = managed_by
    return {"metadata": metadata}


def _manifest(name: str) -> dict:
    return {
        "kind": "Pipeline",
        "metadata": {"name": name, "labels": {"helm.sh/chart": "noka-0.1.0"}},
    }


def test_adopt_orphans_patches_missing_ownership():
    cluster = Mock(namespace="noka")
    orphan = _existing("noka-fine-tuning")
    orphan["metadata"]["labels"] = {
        "helm.sh/chart": "noka-0.1.0",
        "app.kubernetes.io/instance": "noka",
    }
    cluster.get.return_value = {"items": [orphan]}

    adopt_orphans(cluster, "noka", [_manifest("noka-fine-tuning")])

    *args, patch = cluster.oc.call_args.args
    assert args == ["patch", "Pipeline", "noka-fine-tuning", "--type=merge", "-p"]
    assert json.loads(patch) == {
        "metadata": {
            "resourceVersion": "123",
            "annotations": {
                "meta.helm.sh/release-name": "noka",
                "meta.helm.sh/release-namespace": "noka",
            },
            "labels": {"app.kubernetes.io/managed-by": "Helm"},
        }
    }


def test_adopt_orphans_skips_unlabelled_name_collision():
    cluster = Mock(namespace="noka")
    cluster.get.return_value = {"items": [_existing("vllm-chat-templates")]}

    adopt_orphans(cluster, "noka", [_manifest("vllm-chat-templates")])

    cluster.oc.assert_not_called()


def test_adopt_orphans_skips_settled_and_absent_objects():
    cluster = Mock(namespace="noka")
    settled = _existing("owned", owner="noka", namespace="noka", managed_by="Helm")
    cluster.get.return_value = {"items": [settled]}

    adopt_orphans(cluster, "noka", [_manifest("owned"), _manifest("absent")])

    cluster.oc.assert_not_called()
    cluster.check_write.assert_not_called()


def test_adopt_orphans_refuses_to_steal_from_another_release():
    cluster = Mock(namespace="noka")
    cluster.get.return_value = {"items": [_existing("shared", owner="other")]}

    with pytest.raises(UpError, match="belongs to Helm release other"):
        adopt_orphans(cluster, "noka", [_manifest("shared")])


def test_release_forwards_helm_extra_args(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    (root / "chart").mkdir(parents=True)
    workdir = tmp_path / "work"
    workdir.mkdir()
    cluster = Mock(namespace="noka")
    cluster.get.return_value = {"items": []}
    cluster.helm.side_effect = [
        json.dumps({"info": {"status": "deployed"}, "version": 1}),
        "",
        json.dumps({"info": {"status": "deployed"}, "version": 2}),
    ]
    commands: list[tuple[str, ...]] = []

    def fake_command(*args: str, **_kwargs):
        commands.append(args)
        return "abc123\n" if args[0] == "sh" else ""

    monkeypatch.setattr(release_module, "command", fake_command)
    extra = ("--set", "ui.replicas=2", "--set", "bff.ogxReasoningEffort=low")
    rel = Release(cluster, "noka", root, workdir, extra_args=extra)
    assert rel.apply({"ogx-ai": {}}) == 2

    # render() and ogx-run-config-checksum.sh both receive extra_args
    assert commands[0][-4:] == extra
    assert commands[1][-4:] == extra
    # helm upgrade --install receives extra_args
    upgrade_call = cluster.helm.call_args_list[1]
    assert upgrade_call.args[-4:] == extra
