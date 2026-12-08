"""Render guarded profiles and verify their Kubernetes ingress allowlists."""

import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

CHART = Path(__file__).resolve().parents[3] / "chart"
CHECKPOINT = "s3://artifacts/models/openai/gpt-oss-20b/osft/ci"
HELM = shutil.which("helm")


def render(*flags):
    if not HELM or not tuple((CHART / "charts").glob("ogx-ai-*.tgz")):
        pytest.skip("Helm and local chart dependencies are required")
    rendered = subprocess.run(
        [HELM, "template", "policy-test", str(CHART), *flags],
        check=True,
        capture_output=True,
        text=True,
    )
    return {
        (resource["kind"], resource["metadata"]["name"]): resource["spec"]
        for resource in yaml.safe_load_all(rendered.stdout)
        if resource and "spec" in resource
    }


def ingress(resources, policy, service, port):
    spec = resources["NetworkPolicy", f"{policy}-ingress"]
    assert spec["podSelector"]["matchLabels"] == resources["Service", service]["selector"]
    assert spec["policyTypes"] == ["Ingress"]
    (rule,) = spec["ingress"]
    assert rule["ports"] == [{"protocol": "TCP", "port": port}]
    assert all(set(peer) == {"podSelector"} and peer["podSelector"] for peer in rule["from"])
    return [peer["podSelector"] for peer in rule["from"]]


def app(name):
    return {"matchLabels": {"app": name}}


def test_guarded_base_serving_allows_only_required_workloads():
    resources = render("--set", "guardrails.enabled=true,evals.job.enabled=true,evals.job.runId=ci")
    ogx = {"matchLabels": resources["Service", "ogx-ai"]["selector"]}
    smoke = {
        "matchLabels": {
            "app.kubernetes.io/managed-by": "Helm",
            "app.kubernetes.io/name": "policy-test",
        }
    }
    assert ingress(resources, "bff", "bff", 8000) == [app("ui"), ogx, app("evals")]
    assert ingress(resources, "ogx", "ogx-ai", 8321) == [app("bff"), app("seed"), smoke]
    assert ingress(resources, "pgvector", "pgvector", 5432) == [ogx]
    assert ingress(resources, "gpt-oss-20b-vllm", "gpt-oss-20b-vllm", 8080) == [
        app("bff"),
        ogx,
        app("evals"),
    ]
    assert ingress(resources, "guardrails", "guardrails", 8000) == [
        app("bff"),
        {
            "matchLabels": {"noka-eval-phase": "candidate", "noka-eval-role": "bff"},
            "matchExpressions": [{"key": "noka-pipeline-run", "operator": "Exists"}],
        },
    ]
    assert {name for kind, name in resources if kind == "Route"} == {"ui"}


def test_guarded_promoted_serving_allows_init_and_eval_paths():
    resources = render(
        "-f",
        str(CHART / "values-gpu.yaml"),
        "--set",
        "guardrails.enabled=true,global.prefixedServiceNames=true,embedding.provider=vllm",
        "--set",
        "sdg.teacher.enabled=true,llm-service.models.gpt-oss-20b.enabled=false",
        "--set-string",
        f"serving.promotedCheckpointUri={CHECKPOINT}",
    )
    ogx = {"matchLabels": resources["Service", "ogx-ai"]["selector"]}
    assert ingress(resources, "promoted-predictor", "gpt-oss-20b-vllm", 8080) == [
        app("bff"),
        ogx,
        app("ui"),
    ]
    assert ingress(resources, "embedding-vllm", "policy-test-embedding-vllm", 8080) == [ogx]
    assert ingress(resources, "sdg-teacher", "policy-test-sdg-teacher", 8080) == [
        app("sdg"),
        {"matchExpressions": [{"key": "pipeline/runid", "operator": "Exists"}]},
    ]
    assert ingress(resources, "guardrails", "policy-test-guardrails", 8000)[0] == app("bff")
    assert ("NetworkPolicy", "gpt-oss-20b-vllm-ingress") not in resources


def test_guarded_pipeline_can_reach_shared_ogx_embeddings():
    restricted = render("--set", "guardrails.enabled=true,pipelines.enabled=true")
    assert all(
        "noka-eval-role" not in peer.get("matchLabels", {})
        for peer in ingress(restricted, "ogx", "ogx-ai", 8321)
    )
    resources = render(
        "--set",
        "guardrails.enabled=true,pipelines.enabled=true,pipelines.evalEmbedding.allowSharedIngress=true",
    )
    peers = ingress(resources, "ogx", "ogx-ai", 8321)
    assert peers[-1] == {
        "matchLabels": {"noka-eval-role": "score"},
        "matchExpressions": [{"key": "pipeline/runid", "operator": "Exists"}],
    }


def test_guarded_cpu_dev_limits_llama_server():
    resources = render("-f", str(CHART / "values-dev.yaml"), "--set", "guardrails.enabled=true")
    ogx = {"matchLabels": resources["Service", "ogx-ai"]["selector"]}
    assert ingress(resources, "llama-server", "llama-server", 8080) == [app("bff"), ogx]
    assert ("NetworkPolicy", "gpt-oss-20b-vllm-ingress") not in resources


def test_unguarded_chart_does_not_isolate_chat_services():
    assert all(kind != "NetworkPolicy" for kind, _ in render())
