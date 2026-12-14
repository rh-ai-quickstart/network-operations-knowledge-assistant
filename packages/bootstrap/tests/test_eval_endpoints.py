"""Exercise phased eval orchestration without access to a cluster."""

import json
import time
from copy import deepcopy
from dataclasses import replace
from urllib.parse import urlparse

import pytest
from bootstrap import eval_endpoints as endpoints
from bootstrap.eval_manifests import (
    RUN_LABEL,
    EvalRun,
    PredictorProfile,
    bff_deployment,
    database_deployment,
    ogx_deployment,
    predictor_manifest,
)

RUN = EvalRun("8da24666-feb3-411a-b354-fa9333a78670")
OTHER = EvalRun("8da24666-feb3-411a-b354-fa9333a78671")
BASE_REVISION = "a" * 40
MANIFEST_DIGEST = "b" * 64
INPUTS = {
    "schema_version": 1,
    "run_id": RUN.run_id,
    "base_model": "openai/gpt-oss-20b",
    "base_revision": BASE_REVISION,
    "system_prompt": "Use evidence from the network runbooks.",
}
CANDIDATE = {
    "schema_version": 1,
    "run_id": RUN.run_id,
    "base_model": INPUTS["base_model"],
    "base_revision": BASE_REVISION,
    "manifest_sha256": MANIFEST_DIGEST,
    "raw_uri": f"s3://models/checkpoints/pipeline-{RUN.run_id}",
}
PROFILE = PredictorProfile(
    "vllm:tested",
    "bootstrap:tested",
    resources={
        "requests": {"nvidia.com/gpu": "1", "ephemeral-storage": "25Gi"},
        "limits": {"nvidia.com/gpu": "1", "ephemeral-storage": "30Gi"},
    },
    node_selector={"nvidia.com/gpu.product": "NVIDIA-L40S"},
    tolerations=[{"key": "g6e-gpu", "operator": "Exists"}],
    vllm_args=["--max-model-len", "32768"],
    kserve_mode="Standard",
    hf_token_secret="hf-token",
    s4_env=[],
)
RAG_PROFILE = {
    "ogx_image": "ogx:tested",
    "database_image": "pgvector:tested",
    "database_secret": "pgvector",
    "guardrails_url": "http://guardrails:8000",
    "guardrails_config_id": "default",
    "embedding_model": "sentence-transformers/org/embedding",
    "embedding_dimension": 768,
    "ogx_storage": "12Gi",
    "database_storage": "8Gi",
    "ogx_resources": {"requests": {"cpu": "500m", "memory": "2Gi"}},
    "database_resources": {"requests": {"cpu": "500m", "memory": "1Gi"}},
    "bff_resources": {"requests": {"cpu": "250m", "memory": "256Mi"}},
    "retrieval_probe_query": "How can a BGP session flap be diagnosed?",
    "bff_model_timeout_seconds": 300,
    "bff_max_output_tokens": 4096,
    "bff_max_tool_calls": "1",
    "system_prompt": INPUTS["system_prompt"],
}


class Cluster:
    namespace = "noka"

    def __init__(self):
        self.objects = {}
        self.deleted = []

    def create(self, manifest):
        key = (manifest["kind"], manifest["metadata"]["name"])
        record = deepcopy(manifest)
        record["metadata"]["uid"] = f"uid-{key[1]}"
        if key in self.objects:
            return None
        self.objects[key] = record
        return record

    def get(self, kind, name):
        return self.objects.get((kind, name))

    def list(self, kind, *, label_selector):
        search = [part.split("=", 1) for part in label_selector.split(",")]
        return [
            record
            for (entry_kind, _), record in self.objects.items()
            if entry_kind == kind
            and all(
                record["metadata"].get("labels", {}).get(label) == value for label, value in search
            )
        ]

    def delete(self, kind, name, *, uid):
        assert self.get(kind, name)["metadata"]["uid"] == uid
        self.deleted.append((kind, name))
        self.objects.pop((kind, name))


@pytest.mark.parametrize("phase,candidate", [("base", None), ("candidate", CANDIDATE)])
def test_predictor_phase_pins_exact_source(phase, candidate):
    manifest = predictor_manifest(RUN, phase, INPUTS, candidate, PROFILE)
    assert manifest["metadata"]["name"] == RUN.predictor(phase)
    assert manifest["metadata"]["labels"]["networking.kserve.io/visibility"] == "cluster-local"
    assert manifest["metadata"]["annotations"]["serving.kserve.io/deploymentMode"] == "Standard"
    serving = manifest["spec"]["predictor"]
    assert serving["minReplicas"] == serving["maxReplicas"] == 1
    assert serving["nodeSelector"] == PROFILE.node_selector
    assert serving["volumes"][0]["emptyDir"]["sizeLimit"] == "30Gi"
    args = serving["containers"][0]["args"]
    if candidate:
        assert args[0] == "/model"
        init = serving["initContainers"][0]
        assert init["command"][-1] == "fetch-eval-checkpoint"
        assert init["args"] == [
            "--uri",
            CANDIDATE["raw_uri"],
            "--manifest-sha256",
            MANIFEST_DIGEST,
            "--destination",
            "/model",
        ]
        assert "nvidia.com/gpu" not in init["resources"]["limits"]
    else:
        assert args[:3] == [INPUTS["base_model"], "--revision", BASE_REVISION]
        assert "initContainers" not in serving


def test_requires_bounded_single_gpu_profile():
    with pytest.raises(ValueError, match="one GPU and bounded ephemeral storage"):
        replace(PROFILE, resources={})
    with pytest.raises(ValueError, match="run-owned"):
        replace(PROFILE, vllm_args=["--revision=mutable"])


def test_two_concurrent_runs_have_distinct_private_predictor_selectors():
    for phase in ("base", "candidate"):
        assert RUN.model_url(phase) != OTHER.model_url(phase)
        assert RUN.predictor_selector(phase) != OTHER.predictor_selector(phase)
        assert len(RUN.predictor_selector(phase)["app"]) <= 63


def test_predictor_hostname_fits_kserve_dns_label():
    for phase in ("base", "candidate"):
        hostname_label = f"{RUN.predictor(phase)}-predictor-project-namespace"
        assert len(hostname_label) <= 63


def test_rag_private_dependencies_use_same_candidate():
    bff = bff_deployment(RUN, "bff:tested", INPUTS["base_model"], "noc-corpus", RAG_PROFILE)
    ogx = ogx_deployment(RUN, INPUTS["base_model"], RAG_PROFILE)
    database = database_deployment(RUN, RAG_PROFILE)
    assert bff["spec"]["template"]["metadata"]["labels"]["noka-eval-role"] == "bff"
    assert "noka-eval-role" not in ogx["spec"]["template"]["metadata"]["labels"]
    values = {entry["name"]: entry.get("value") for entry in _container(bff)["env"]}
    assert values["OGX_BASE_URL"] == RUN.ogx_url
    assert values["MODEL_HEALTH_URL"] == RUN.model_url("candidate") + "/health"
    assert values["GUARDRAILS_ENABLED"] == values["EVAL_EVIDENCE_ENABLED"] == "true"
    assert values["CHAT_SYSTEM_PROMPT"] == INPUTS["system_prompt"]
    ogx_values = {entry["name"]: entry.get("value") for entry in _container(ogx)["env"]}
    assert ogx_values["NOKA_EVAL_PREDICTOR_URL"] == RUN.model_url("candidate") + "/v1"
    assert ogx_values["POSTGRES_HOST"] == RUN.name("db")
    assert ogx_values["NOKA_EVAL_EMBEDDING_MODEL"] == "org/embedding"
    assert all(item.get("valueFrom") for item in _container(database)["env"][:3])
    assert database["spec"]["template"]["spec"]["volumes"][1]["emptyDir"]["sizeLimit"] == "8Gi"


def _container(deployment):
    return deployment["spec"]["template"]["spec"]["containers"][0]


def test_bff_env_names_match_the_bff_settings_schema():
    """Every name rendered onto the eval BFF must be a noka_bff.Settings field.

    pydantic-settings maps env names 1:1 to Settings field names (no prefix)
    and ignores unknown ones, so a misspelled name silently deploys the field
    default. BFF_MAX_FILE_SEARCH_CALLS shipped here for four pipeline attempts
    before anyone noticed the cap was still 1. Keep this list equal to the
    Settings fields consumed by the eval BFF."""
    bff = bff_deployment(RUN, "bff:tested", INPUTS["base_model"], "noc-corpus", RAG_PROFILE)
    names = {entry["name"] for entry in _container(bff)["env"]}
    assert names == {
        "OGX_BASE_URL",
        "OGX_MODEL",
        "OGX_VECTOR_STORE_NAME",
        "MODEL_HEALTH_URL",
        "MODEL_TIMEOUT_SECONDS",
        "MAX_FILE_SEARCH_CALLS",
        "OGX_MAX_OUTPUT_TOKENS",
        "S4_HEALTH_URL",
        "GUARDRAILS_ENABLED",
        "GUARDRAILS_BASE_URL",
        "GUARDRAILS_CONFIG_ID",
        "GUARDRAILS_CHECK_MODEL",
        "EVAL_EVIDENCE_ENABLED",
        "CHAT_SYSTEM_PROMPT",
    }


def test_owned_create_refuses_collision_and_drift():
    cluster = Cluster()
    own = predictor_manifest(RUN, "base", INPUTS, None, PROFILE)
    endpoints._create_owned(cluster, own, RUN, "base")
    endpoints._create_owned(
        cluster, predictor_manifest(RUN, "base", INPUTS, None, PROFILE), RUN, "base"
    )
    with pytest.raises(endpoints.EvalEndpointError, match="differs from the run manifest"):
        endpoints._create_owned(
            cluster,
            predictor_manifest(RUN, "base", INPUTS, None, replace(PROFILE, image="wrong")),
            RUN,
            "base",
        )
    current = cluster.get("InferenceService", RUN.predictor("base"))
    current["metadata"]["labels"][RUN_LABEL] = OTHER.run_id
    with pytest.raises(endpoints.EvalEndpointError, match="not owned"):
        endpoints._create_owned(cluster, own, RUN, "base")


def test_teardown_cleans_only_this_run_and_waits_for_gpu_pods(monkeypatch):
    cluster = Cluster()
    for run in (RUN, OTHER):
        cluster.create(predictor_manifest(run, "base", INPUTS, None, PROFILE))
    app = RUN.predictor_selector("base")["app"]
    cluster.create({"kind": "Pod", "metadata": {"name": "old-pod", "labels": {"app": app}}})

    def finish_teardown(_seconds):
        cluster.objects.pop(("Pod", "old-pod"))

    monkeypatch.setattr(endpoints.time, "sleep", finish_teardown)
    endpoints._down(cluster, RUN, "base", endpoints.time.monotonic() + 5)

    assert cluster.deleted == [("InferenceService", RUN.predictor("base"))]
    assert cluster.get("InferenceService", OTHER.predictor("base"))


def test_teardown_rejects_service_owned_by_other_run():
    cluster = Cluster()
    svc_name = urlparse(RUN.model_url("base")).hostname
    cluster.create(
        {"kind": "Service", "metadata": {"name": svc_name, "labels": OTHER.labels("base")}}
    )
    with pytest.raises(endpoints.EvalEndpointError, match="unowned"):
        endpoints._down(cluster, RUN, "base", endpoints.time.monotonic() + 5)
    assert cluster.get("Service", svc_name)


def test_predictor_only_teardown_keeps_rag_until_final_cleanup():
    cluster = Cluster()
    cluster.create(predictor_manifest(RUN, "candidate", INPUTS, CANDIDATE, PROFILE))
    for manifest in endpoints._rag_network(RUN, "ogx", endpoints.OGX_PORT):
        cluster.create(manifest)

    endpoints._down(cluster, RUN, "candidate-predictor", endpoints.time.monotonic() + 5)

    assert not cluster.get("InferenceService", RUN.predictor("candidate"))
    assert cluster.get("Service", RUN.name("ogx"))
    assert cluster.get("NetworkPolicy", RUN.name("ogx"))
    endpoints._down(cluster, RUN, "all", endpoints.time.monotonic() + 5)
    assert not cluster.get("Service", RUN.name("ogx"))
    assert not cluster.get("NetworkPolicy", RUN.name("ogx"))


def test_cli_rag_verifies_source_and_publishes_endpoint_identity(tmp_path, monkeypatch):
    def artifact(name, payload):
        path = tmp_path / name
        path.write_text(json.dumps(payload))
        return str(path)

    out = tmp_path / "out" / "endpoints.json"
    monkeypatch.setattr(endpoints, "K8sClient", Cluster)
    monkeypatch.setattr(endpoints, "_predictor_ready", lambda *_args: True)
    monkeypatch.setattr(endpoints, "_owned_deployment_ready", lambda *_args: True)
    monkeypatch.setattr(endpoints, "_seed_rag", lambda *_args: None)
    probe_results = iter((False, True))
    monkeypatch.setattr(endpoints, "_probe_rag", lambda *_args: next(probe_results))
    monkeypatch.setattr(endpoints.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(endpoints, "_rag_config", lambda *_args: [])
    rc = endpoints.main(
        [
            "up",
            "--phase",
            "rag",
            "--inputs",
            artifact("inputs.json", INPUTS),
            "--candidate",
            artifact("candidate.json", CANDIDATE),
            "--run-id",
            RUN.run_id,
            "--output",
            str(out),
            "--predictor-endpoints",
            artifact(
                "predictor.json",
                endpoints._record(RUN, "candidate", INPUTS, CANDIDATE),
            ),
            "--bff-image",
            "bff:tested",
            "--rag-profile-json",
            json.dumps(RAG_PROFILE),
        ]
    )
    assert rc == 0
    report = json.loads(out.read_text())
    assert report["candidate_manifest_sha256"] == MANIFEST_DIGEST
    assert report["bff_url"] == RUN.bff_url


def _probe_lines(request_id, status, contexts=("BGP dampening thresholds",)):
    events = []
    if contexts:
        events.append(
            {"type": "eval_evidence", "request_id": request_id, "retrieved_contexts": contexts}
        )
    events.append(
        {
            "type": "done",
            "request_id": request_id,
            "deps": {"status": "ok"},
            "eval_status": status,
        }
    )
    return [f"data: {json.dumps(event)}".encode() for event in events]


def test_probe_accepts_a_model_refusal_with_retrieval_evidence():
    """The probe verifies retrieval plumbing, not model willingness: a
    policy_refusal whose response carried retrieved passages proves the RAG
    stack ready (the tuned candidate deterministically refuses the BGP
    probe family — waiting for an ok answer wedges rag-up until timeout)."""
    request_id = "probe-1"
    # deadline far in the future; lines iterator terminates before it.
    assert endpoints._probe_evidence(
        iter(_probe_lines(request_id, "policy_refusal")), request_id, deadline=time.monotonic() + 60
    )
    # An ok answer with evidence is still the nominal ready signal.
    assert endpoints._probe_evidence(
        iter(_probe_lines(request_id, "ok")), request_id, deadline=time.monotonic() + 60
    )


def test_probe_rejects_refusals_without_retrieval_evidence():
    request_id = "probe-2"
    assert not endpoints._probe_evidence(
        iter(_probe_lines(request_id, "policy_refusal", contexts=())),
        request_id,
        deadline=time.monotonic() + 60,
    )
    assert not endpoints._probe_evidence(
        iter(_probe_lines(request_id, "error", contexts=())),
        request_id,
        deadline=time.monotonic() + 60,
    )


def test_only_current_predictor_pod_can_make_service_ready(monkeypatch):
    cluster = Cluster()
    isvc = cluster.create(predictor_manifest(RUN, "base", INPUTS, None, PROFILE))
    isvc["status"] = {"conditions": [{"type": "Ready", "status": "True"}]}
    deployment_name = RUN.predictor("base") + "-predictor"
    controller = cluster.create(
        {
            "kind": "Deployment",
            "metadata": {
                "name": deployment_name,
                "ownerReferences": [_owner(isvc)],
                "annotations": {endpoints.KUBERNETES_REVISION: "2"},
            },
        }
    )
    replica = cluster.create(
        {
            "kind": "ReplicaSet",
            "metadata": {
                "name": "ready-replica",
                "ownerReferences": [_owner(controller)],
                "annotations": {endpoints.KUBERNETES_REVISION: "1"},
            },
        }
    )
    pod = cluster.create(
        {
            "kind": "Pod",
            "metadata": {"name": "ready-pod", "ownerReferences": [_owner(replica)]},
        }
    )
    service_name = RUN.name("base-svc")
    cluster.create(
        {
            "kind": "EndpointSlice",
            "metadata": {
                "name": "base-service-initial",
                "labels": {"kubernetes.io/service-name": service_name},
            },
            "endpoints": None,
        }
    )
    assert not endpoints._ready_service_pods(cluster, service_name)
    cluster.create(
        {
            "kind": "EndpointSlice",
            "metadata": {
                "name": "base-service-ready",
                "labels": {"kubernetes.io/service-name": service_name},
            },
            "endpoints": [
                {
                    "conditions": {"ready": True},
                    "targetRef": {
                        "kind": "Pod",
                        "name": "ready-pod",
                        "uid": pod["metadata"]["uid"],
                    },
                }
            ],
        }
    )
    monkeypatch.setattr(endpoints, "_serves_model", lambda *_args: True)
    with pytest.raises(endpoints.EvalEndpointError, match="current predictor"):
        endpoints._predictor_ready(cluster, RUN, "base", INPUTS["base_model"])
    replica["metadata"]["annotations"][endpoints.KUBERNETES_REVISION] = "2"
    assert endpoints._predictor_ready(cluster, RUN, "base", INPUTS["base_model"])


def _owner(resource):
    return {
        "kind": resource["kind"],
        "name": resource["metadata"]["name"],
        "uid": resource["metadata"]["uid"],
        "controller": True,
    }
