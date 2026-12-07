"""Per-run eval endpoint tests: manifest shape, readiness wait, teardown (no cluster)."""

import pytest
from bootstrap.eval_endpoints import (
    BRIDGE_SERVICE_NAME,
    DEFAULT_VLLM_ARGS,
    EvalEndpointError,
    bring_up,
    build_bff_deployment,
    build_bff_service,
    build_bridge_service,
    build_inference_service,
    eval_bff_name,
    eval_llm_name,
    tear_down,
)
from bootstrap.eval_endpoints import (
    main as eval_endpoints_main,
)

from tests.fake_k8s import FakeK8sServer, patch_k8s

RUN_ID = "r1"
BASE_MODEL = "openai/gpt-oss-20b"


class StubClient:
    """Apply/get/delete double driving bring_up/tear_down tests."""

    def __init__(self, statuses: dict | None = None) -> None:
        self.applied: list[dict] = []
        self.deleted: list[tuple[str, str]] = []
        # `is not None`, not truthiness: tests hand in an initially-empty
        # dict that a later poll mutates — `or {}` would fork it.
        self.statuses = statuses if statuses is not None else {}

    def apply(self, manifest: dict) -> dict:
        self.applied.append(manifest)
        return manifest

    def get(self, kind: str, name: str) -> dict | None:
        status = self.statuses.get((kind, name))
        return {"kind": kind, "metadata": {"name": name}, "status": status} if status else None

    def delete(self, kind: str, name: str) -> bool:
        self.deleted.append((kind, name))
        return True


def build_manifests(**overrides) -> list[dict]:
    defaults = dict(
        run_id=RUN_ID,
        bootstrap_image="registry/noka-bootstrap:dev",
        vllm_image="vllm/vllm-openai:v0.11.1",
        base_model=BASE_MODEL,
        checkpoint_s3_uri="s3://noka-artifacts/checkpoints/openai_gpt-oss-20b/pipeline-r1",
        bucket="noka-artifacts",
    )
    defaults.update(overrides)
    isvc = build_inference_service(**defaults)
    return [
        isvc,
        build_bridge_service(RUN_ID),
        build_bff_deployment(
            run_id=RUN_ID,
            bff_image="registry/noka-bff:dev",
            base_model=BASE_MODEL,
            vector_store_name="noc-corpus",
        ),
        build_bff_service(RUN_ID),
    ]


def test_inference_service_shape():
    isvc = build_manifests()[0]

    assert isvc["metadata"]["name"] == "noka-eval-llm-r1"
    assert isvc["metadata"]["annotations"] == {"serving.kserve.io/deploymentMode": "RawDeployment"}
    predictor = isvc["spec"]["predictor"]
    # RawDeployment requires the serving container name.
    assert predictor["containers"][0]["name"] == "kserve-container"
    args = predictor["containers"][0]["args"]
    assert predictor["containers"][0]["command"] == ["vllm", "serve"]
    assert args[:3] == ["/model", "--served-model-name", BASE_MODEL]
    assert args[3:] == ["--port", "8080", "--enable-tokenizer-info-endpoint", *DEFAULT_VLLM_ARGS]


def test_standard_deployment_keeps_predictor_and_bridge_contract():
    isvc, bridge, *_ = build_manifests(deployment_mode="Standard")

    assert isvc["metadata"]["annotations"] == {"serving.kserve.io/deploymentMode": "Standard"}
    assert isvc["spec"]["predictor"]["containers"][0]["name"] == "kserve-container"
    assert bridge["spec"]["selector"] == {"app": f"isvc.{isvc['metadata']['name']}-predictor"}


def test_inference_service_default_args_are_overridable():
    """A non-gpt-oss base model passes its own args (--tool-call-parser openai
    is model-specific; hardcoding it would break every other model)."""
    isvc = build_manifests(vllm_args=["--max-model-len", "4096"])[0]
    assert isvc["spec"]["predictor"]["containers"][0]["args"][6:] == ["--max-model-len", "4096"]


def test_inference_service_fetches_checkpoint_from_s4():
    isvc = build_manifests()[0]
    init = isvc["spec"]["predictor"]["initContainers"][0]
    assert init["command"] == ["python", "-m", "bootstrap", "fetch-checkpoint"]
    assert init["args"] == [
        "s3://noka-artifacts/checkpoints/openai_gpt-oss-20b/pipeline-r1",
        "/model",
    ]
    env = {entry["name"]: entry for entry in init["env"]}
    assert env["S4_BUCKET"]["value"] == "noka-artifacts"
    assert env["S4_ACCESS_KEY"]["valueFrom"]["secretKeyRef"]["name"] == "s4-credentials"
    # The fetched weights land on the volume the serving container reads.
    volumes = isvc["spec"]["predictor"]["volumes"]
    assert volumes == [{"name": "model", "emptyDir": {}}]
    server = isvc["spec"]["predictor"]["containers"][0]
    assert (
        init["volumeMounts"] == server["volumeMounts"] == [{"name": "model", "mountPath": "/model"}]
    )


def test_inference_service_tolerations_passthrough():
    tolerations = [{"key": "nvidia.com/gpu", "effect": "NoSchedule", "operator": "Exists"}]
    isvc = build_manifests(tolerations=tolerations)[0]
    assert isvc["spec"]["predictor"]["tolerations"] == tolerations


def test_bridge_service_selects_this_runs_predictor_pods():
    bridge = build_bridge_service(RUN_ID)

    assert bridge["metadata"]["name"] == BRIDGE_SERVICE_NAME
    # KServe raw-mode predictor pods carry the app: isvc.<name>-predictor label.
    assert bridge["spec"]["selector"] == {"app": "isvc.noka-eval-llm-r1-predictor"}
    assert bridge["spec"]["ports"] == [{"port": 80, "targetPort": 8080, "name": "http"}]


def test_eval_llm_name_fits_kserve_labels_and_hostnames():
    run_id = "8da24666-feb3-411a-b354-fa9333a78670"
    name = eval_llm_name(run_id)
    selector = build_bridge_service(run_id)["spec"]["selector"]["app"]
    assert selector == f"isvc.{name}-predictor"
    assert len(selector) <= 63
    assert len(f"{name}-predictor-noka-test-dev") <= 63


def test_bff_deployment_targets_tuned_provider():
    deployment = build_manifests()[2]

    assert deployment["metadata"]["name"] == "noka-eval-bff-r1"
    env = {
        entry["name"]: entry["value"]
        for entry in deployment["spec"]["template"]["spec"]["containers"][0]["env"]
    }
    # Shared OGX (retrieval against the real corpus store), tuned generation.
    assert env["OGX_BASE_URL"] == "http://ogx-ai:8321"
    assert env["OGX_MODEL"] == f"noka-llm-tuned/{BASE_MODEL}"
    assert env["OGX_VECTOR_STORE_NAME"] == "noc-corpus"
    assert env["MODEL_HEALTH_URL"] == f"http://{BRIDGE_SERVICE_NAME}/health"


def test_bff_service_selects_the_deployment():
    service = build_manifests()[3]
    assert service["metadata"]["name"] == "noka-eval-bff-r1"
    assert service["spec"]["selector"] == {"app": "noka-eval-bff-r1"}
    assert service["spec"]["ports"][0]["port"] == 8000


def ready_status(kind: str) -> dict:
    condition_type = "Ready" if kind == "InferenceService" else "Available"
    return {"conditions": [{"type": condition_type, "status": "True"}]}


def test_bring_up_applies_then_waits_for_readiness():
    client = StubClient(
        statuses={
            ("InferenceService", eval_llm_name(RUN_ID)): ready_status("InferenceService"),
            ("Deployment", eval_bff_name(RUN_ID)): ready_status("Deployment"),
        }
    )
    manifests = build_manifests()

    bring_up(client, manifests, timeout_seconds=30, clock=lambda: 0.0, sleep=lambda seconds: None)

    assert [manifest["metadata"]["name"] for manifest in client.applied] == [
        "noka-eval-llm-r1",
        BRIDGE_SERVICE_NAME,
        "noka-eval-bff-r1",
        "noka-eval-bff-r1",
    ]


def test_bring_up_polls_until_ready():
    """First poll: not ready. Second poll: ready — exactly two get calls."""
    statuses: dict = {}
    client = StubClient(statuses=statuses)
    manifests = build_manifests()
    polls = [0]

    def advance(_seconds: float) -> None:
        polls[0] += 1
        if polls[0] >= 2:
            statuses[("InferenceService", eval_llm_name(RUN_ID))] = ready_status("InferenceService")
            statuses[("Deployment", eval_bff_name(RUN_ID))] = ready_status("Deployment")

    bring_up(client, manifests, timeout_seconds=30, clock=lambda: 0.0, sleep=advance)

    assert polls[0] == 2


def test_bring_up_times_out_when_never_ready():
    client = StubClient()
    manifests = build_manifests()
    now = [0.0]

    def advancing_clock() -> float:
        now[0] += 10.0
        return now[0]

    with pytest.raises(EvalEndpointError, match="not ready after"):
        bring_up(
            client, manifests, timeout_seconds=5, clock=advancing_clock, sleep=lambda seconds: None
        )


def test_teardown_deletes_all_run_objects():
    client = StubClient()

    tear_down(client, RUN_ID)

    assert client.deleted == [
        ("InferenceService", "noka-eval-llm-r1"),
        ("Service", BRIDGE_SERVICE_NAME),
        ("Service", "noka-eval-bff-r1"),
        ("Deployment", "noka-eval-bff-r1"),
    ]


def test_cli_up_requires_source_flags(monkeypatch):
    patch_k8s(monkeypatch, FakeK8sServer("noka"))

    with pytest.raises(SystemExit) as excinfo:
        eval_endpoints_main(["up", "--run-id", "r1"])

    assert excinfo.value.code == 2


def test_cli_applies_standard_mode(monkeypatch):
    server = FakeK8sServer("noka")
    patch_k8s(monkeypatch, server)
    monkeypatch.setattr("bootstrap.eval_endpoints._ready", lambda *args: True)

    exit_code = eval_endpoints_main(
        [
            "up",
            "--run-id",
            RUN_ID,
            "--base-model",
            BASE_MODEL,
            "--checkpoint-s3-uri",
            "s3://noka-artifacts/checkpoints/model/run",
            "--bootstrap-image",
            "registry/bootstrap:test",
            "--bff-image",
            "registry/bff:test",
            "--kserve-deployment-mode=Standard",
        ]
    )

    assert exit_code == 0
    isvc = server.objects[("InferenceService", eval_llm_name(RUN_ID))]
    assert isvc["metadata"]["annotations"]["serving.kserve.io/deploymentMode"] == "Standard"


def test_cli_down_exits_zero(monkeypatch):
    server = FakeK8sServer("noka")
    patch_k8s(monkeypatch, server)

    exit_code = eval_endpoints_main(["down", "--run-id", "r1"])

    assert exit_code == 0


@pytest.mark.parametrize("terminal", [False, True])
def test_development_teardown_only_removes_an_unfinished_run_trainer(monkeypatch, terminal):
    server = FakeK8sServer("noka")
    patch_k8s(monkeypatch, server)
    trainer = ("TrainJob", f"osft-train-{RUN_ID}")
    bridge = ("Service", BRIDGE_SERVICE_NAME)
    server.objects[trainer] = {
        "metadata": {"labels": {"noka-pipeline-run": RUN_ID}},
        "status": {"conditions": [{"type": "Complete", "status": str(terminal)}]},
    }
    server.objects[bridge] = {}

    assert (
        eval_endpoints_main(
            [
                "down",
                "--run-id",
                RUN_ID,
                "--cleanup-trainer",
                "--development-dataset",
                "sdg/sdg_output.jsonl",
            ]
        )
        == 0
    )
    assert bridge in server.objects
    assert (trainer in server.objects) == terminal
