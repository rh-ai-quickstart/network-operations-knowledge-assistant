"""Capability checks and serving probes shared by preflight and reconciliation."""

import json
from collections import Counter
from urllib.error import URLError

from .cluster import Cluster, UpError, healthy, request, wait_for
from .config import Config, apply_gpu_taint
from .release import service_name

PREDICTOR_TIMEOUT = 30 * 60
INFRA_TIMEOUT = 15 * 60
CHAT_TIMEOUT = 300
GPU_RESOURCE = "nvidia.com/gpu"
SERVING_API = ("serving.kserve.io/v1beta1", {"InferenceService"})
ROUTE_API = ("route.openshift.io/v1", {"Route"})
TRAINING_APIS = (
    ("trainer.kubeflow.org/v1alpha1", {"TrainJob", "TrainingRuntime"}),
    ("datasciencepipelinesapplications.opendatahub.io/v1", {"DataSciencePipelinesApplication"}),
    ("pipelines.kubeflow.org/v2beta1", {"Pipeline", "PipelineVersion"}),
)


def preflight(cluster: Cluster, config: Config) -> None:
    print(f"Preflight for {cluster.context}/{config.namespace}/{config.release}", flush=True)
    requirements = [ROUTE_API] if config.values["ui"]["route"]["enabled"] else []
    if config.mode != "cpu-dev":
        requirements.append(SERVING_API)
    if config.run_finetune:
        requirements.extend(TRAINING_APIS)
    for version, kinds in requirements:
        _require_apis(cluster, version, kinds)
    for verb, kind in (
        ("get", "secrets"),
        ("create", "secrets"),
        ("create", "pods/portforward"),
        ("get", "leases"),
        ("update", "leases"),
        ("create", "leases"),
    ):
        if not cluster.allowed(verb, kind):
            raise UpError(f"Namespace identity needs {verb} permission on {kind}.")
    if not cluster.get("namespace", config.namespace) and not cluster.allowed(
        "create", "namespaces"
    ):
        raise UpError(
            f"Create namespace {config.namespace} or grant namespace creation permission."
        )
    if config.mode == "gpu":
        gpu_placement(cluster, config)


def _require_apis(cluster: Cluster, version: str, kinds: set[str]) -> None:
    try:
        response = json.loads(cluster.oc("get", "--raw", f"/apis/{version}"))
    except UpError as error:
        raise UpError(f"Cluster does not serve {version}. Enable the required operator.") from error
    missing = kinds - {entry["kind"] for entry in response.get("resources", [])}
    if missing:
        raise UpError(f"Cluster does not serve {', '.join(sorted(missing))} in {version}.")


def _profile_nodes(cluster: Cluster, values: dict) -> list[dict]:
    selectors = values["osft"].get("nodeSelector") or {}
    return [
        node
        for node in cluster.get("nodes").get("items", ())
        if _gpu_count(node) and selectors.items() <= node["metadata"].get("labels", {}).items()
    ]


def gpu_placement(cluster: Cluster, config: Config) -> None:
    nodes = _profile_nodes(cluster, config.values)
    if not nodes:
        raise UpError("No Ready, schedulable GPU node matches the selected GPU profile.")
    settings = config.values["osft"]
    if config.gpu_taint_key:
        apply_gpu_taint(config.values, config.gpu_taint_key)
    else:
        keys = _gpu_taint_keys(nodes)
        if len(keys) == 1:
            apply_gpu_taint(config.values, keys.pop())
        elif keys:
            raise UpError("Set GPU_TAINT_KEY for this profile. GPU node taints are ambiguous.")
    requested = int(settings["numNodes"]) if config.run_finetune else 1
    if len(nodes) < requested:
        raise UpError(
            f"Profile needs {requested} GPU nodes. Reduce OSFT_NUM_NODES or add capacity."
        )
    if config.run_finetune and config.teacher_mode == "in-cluster" and not config.dataset_s3_key:
        if not any(_gpu_count(node) >= 2 for node in nodes):
            raise UpError(
                "The teacher needs two qualified GPUs on one node. Use an external teacher or prebuilt dataset."
            )


def capacity_with_serving(
    cluster: Cluster, values: dict, *, training: bool, teacher: bool = False
) -> bool:
    try:
        pods = cluster.get("pods", "", "--all-namespaces").get("items", ())
    except UpError:
        return False
    used = Counter()
    for pod in pods:
        name = pod.get("spec", {}).get("nodeName")
        if name and pod.get("status", {}).get("phase") not in {"Succeeded", "Failed"}:
            used[name] += _pod_gpus(pod)
    free = [
        _gpu_count(node) - used[node["metadata"]["name"]]
        for node in _profile_nodes(cluster, values)
    ]
    workers = int(values["osft"]["numNodes"]) if training else 1
    return sum(devices >= 1 for devices in free) >= workers and (
        not teacher or max(free, default=0) >= 2
    )


def _pod_gpus(pod: dict) -> int:
    spec = pod["spec"]
    main = sum(_gpu_requests(container) for container in spec["containers"])
    init = max(
        (_gpu_requests(container) for container in spec.get("initContainers", ())), default=0
    )
    return max(main, init)


def _gpu_requests(container: dict) -> int:
    resources = container.get("resources", {})
    return int(
        resources.get("requests", {}).get(
            GPU_RESOURCE, resources.get("limits", {}).get(GPU_RESOURCE, 0)
        )
    )


def _gpu_count(node: dict) -> int:
    if node.get("spec", {}).get("unschedulable") or not ready_condition(node):
        return 0
    return int(node.get("status", {}).get("allocatable", {}).get(GPU_RESOURCE, 0))


def _gpu_taint_keys(nodes: list[dict]) -> set[str]:
    return {
        taint["key"]
        for node in nodes
        for taint in node.get("spec", {}).get("taints", [])
        if taint.get("effect") in {"NoSchedule", "NoExecute"}
    }


def ready_condition(resource: dict) -> bool:
    return any(
        item["type"] == "Ready" and item["status"] == "True"
        for item in resource.get("status", {}).get("conditions", ())
    )


def wait_moderation(cluster: Cluster, values: dict, release: str) -> None:
    if values["guardrails"]["enabled"]:
        service = service_name(values, release, "guardrails")
        wait_for(
            f"guardrails {service}",
            lambda: healthy(cluster, service, 8000, "/healthz"),
            INFRA_TIMEOUT,
        )


def predictor_name(values: dict) -> str:
    return values["serving"]["modelId"].rsplit("/", 1)[-1].lower()


def _target_pods(cluster: Cluster, service: str) -> list[dict]:
    svc = cluster.get("service", service)
    uid = svc.get("metadata", {}).get("uid")
    if not uid:
        return []
    slices = cluster.get("endpointslices", "", "-l", f"kubernetes.io/service-name={service}")
    pods = []
    for endpoint_slice in slices.get("items", ()):
        if not any(
            owner["uid"] == uid for owner in endpoint_slice["metadata"].get("ownerReferences", ())
        ):
            continue
        for endpoint in endpoint_slice.get("endpoints", ()):
            reference = endpoint.get("targetRef") or {}
            if endpoint.get("conditions", {}).get("ready") and reference.get("kind") == "Pod":
                pod = cluster.get("pod", reference["name"])
                if pod.get("metadata", {}).get("uid") == reference.get("uid") and pod:
                    pods.append(pod)
    return pods


def _predictor_pod_matches(pod: dict, isvc: dict, checkpoint: str) -> bool:
    metadata = pod["metadata"]
    if metadata.get("deletionTimestamp"):
        return False
    if (
        metadata.get("labels", {}).get("serving.kserve.io/inferenceservice")
        != isvc["metadata"]["name"]
    ):
        return False
    if not checkpoint:
        return True
    declared = isvc["spec"]["predictor"]
    actual = pod["spec"]
    return all(
        _matching_containers(declared.get(group, ()), actual.get(group, ()))
        for group in ("initContainers", "containers")
    )


def _matching_containers(expected: list[dict], live: list[dict]) -> bool:
    by_name = {container["name"]: container for container in live}
    fields = ("image", "command", "args", "resources")
    for container in expected:
        running = by_name.get(container["name"])
        if not running or any(
            running.get(key) != container[key] for key in fields if key in container
        ):
            return False
    return True


def _predictor_ready(cluster: Cluster, model: str, model_id: str, checkpoint: str) -> bool:
    service = f"{model}-vllm"
    isvc = cluster.get("inferenceservice", f"{model}-tuned" if checkpoint else model)
    metadata = isvc.get("metadata", {})
    status = isvc.get("status", {})
    if not ready_condition(isvc) or status.get(
        "observedGeneration", metadata.get("generation")
    ) != metadata.get("generation"):
        return False
    pods = _target_pods(cluster, service)
    if not pods or not all(_predictor_pod_matches(pod, isvc, checkpoint) for pod in pods):
        return False
    try:
        with cluster.forward(f"service/{service}", 80) as endpoint:
            request(endpoint + "/health")
            models = json.loads(request(endpoint + "/v1/models")).get("data", [])
    except (UpError, URLError, TimeoutError):
        return False
    return any(entry.get("id") == model_id for entry in models)


def wait_predictor(cluster: Cluster, values: dict, checkpoint: str, release: str) -> None:
    if values["serving"]["device"] == "cpu-dev":
        service = service_name(values, release, "llama-server")
        wait_for(
            f"predictor {service}",
            lambda: healthy(cluster, service, 8080, "/health"),
            PREDICTOR_TIMEOUT,
        )
        return
    model = predictor_name(values)
    model_id = values["serving"]["modelId"]
    wait_for(
        f"predictor {model}",
        lambda: _predictor_ready(cluster, model, model_id, checkpoint),
        PREDICTOR_TIMEOUT,
    )


def _chat_completed(response: bytes) -> bool:
    events = [
        json.loads(line[6:]) for line in response.decode().splitlines() if line.startswith("data: ")
    ]
    counts = Counter(event.get("type") for event in events)
    return counts["delta"] > 0 and any(
        event.get("type") == "done"
        and event.get("model")
        and event.get("deps", {}).get("status") == "ok"
        for event in events
    )


def verify_chat(cluster: Cluster, values: dict, release: str) -> str:
    ui = service_name(values, release, "ui")
    for deployment in ("ui", "bff"):
        cluster.oc("rollout", "status", f"deployment/{deployment}", "--timeout=10m", timeout=610)
    if values["ui"]["route"]["enabled"]:
        route = cluster.get("route", ui)
        url = f"https://{route['spec']['host']}"
        _test_chat(url)
        return url
    with cluster.forward(f"service/{ui}", 8080) as endpoint:
        _test_chat(endpoint)
    return f"oc -n {cluster.namespace} port-forward service/{ui} 8080:8080"


def _route_host(cluster: Cluster, name: str) -> str:
    route = cluster.get("route", name)
    for ingress in route.get("status", {}).get("ingress", ()):
        if any(
            c.get("type") == "Admitted" and c.get("status") == "True" for c in ingress["conditions"]
        ):
            return ingress.get("host", "")
    return ""


def _test_chat(url: str) -> None:
    request(url + "/")
    request(url + "/health")
    request(url + "/ready")
    answer = request(
        url + "/api/chat",
        {"message": "A cell site reports SITE_DOWN. What is the first triage step?"},
        timeout=CHAT_TIMEOUT,
    )
    if not _chat_completed(answer):
        raise UpError("Chat verification returned no completed answer with healthy dependencies.")
