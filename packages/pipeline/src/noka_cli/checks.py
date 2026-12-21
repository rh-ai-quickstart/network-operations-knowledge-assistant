"""Capability checks and serving probes shared by preflight and reconciliation."""

import json
import time
from collections import Counter
from urllib.error import HTTPError, URLError

from .cluster import (
    API_TIMEOUT,
    POLL_SECONDS,
    Cluster,
    UpError,
    healthy,
    request,
    wait_for,
)
from .config import Config, apply_gpu_taint, model_dns_name
from .release import service_name

PREDICTOR_TIMEOUT = 30 * 60
INFRA_TIMEOUT = 15 * 60
CHAT_TIMEOUT = 300
ROUTE_UNREADY_SECONDS = 120
PROBE_RETRY_SECONDS = 30
ROUTER_RETRY_CODES = frozenset((502, 503, 504))
OAUTH_CALLBACK_PATH = "/oauth2/callback"
# Streams one chat answer from the BFF's own pod: the loopback hop is the
# interface the oauth-proxy vouches from, so the request carries a trusted
# identity without a browser login.
SMOKE_CHAT_PYTHON = f"""
import json, shutil, sys, urllib.request

request = urllib.request.Request(
    "http://127.0.0.1:8000/api/chat",
    data=json.dumps({{"message": sys.argv[1]}}).encode(),
    headers={{"Content-Type": "application/json", "X-Forwarded-User": sys.argv[2]}},
)
with urllib.request.urlopen(request, timeout={CHAT_TIMEOUT}) as response:
    shutil.copyfileobj(response, sys.stdout.buffer)
"""
HOTEL_WIFI_QUESTION = (
    "I’m connected to the hotel Wi-Fi, but the sign-in page won’t open. How can I troubleshoot it?"
)
WIFI_TROUBLESHOOTING_TERMS = (
    "reconnect",
    "forget the network",
    "http://",
    "disable your vpn",
    "clear dhcp cache",
    "renew the dhcp lease",
)
GPU_RESOURCE = "nvidia.com/gpu"
DEPLOYMENT_REVISION = "deployment.kubernetes.io/revision"
KSERVE_LABEL = "serving.kserve.io/inferenceservice"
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
    configure_auth(cluster, config)


def configure_auth(cluster: Cluster, config: Config) -> None:
    """Resolve the OAuth posture before any render: the route host is baked
    into the proxy redirect URL and the OAuthClient redirect URI, and a
    reconcile must not silently drop the per-user barriers."""
    auth = config.values["auth"]
    if not auth["enabled"]:
        return
    route = config.values["ui"]["route"]
    if not route["enabled"]:
        raise UpError("AUTH_ENABLED requires the UI route: the OAuth redirect needs a public host.")
    if not cluster.allowed("create", "pods/exec"):
        raise UpError("AUTH_ENABLED needs create permission on pods/exec (chat verification).")
    ui = service_name(config.values, config.release, "ui")
    route["host"] = (
        route.get("host") or _existing_route_host(cluster, ui) or _assigned_route_host(cluster, ui)
    )
    _require_oauth_prerequisites(cluster, config, route["host"])


def _existing_route_host(cluster: Cluster, ui: str) -> str:
    return cluster.get("route", ui).get("spec", {}).get("host", "")


def _assigned_route_host(cluster: Cluster, ui: str) -> str:
    """Host the OpenShift router assigns to a route that does not exist yet."""
    domain = json.loads(cluster.oc("get", "ingresses.config/cluster", "-o", "json"))["spec"][
        "domain"
    ]
    return f"{ui}-{cluster.namespace}.{domain}"


def _require_oauth_prerequisites(cluster: Cluster, config: Config, host: str) -> None:
    auth = config.values["auth"]
    callback = f"https://{host}{OAUTH_CALLBACK_PATH}"
    if not cluster.allowed("get", "oauthclients"):
        raise UpError("AUTH_ENABLED validation needs get permission on oauthclients.")
    client = cluster.get("oauthclient", auth["clientId"])
    if not client:
        raise UpError(
            f"AUTH_ENABLED: OAuthClient '{auth['clientId']}' is missing. Create it with "
            f"grantMethod auto and redirect URI {callback} (see chart/values-auth.yaml)."
        )
    if client.get("grantMethod") != "auto":
        raise UpError(
            f"AUTH_ENABLED: OAuthClient '{auth['clientId']}' must set grantMethod: auto "
            f"(got {client.get('grantMethod')!r})."
        )
    if callback not in client.get("redirectURIs", []):
        raise UpError(
            f"AUTH_ENABLED: OAuthClient '{auth['clientId']}' must list redirect URI {callback}."
        )
    secret = cluster.get("secret", auth["secretName"])
    data = secret.get("data", {})
    if not secret or not data.get("client-secret") or not data.get("cookie-secret"):
        raise UpError(
            f"AUTH_ENABLED: Secret '{auth['secretName']}' with client-secret and "
            "cookie-secret keys is missing (see chart/values-auth.yaml)."
        )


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
        teacher_gpus = _teacher_gpus(config.values)
        if not any(_gpu_count(node) >= teacher_gpus for node in nodes):
            raise UpError(
                f"The teacher needs {teacher_gpus} qualified GPUs on one node. "
                "Use an external teacher or prebuilt dataset."
            )


def _teacher_gpus(values: dict) -> int:
    resources = values.get("sdg", {}).get("teacher", {}).get("resources", {})
    return int(
        resources.get("requests", {}).get(
            GPU_RESOURCE, resources.get("limits", {}).get(GPU_RESOURCE, 2)
        )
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
        not teacher or max(free, default=0) >= _teacher_gpus(values)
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
    return model_dns_name(values["serving"]["modelId"])


def _target_pods(cluster: Cluster, service: str) -> list[dict]:
    svc = cluster.get("service", service)
    if not svc.get("metadata", {}).get("uid"):
        return []
    slices = cluster.get("endpointslices", "", "-l", f"kubernetes.io/service-name={service}")
    pods = []
    for endpoint_slice in slices.get("items", ()):
        owned = _owner_reference(endpoint_slice, "Service", svc, controller=False)
        for endpoint in endpoint_slice.get("endpoints", ()):
            conditions = endpoint.get("conditions", {})
            if conditions.get("ready") is not True or conditions.get("terminating"):
                continue
            reference = endpoint.get("targetRef") or {}
            if not owned or reference.get("kind") != "Pod" or not reference.get("uid"):
                return []
            if reference.get("namespace", cluster.namespace) != cluster.namespace:
                return []
            pod = cluster.get("pod", reference.get("name", ""))
            if pod.get("metadata", {}).get("uid") != reference["uid"]:
                return []
            pods.append(pod)
    return pods


def _owner_reference(resource: dict, kind: str, owner: dict, *, controller: bool = True) -> bool:
    metadata = owner.get("metadata", {})
    return bool(metadata.get("uid")) and any(
        ref.get("kind") == kind
        and ref.get("name") == metadata.get("name")
        and ref.get("uid") == metadata["uid"]
        and (not controller or ref.get("controller") is True)
        for ref in resource.get("metadata", {}).get("ownerReferences", ())
    )


def _deployment_revision(deployment: dict, isvc: dict) -> str:
    metadata = deployment.get("metadata", {})
    generation = metadata.get("generation")
    if not generation or deployment.get("status", {}).get("observedGeneration") != generation:
        return ""
    # KServe PropagateRawStatus copies the Deployment counter into the
    # InferenceService. The Deployment remains the source when that field is absent.
    propagated = isvc.get("status", {}).get("observedGeneration")
    if propagated is not None and propagated != generation:
        return ""
    if not _owner_reference(deployment, "InferenceService", isvc):
        return ""
    return metadata.get("annotations", {}).get(DEPLOYMENT_REVISION, "")


def _pod_at_revision(cluster: Cluster, pod: dict, deployment: dict, revision: str) -> bool:
    replica_owner = next(
        (
            ref
            for ref in pod["metadata"].get("ownerReferences", ())
            if ref.get("kind") == "ReplicaSet" and ref.get("controller") is True
        ),
        {},
    )
    if not replica_owner.get("name"):
        return False
    replica = cluster.get("replicaset", replica_owner["name"])
    return (
        _owner_reference(pod, "ReplicaSet", replica)
        and _owner_reference(replica, "Deployment", deployment)
        and replica["metadata"].get("annotations", {}).get(DEPLOYMENT_REVISION) == revision
    )


def _predictor_pod_matches(pod: dict, isvc: dict, checkpoint: str) -> bool:
    metadata = pod["metadata"]
    if metadata.get("deletionTimestamp"):
        return False
    if metadata.get("labels", {}).get(KSERVE_LABEL) != isvc["metadata"]["name"]:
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


def _predictor_ready(
    cluster: Cluster, model: str, model_id: str, checkpoint: str, manifest_sha256: str = ""
) -> bool:
    service = f"{model}-vllm"
    name = f"{model}-tuned" if checkpoint else model
    isvc = cluster.get("inferenceservice", name)
    if not ready_condition(isvc):
        return False
    deployment = cluster.get("deployment", f"{name}-predictor")
    revision = _deployment_revision(deployment, isvc)
    if not revision:
        return False
    if checkpoint and not _declared_checkpoint(isvc, checkpoint, manifest_sha256):
        return False
    pods = _target_pods(cluster, service)
    if not pods or not all(
        _pod_at_revision(cluster, pod, deployment, revision)
        and _predictor_pod_matches(pod, isvc, checkpoint)
        for pod in pods
    ):
        return False
    try:
        with cluster.forward(f"service/{service}", 80) as endpoint:
            request(endpoint + "/health")
            models = json.loads(request(endpoint + "/v1/models")).get("data", [])
    except (UpError, URLError, TimeoutError):
        return False
    return any(entry.get("id") == model_id for entry in models)


def _declared_checkpoint(isvc: dict, checkpoint: str, manifest_sha256: str) -> bool:
    args = [checkpoint, "/model"]
    if manifest_sha256:
        args.extend(("--manifest-sha256", manifest_sha256))
    return any(
        container.get("name") == "fetch-checkpoint" and container.get("args") == args
        for container in isvc.get("spec", {}).get("predictor", {}).get("initContainers", ())
    )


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
    manifest_sha256 = values["serving"].get("promotedManifestSha256", "")
    wait_for(
        f"predictor {model}",
        lambda: _predictor_ready(cluster, model, model_id, checkpoint, manifest_sha256),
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
        _test_chat(cluster, url, values)
        return url
    with cluster.forward(f"service/{ui}", 8080) as endpoint:
        _test_chat(cluster, endpoint, values)
    return f"oc -n {cluster.namespace} port-forward service/{ui} 8080:8080"


def _route_host(cluster: Cluster, name: str) -> str:
    route = cluster.get("route", name)
    for ingress in route.get("status", {}).get("ingress", ()):
        if any(
            c.get("type") == "Admitted" and c.get("status") == "True" for c in ingress["conditions"]
        ):
            return ingress.get("host", "")
    return ""


def _route_request(
    url: str,
    body: dict | None = None,
    timeout: int = API_TIMEOUT,
    retry_seconds: float | None = None,
) -> bytes:
    """Request through the public route, riding out the router's brief
    error window while a rollout's endpoints propagate."""
    if retry_seconds is None:
        retry_seconds = ROUTE_UNREADY_SECONDS
    deadline = time.monotonic() + retry_seconds
    while True:
        try:
            return request(url, body=body, timeout=timeout)
        except HTTPError as error:
            if error.code not in ROUTER_RETRY_CODES or time.monotonic() >= deadline:
                raise
            time.sleep(POLL_SECONDS)
        except URLError:
            # A rollout can refuse or reset connections before the router
            # settles into clean 503s.
            if time.monotonic() >= deadline:
                raise
            time.sleep(POLL_SECONDS)


def _test_chat(cluster: Cluster, url: str, values: dict) -> None:
    # Cheap probes retry briefly so a genuinely broken route surfaces fast.
    for path in ("/", "/health", "/ready"):
        _route_request(url + path, retry_seconds=PROBE_RETRY_SECONDS)
    message = "A cell site reports SITE_DOWN. What is the first triage step?"
    if values.get("auth", {}).get("enabled"):
        _require_rejected_chat(url)
    answer = _ask_chat(cluster, values, url, message)
    if not _chat_completed(answer):
        raise UpError("Chat verification returned no completed answer with healthy dependencies.")


def _ask_chat(cluster: Cluster, values: dict, url: str, message: str) -> bytes:
    """One chat answer, through the public path or — when the OAuth barrier
    is up — straight to the BFF from its own pod."""
    if values.get("auth", {}).get("enabled"):
        return _chat_from_bff(cluster, message)
    return _route_request(url + "/api/chat", {"message": message}, timeout=CHAT_TIMEOUT)


def _require_rejected_chat(url: str) -> None:
    try:
        _route_request(url + "/api/chat", {"message": "authentication probe"})
    except HTTPError as error:
        if error.code in (401, 403):
            return
        raise
    raise UpError("Unauthenticated chat was served although AUTH_ENABLED is on.")


def _chat_from_bff(cluster: Cluster, message: str) -> bytes:
    """The exec'd request originates on the pod's loopback interface — the
    hop the oauth-proxy vouches from — so it carries the operator's own
    identity without a browser login."""
    user = cluster.oc("whoami").strip()
    if not user:
        raise UpError("Could not determine oc user for authenticated chat verification.")
    output = cluster.oc(
        "exec",
        "deployment/bff",
        "-c",
        "bff",
        "--",
        "python3",
        "-c",
        SMOKE_CHAT_PYTHON,
        message,
        user,
        timeout=CHAT_TIMEOUT + 15,
    )
    return output.encode()


def check_served_hotel_wifi(cluster: Cluster, release: str) -> None:
    values = json.loads(cluster.helm("get", "values", release, "--all", "-o", "json"))
    ui = service_name(values, release, "ui")
    if values["ui"]["route"]["enabled"]:
        url = f"https://{cluster.get('route', ui)['spec']['host']}"
        _check_hotel_wifi(cluster, values, url)
    else:
        with cluster.forward(f"service/{ui}", 8080) as endpoint:
            _check_hotel_wifi(cluster, values, endpoint)
    print("Hotel Wi-Fi smoke check passed.")


def _check_hotel_wifi(cluster: Cluster, values: dict, url: str) -> None:
    answer = _ask_chat(cluster, values, url, HOTEL_WIFI_QUESTION)
    events = (
        json.loads(line[6:]) for line in answer.decode().splitlines() if line.startswith("data: ")
    )
    reply = "".join(event.get("text", "") for event in events if event.get("type") == "delta")
    if "this assistant covers network operations only" in reply.casefold():
        raise UpError("The chatbot refused the in-scope hotel Wi-Fi question.")
    if not _chat_completed(answer):
        raise UpError("Hotel Wi-Fi smoke check did not produce an answer from the model.")
    if not any(term in reply.casefold() for term in WIFI_TROUBLESHOOTING_TERMS):
        raise UpError(
            "Hotel Wi-Fi smoke check returned no concrete captive-portal troubleshooting."
        )
