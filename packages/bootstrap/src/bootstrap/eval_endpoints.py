"""Create, verify, and tear down private W-03 evaluation serving phases."""

import argparse
import hashlib
import json
import logging
import os
import re
import sys
import time
import uuid
from math import isfinite
from pathlib import Path

import requests
from botocore.exceptions import BotoCoreError, ClientError
from common.k8s import K8sClient, K8sError
from common.s4 import DEFAULT_BUCKET, DEFAULT_S4_ENDPOINT, S4Settings, parse_s3_uri, s4_client

from bootstrap.eval_manifests import (
    BFF_PORT,
    HTTP_PORT,
    OGX_CONFIG_KEY,
    OGX_PORT,
    PHASE_LABEL,
    POSTGRES_PORT,
    PREDICTOR_ROLES,
    RUN_LABEL,
    RUNNER_LABEL,
    VLLM_PORT,
    EvalRun,
    PredictorProfile,
    bff_deployment,
    config_map,
    database_deployment,
    env,
    network_policy,
    ogx_deployment,
    predictor_manifest,
    secret_env,
    service,
)
from bootstrap.ogx import OgxClient, OgxError

logger = logging.getLogger(__name__)
DEFAULT_WAIT_SECONDS = 1800
POLL_SECONDS = 5
HTTP_TIMEOUT_SECONDS = 10
PROBE_READ_TIMEOUT_SECONDS = 30
RAG_PROBE_WINDOW_SECONDS = 120
RAG_STORE_DEFAULT = "noc-corpus"
RAG_ROLES = {"bff": BFF_PORT, "ogx": OGX_PORT, "db": POSTGRES_PORT}
CANDIDATE_PREDICTOR_PHASE = "candidate-predictor"
MANIFEST_ANNOTATION = "noka.io/eval-manifest-sha256"
JOBSET_LABEL = "jobset.sigs.k8s.io/jobset-name"
RUN_CONFIG_DEFAULT = "ogx-run-config"
KUBERNETES_REVISION = "deployment.kubernetes.io/revision"
KSERVE_MODES = ("Standard", "RawDeployment")
SHA256_PATTERN = re.compile(r"[a-f0-9]{64}")
REVISION_PATTERN = re.compile(r"[a-f0-9]{40}")
CONFIGURE_PGVECTOR_SQL = "CREATE EXTENSION IF NOT EXISTS vector;"


class EvalEndpointError(Exception):
    """Evaluation resource creation, readiness or teardown failed."""


def _manifest_object(path: str, run: EvalRun) -> dict:
    manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or manifest.get("schema_version") != 1:
        raise ValueError(f"invalid artifact schema: {Path(path).name}")
    if manifest.get("run_id") != run.run_id:
        raise ValueError(f"artifact belongs to a different run: {Path(path).name}")
    return manifest


def _load_candidate(args: argparse.Namespace, run: EvalRun, inputs: dict) -> dict | None:
    if args.phase == "base":
        return None
    candidate = _manifest_object(args.candidate, run)
    if any(candidate[field] != inputs[field] for field in ("base_model", "base_revision")):
        raise ValueError("candidate base provenance differs from frozen inputs")
    parse_s3_uri(candidate["raw_uri"])
    if not SHA256_PATTERN.fullmatch(candidate["manifest_sha256"]):
        raise ValueError("invalid candidate manifest digest")
    return candidate


def _record(run: EvalRun, phase: str, inputs: dict, candidate: dict | None) -> dict:
    return {
        "schema_version": 1,
        "run_id": run.run_id,
        "phase": phase,
        "model_url": run.model_url("base" if phase == "base" else "candidate"),
        "model_name": inputs["base_model"],
        "bff_url": run.bff_url if phase == "rag" else None,
        "candidate_manifest_sha256": candidate["manifest_sha256"] if candidate else None,
    }


def _owns(resource: dict, run: EvalRun, phase: str) -> bool:
    labels = resource.get("metadata", {}).get("labels", {})
    return labels.get(RUN_LABEL) == run.run_id and (
        phase == "trainer" or labels.get(PHASE_LABEL) == phase
    )


def _matches_spec(current, desired) -> bool:
    if current is None and (desired is False or desired in ([], {})):
        return True
    if isinstance(desired, dict):
        return isinstance(current, dict) and all(
            _matches_spec(current.get(key), value) for key, value in desired.items()
        )
    if isinstance(desired, list):
        if not desired:
            return current in (None, [])
        return (
            isinstance(current, list)
            and len(current) == len(desired)
            and all(
                _matches_spec(current_item, desired_item)
                for current_item, desired_item in zip(current, desired, strict=True)
            )
        )
    return current == desired


def _create_owned(client: K8sClient, manifest: dict, run: EvalRun, phase: str) -> None:
    kind, name = manifest["kind"], manifest["metadata"]["name"]
    digest = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    metadata = manifest["metadata"]
    annotations = {**metadata.get("annotations", {}), MANIFEST_ANNOTATION: digest}
    manifest = {**manifest, "metadata": {**metadata, "annotations": annotations}}
    current = client.get(kind, name) or client.create(manifest) or client.get(kind, name)
    if not current or not _owns(current, run, phase):
        raise EvalEndpointError(f"{kind} {name} is not owned by this evaluation run")
    if current["metadata"].get("deletionTimestamp") or not _matches_spec(current, manifest):
        raise EvalEndpointError(f"{kind} {name} is being deleted or differs from the run manifest")
    logger.info("ready manifest: %s %s", kind, name)


def _create_all(client: K8sClient, manifests: list[dict], run: EvalRun, phase: str) -> None:
    for manifest in manifests:
        _create_owned(client, manifest, run, phase)


def _wait(predicate, deadline: float, label: str) -> None:
    while not predicate():
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise EvalEndpointError(f"timed out waiting for {label}")
        time.sleep(min(POLL_SECONDS, remaining))


def _owned_by(resource: dict, kind: str, owner: dict) -> dict | None:
    owner_meta = owner["metadata"]
    return next(
        (
            reference
            for reference in resource["metadata"].get("ownerReferences", [])
            if reference["kind"] == kind
            and reference["name"] == owner_meta["name"]
            and reference["uid"] == owner_meta["uid"]
            and reference.get("controller")
        ),
        None,
    )


def _belongs_to_deployment(pod: dict, deployment: dict, client: K8sClient) -> bool:
    pod_owner = next(
        (
            ref
            for ref in pod["metadata"].get("ownerReferences", [])
            if ref["kind"] == "ReplicaSet" and ref.get("controller")
        ),
        None,
    )
    if pod_owner is None:
        return False
    replica = client.get("ReplicaSet", pod_owner["name"])
    if not replica or replica["metadata"]["uid"] != pod_owner["uid"]:
        return False
    revision = deployment["metadata"].get("annotations", {}).get(KUBERNETES_REVISION)
    return (
        bool(_owned_by(replica, "Deployment", deployment))
        and bool(revision)
        and replica["metadata"].get("annotations", {}).get(KUBERNETES_REVISION) == revision
    )


def _ready_service_pods(client: K8sClient, service_name: str) -> list[dict]:
    slices = client.list(
        "EndpointSlice", label_selector=f"kubernetes.io/service-name={service_name}"
    )
    ready_pods = []
    for endpoint_slice in slices:
        for endpoint in endpoint_slice.get("endpoints") or []:
            conditions = endpoint.get("conditions", {})
            if conditions.get("ready") is not True or conditions.get("terminating"):
                continue
            ref = endpoint.get("targetRef", {})
            if (
                ref.get("kind") != "Pod"
                or ref.get("namespace", client.namespace) != client.namespace
            ):
                raise EvalEndpointError(f"{service_name} has a ready target outside its workload")
            pod = client.get("Pod", ref["name"])
            if not pod or pod["metadata"]["uid"] != ref.get("uid"):
                return []
            ready_pods.append(pod)
    return ready_pods


def _serves_model(url: str, model_name: str) -> bool:
    try:
        health = requests.get(f"{url}/health", timeout=HTTP_TIMEOUT_SECONDS, allow_redirects=False)
        models = requests.get(
            f"{url}/v1/models", timeout=HTTP_TIMEOUT_SECONDS, allow_redirects=False
        )
    except requests.RequestException:
        return False
    return (
        health.status_code == 200
        and models.status_code == 200
        and any(model["id"] == model_name for model in models.json().get("data", []))
    )


def _predictor_ready(client: K8sClient, run: EvalRun, phase: str, model_name: str) -> bool:
    isvc = client.get("InferenceService", run.predictor(phase))
    if not isvc or not any(
        condition.get("type") == "Ready" and condition.get("status") == "True"
        for condition in isvc.get("status", {}).get("conditions", [])
    ):
        return False
    controller = client.get("Deployment", f"{run.predictor(phase)}-predictor")
    if not controller or not _owned_by(controller, "InferenceService", isvc):
        return False
    ready = _ready_service_pods(client, run.name(PREDICTOR_ROLES[phase] + "-svc"))
    if not ready:
        return False
    if any(not _belongs_to_deployment(pod, controller, client) for pod in ready):
        raise EvalEndpointError(
            f"{phase} serving endpoint does not belong to the current predictor"
        )
    return _serves_model(run.model_url(phase), model_name)


def _predictor_profile(args: argparse.Namespace, phase: str) -> PredictorProfile:
    candidate_resources = json.loads(args.candidate_resources_json or "{}")
    resources = json.loads(args.resources_json)
    if phase == "candidate" and candidate_resources:
        resources = candidate_resources
    quantities = {
        budget: {name: str(value) for name, value in entries.items()}
        for budget, entries in resources.items()
    }
    return PredictorProfile(
        image=args.vllm_image,
        bootstrap_image=args.bootstrap_image,
        resources=quantities,
        node_selector=json.loads(args.node_selector_json),
        tolerations=json.loads(args.tolerations_json),
        vllm_args=json.loads(args.vllm_args_json),
        kserve_mode=args.kserve_deployment_mode,
        hf_token_secret=args.hf_token_secret,
        s4_env=[
            env("S4_ENDPOINT", os.environ.get("S4_ENDPOINT", DEFAULT_S4_ENDPOINT)),
            env("S4_SECURE", os.environ.get("S4_SECURE", "false")),
            env("S4_BUCKET", args.bucket),
            secret_env("S4_ACCESS_KEY", "s4-credentials", "AWS_ACCESS_KEY_ID"),
            secret_env("S4_SECRET_KEY", "s4-credentials", "AWS_SECRET_ACCESS_KEY"),
        ],
    )


def _up_predictor(
    client: K8sClient,
    run: EvalRun,
    args: argparse.Namespace,
    inputs: dict,
    candidate: dict | None,
    deadline: float,
) -> None:
    phase = args.phase
    labels = run.labels(phase)
    selector = run.predictor_selector(phase)
    svc_name = run.name(PREDICTOR_ROLES[phase] + "-svc")
    peers = [{RUNNER_LABEL: run.run_id}]
    if phase == "candidate":
        peers += [{"app": run.name(role)} for role in ("ogx", "bff")]
    manifests = [
        network_policy(
            svc_name,
            labels,
            selector,
            VLLM_PORT,
            peers,
            eval_hub_namespace=args.eval_hub_namespace,
            eval_hub_provider_id=args.eval_hub_provider_id,
        ),
        service(svc_name, labels, selector, HTTP_PORT, VLLM_PORT),
        predictor_manifest(run, phase, inputs, candidate, _predictor_profile(args, phase)),
    ]
    _create_all(client, manifests, run, phase)
    _wait(lambda: _predictor_ready(client, run, phase, inputs["base_model"]), deadline, phase)


def _rag_network(
    run: EvalRun, role: str, port: int, eval_hub_namespace: str = "", eval_hub_provider_id: str = ""
) -> list[dict]:
    peers = {
        "db": [{"app": run.name("ogx")}],
        "ogx": [{"app": run.name("bff")}, {RUNNER_LABEL: run.run_id}],
        "bff": [{"app": run.name("ogx")}, {RUNNER_LABEL: run.run_id}],
    }
    name = run.name(role)
    selector = {"app": name}
    labels = run.labels("candidate")
    return [
        network_policy(
            name,
            labels,
            selector,
            port,
            peers[role],
            eval_hub_namespace=eval_hub_namespace if role == "bff" else "",
            eval_hub_provider_id=eval_hub_provider_id,
        ),
        service(name, labels, selector, port, port),
    ]


def _probe_rag(url: str, query: str, deadline: float) -> bool:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        return False
    request_id = str(uuid.uuid4())
    headers = {"X-NOKA-Eval-Request-ID": request_id}
    try:
        with requests.post(
            url + "/api/chat",
            json={"message": query},
            headers=headers,
            stream=True,
            timeout=(
                min(HTTP_TIMEOUT_SECONDS, remaining),
                min(PROBE_READ_TIMEOUT_SECONDS, remaining),
            ),
            allow_redirects=False,
        ) as response:
            if response.status_code >= 500:
                logger.info("RAG readiness probe received HTTP %s", response.status_code)
                return False
            response.raise_for_status()
            return _probe_evidence(response.iter_lines(), request_id, deadline)
    except (
        requests.ConnectionError,
        requests.Timeout,
        requests.exceptions.ChunkedEncodingError,
    ) as error:
        logger.info("RAG readiness probe transport failure: %s", type(error).__name__)
        return False


def _probe_evidence(lines, request_id: str, deadline: float) -> bool:
    evidence = False
    for line in lines:
        if time.monotonic() >= deadline:
            return False
        if not line.startswith(b"data: {"):
            continue
        event = json.loads(line[len(b"data: ") :])
        if event.get("type") == "eval_evidence" and event.get("request_id") == request_id:
            evidence = bool(event.get("retrieved_contexts"))
        if event.get("type") == "done":
            matched = event.get("request_id") == request_id
            status = event.get("eval_status")
            dependencies = event.get("deps", {}).get("status")
            logger.info(
                "RAG readiness probe: evidence=%s matched=%s status=%s dependencies=%s",
                evidence,
                matched,
                status,
                dependencies,
            )
            # A policy_refusal with retrieval evidence still proves the stack
            # ready: the probe verifies retrieval plumbing, not the model's
            # willingness to answer — quality is the gate's business. The
            # tuned candidate can deterministically refuse the BGP-dampening
            # probe family, which otherwise wedges rag-up until timeout.
            return (
                evidence and matched and dependencies == "ok" and status in {"ok", "policy_refusal"}
            )
    return False


def _rag_profile(args: argparse.Namespace, inputs: dict) -> dict:
    profile = json.loads(args.rag_profile_json)
    required = (
        "ogx_image",
        "database_image",
        "database_secret",
        "guardrails_url",
        "guardrails_config_id",
        "embedding_model",
        "embedding_dimension",
        "ogx_storage",
        "database_storage",
        "retrieval_probe_query",
    )
    missing = [key for key in required if not profile.get(key)]
    if missing:
        raise ValueError(f"qualified RAG profile is missing: {', '.join(missing)}")
    if not profile["embedding_model"].startswith("sentence-transformers/"):
        raise ValueError("RAG evaluation requires the inline CPU embedding provider")
    if int(profile["embedding_dimension"]) <= 0:
        raise ValueError("RAG embedding dimensions must be positive")
    return {**profile, "system_prompt": inputs["system_prompt"]}


def _rag_config(client: K8sClient, run: EvalRun, source: str) -> list[dict]:
    source_config = client.get("ConfigMap", source)
    rendered = (source_config or {}).get("data", {}).get(OGX_CONFIG_KEY)
    if not rendered:
        raise EvalEndpointError(f"ConfigMap {source} lacks {OGX_CONFIG_KEY}")
    labels = run.labels("candidate")
    return [
        config_map(run.name("config"), labels, {OGX_CONFIG_KEY: rendered}),
        config_map(run.name("db-init"), labels, {"init.sql": CONFIGURE_PGVECTOR_SQL}),
    ]


def _owned_deployment_ready(client: K8sClient, run: EvalRun, role: str) -> bool:
    name = run.name(role)
    controller = client.get("Deployment", name)
    if not controller or not _owns(controller, run, "candidate"):
        return False
    pods = _ready_service_pods(client, name)
    if any(not _belongs_to_deployment(pod, controller, client) for pod in pods):
        raise EvalEndpointError(f"{role} endpoint does not belong to the current run deployment")
    return bool(pods)


def _seed_rag(run: EvalRun, inputs: dict, args: argparse.Namespace, profile: dict) -> None:
    from bootstrap.eval_corpus import seed_eval_corpus

    seed_eval_corpus(
        s4_client(S4Settings.from_env()),
        OgxClient(run.ogx_url),
        args.vector_store_name,
        inputs["corpus_manifest_uri"],
        inputs["corpus_manifest_sha256"],
        profile,
    )


def _up_rag(
    client: K8sClient,
    run: EvalRun,
    args: argparse.Namespace,
    inputs: dict,
    candidate: dict,
    deadline: float,
) -> None:
    predictor = _manifest_object(args.predictor_endpoints, run)
    if predictor != _record(run, "candidate", inputs, candidate):
        raise ValueError("RAG requires the matching candidate predictor artifact")
    _wait(
        lambda: _predictor_ready(client, run, "candidate", inputs["base_model"]),
        deadline,
        "candidate predictor",
    )
    profile = _rag_profile(args, inputs)
    manifests = _rag_config(client, run, args.ogx_config_map)
    for role, port in RAG_ROLES.items():
        manifests.extend(
            _rag_network(run, role, port, args.eval_hub_namespace, args.eval_hub_provider_id)
        )
    manifests.append(database_deployment(run, profile))
    _create_all(client, manifests, run, "candidate")
    _wait(lambda: _owned_deployment_ready(client, run, "db"), deadline, "eval database")
    _create_all(client, [ogx_deployment(run, inputs["base_model"], profile)], run, "candidate")
    _wait(lambda: _owned_deployment_ready(client, run, "ogx"), deadline, "eval OGX")
    _seed_rag(run, inputs, args, profile)
    bff = bff_deployment(run, args.bff_image, inputs["base_model"], args.vector_store_name, profile)
    _create_all(client, [bff], run, "candidate")
    _wait(lambda: _owned_deployment_ready(client, run, "bff"), deadline, "eval BFF")
    probe_deadline = min(deadline, time.monotonic() + RAG_PROBE_WINDOW_SECONDS)
    _wait(
        lambda: _probe_rag(run.bff_url, profile["retrieval_probe_query"], probe_deadline),
        probe_deadline,
        "eval BFF same-request retrieval evidence",
    )


def _phase_resources(run: EvalRun, phase: str, include_rag: bool) -> list[tuple[str, str]]:
    if phase == "trainer":
        return [("TrainJob", f"osft-train-{run.run_id}")]
    predictor_service = run.name(PREDICTOR_ROLES[phase] + "-svc")
    resources = [("Service", predictor_service), ("InferenceService", run.predictor(phase))]
    if include_rag:
        for role in RAG_ROLES:
            name = run.name(role)
            resources.extend([("Service", name), ("Deployment", name)])
        resources.extend([("ConfigMap", run.name("config")), ("ConfigMap", run.name("db-init"))])
    return resources


def _phase_pods(client: K8sClient, run: EvalRun, phase: str, include_rag: bool) -> bool:
    if phase == "trainer":
        return bool(client.list("Pod", label_selector=f"{JOBSET_LABEL}=osft-train-{run.run_id}"))
    selector = run.predictor_selector(phase)["app"]
    if client.list("Pod", label_selector=f"app={selector}"):
        return True
    if include_rag:
        return bool(
            client.list("Pod", label_selector=f"{RUN_LABEL}={run.run_id},{PHASE_LABEL}=candidate")
        )
    return False


def _delete_owned(client: K8sClient, run: EvalRun, phase: str, resources: list[tuple]) -> None:
    conflicts = []
    for kind, name in resources:
        resource = client.get(kind, name)
        if not resource:
            continue
        if not _owns(resource, run, phase):
            conflicts.append(f"{kind}/{name}")
            continue
        client.delete(kind, name, uid=resource["metadata"]["uid"])
    if conflicts:
        raise EvalEndpointError(f"refusing to delete unowned resources: {', '.join(conflicts)}")


def _down_phase(client: K8sClient, run: EvalRun, phase: str, deadline: float) -> None:
    include_rag = phase == "candidate"
    if phase == CANDIDATE_PREDICTOR_PHASE:
        phase = "candidate"
    resources = _phase_resources(run, phase, include_rag)
    policies = []
    if phase != "trainer":
        svc_name = run.name(PREDICTOR_ROLES[phase] + "-svc")
        policies.append(("NetworkPolicy", svc_name))
    if include_rag:
        policies.extend(("NetworkPolicy", run.name(role)) for role in RAG_ROLES)
    _delete_owned(client, run, phase, resources)
    _wait(
        lambda: (
            not any(client.get(kind, name) for kind, name in resources)
            and not _phase_pods(client, run, phase, include_rag)
        ),
        deadline,
        f"{phase} workloads and pods to terminate",
    )
    _delete_owned(client, run, phase, policies)
    _wait(
        lambda: not any(client.get(kind, name) for kind, name in policies),
        deadline,
        f"{phase} network policies to terminate",
    )


def _down(client: K8sClient, run: EvalRun, phase: str, deadline: float) -> None:
    phases = (*PREDICTOR_ROLES, "trainer") if phase == "all" else (phase,)
    failures = []
    for selected in phases:
        try:
            _down_phase(client, run, selected, deadline)
        except (K8sError, EvalEndpointError) as error:
            failures.append(str(error))
    if failures:
        raise EvalEndpointError("; ".join(failures))


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="eval-endpoints", description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    up = actions.add_parser("up")
    down = actions.add_parser("down")
    for action in (up, down):
        action.add_argument("--run-id", required=True)
        action.add_argument("--wait-seconds", type=float, default=DEFAULT_WAIT_SECONDS)
    down.add_argument(
        "--phase",
        required=True,
        choices=(*PREDICTOR_ROLES, CANDIDATE_PREDICTOR_PHASE, "trainer", "all"),
    )
    up.add_argument("--phase", required=True, choices=(*PREDICTOR_ROLES, "rag"))
    up.add_argument("--eval-hub-namespace", default="")
    up.add_argument("--eval-hub-provider-id", default="")
    up.add_argument("--inputs", required=True)
    up.add_argument("--output", required=True)
    up.add_argument("--candidate")
    up.add_argument("--predictor-endpoints")
    up.add_argument("--bootstrap-image")
    up.add_argument("--vllm-image")
    up.add_argument("--bff-image")
    up.add_argument("--hf-token-secret", default="")
    up.add_argument("--bucket", default=DEFAULT_BUCKET)
    up.add_argument("--kserve-deployment-mode", choices=KSERVE_MODES, default="Standard")
    up.add_argument("--vllm-args-json", default="[]")
    up.add_argument("--resources-json", default="{}")
    up.add_argument("--candidate-resources-json")
    up.add_argument("--node-selector-json", default="{}")
    up.add_argument("--tolerations-json", default="[]")
    up.add_argument("--rag-profile-json", default="{}")
    up.add_argument("--ogx-config-map", default=RUN_CONFIG_DEFAULT)
    up.add_argument("--vector-store-name", default=RAG_STORE_DEFAULT)
    return parser


def _validate_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if not isfinite(args.wait_seconds) or args.wait_seconds <= 0:
        parser.error("--wait-seconds must be positive")
    if args.action != "up":
        return
    required = (
        ("candidate", "predictor_endpoints", "bff_image")
        if args.phase == "rag"
        else (
            ("vllm_image", "bootstrap_image", "candidate")
            if args.phase == "candidate"
            else ("vllm_image",)
        )
    )
    missing = [f"--{flag.replace('_', '-')}" for flag in required if not getattr(args, flag)]
    if missing:
        parser.error(f"{args.phase} requires {', '.join(missing)}")


def _up(client: K8sClient, run: EvalRun, args: argparse.Namespace, deadline: float) -> None:
    inputs = _manifest_object(args.inputs, run)
    if not REVISION_PATTERN.fullmatch(inputs.get("base_revision", "")):
        raise ValueError("inputs must pin the base model to an immutable HF revision")
    candidate = _load_candidate(args, run, inputs)
    if args.phase == "rag":
        _up_rag(client, run, args, inputs, candidate, deadline)
    else:
        _up_predictor(client, run, args, inputs, candidate, deadline)
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(_record(run, args.phase, inputs, candidate)), encoding="utf-8"
    )


def main(argv: list[str] | None = None) -> int:
    from bootstrap.seed_corpus import SeedError

    parser = _parser()
    args = parser.parse_args(argv)
    _validate_args(parser, args)
    try:
        run = EvalRun(args.run_id)
        deadline = time.monotonic() + args.wait_seconds
        client = K8sClient()
        if args.action == "down":
            _down(client, run, args.phase, deadline)
        else:
            _up(client, run, args, deadline)
    except (
        K8sError,
        EvalEndpointError,
        SeedError,
        OgxError,
        BotoCoreError,
        ClientError,
        requests.RequestException,
        OSError,
        ValueError,
        KeyError,
        TypeError,
    ) as error:
        print(f"eval-endpoints {args.action} failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
