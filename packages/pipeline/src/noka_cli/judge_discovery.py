"""Read the registered judge identity and gateway endpoint from cluster MLflow."""

import json
from urllib.parse import urljoin, urlsplit

from common.mlflow import SCORERS_LIST, MlflowEvalsClient, MlflowResultsError
from httpx import HTTPError, get

from .cluster import API_TIMEOUT, Cluster, UpError
from .config import JUDGE_SECRET

GATEWAY_NAMESPACE = "redhat-ods-applications"
GATEWAY_ROUTE = "data-science-gateway"
GATEWAY_ENDPOINT_GET = "/api/3.0/mlflow/gateway/endpoints/get"
OPENAI_GATEWAY_PATH = "/mlflow/gateway/mlflow/v1"
SCORER_NAME = "correctness"


def _gateway_url(cluster: Cluster) -> str:
    route = cluster.get("route", GATEWAY_ROUTE, "-n", GATEWAY_NAMESPACE)
    host = route.get("spec", {}).get("host")
    if not host:
        raise UpError("MLflow discovery requires the cluster data-science-gateway Route.")
    url = f"https://{host}"
    response = get(url + "/mlflow", timeout=API_TIMEOUT, follow_redirects=False)
    if not response.is_redirect:
        return url
    target = urlsplit(urljoin(url, response.headers.get("location", "")))
    domain = host.partition(".")[2]
    if target.scheme != "https" or not domain or target.hostname not in {host, f"rh-ai.{domain}"}:
        raise UpError("MLflow discovery received a redirect outside the cluster ingress domain.")
    return f"https://{target.hostname}"


def _scorer_model(client: MlflowEvalsClient, experiment: str) -> str:
    experiment_id = client._experiment_id(experiment)
    response = client._request("GET", SCORERS_LIST, params={"experiment_id": experiment_id})
    for scorer in response.get("scorers", []):
        if scorer.get("scorer_name") == SCORER_NAME:
            definition = json.loads(scorer.get("serialized_scorer") or "{}")
            config = definition.get("model")
            if not config:
                config = (definition.get("builtin_scorer_pydantic_data") or {}).get("model")
            if isinstance(config, str) and config.startswith("openai:/"):
                return config.removeprefix("openai:/")
    raise UpError(f"MLflow experiment {experiment} has no OpenAI correctness scorer.")


def _gateway_identity(
    client: MlflowEvalsClient, gateway: str, experiment: str, judge: dict
) -> dict:
    model = judge["model"] or _scorer_model(client, experiment)
    endpoint = client._request("GET", GATEWAY_ENDPOINT_GET, params={"name": model}).get(
        "endpoint", {}
    )
    name = endpoint.get("name")
    endpoint_id = endpoint.get("endpoint_id")
    updated = endpoint.get("last_updated_at")
    if name != model or not (endpoint_id and updated):
        raise UpError(f"MLflow Gateway has no versioned endpoint metadata for {model}.")
    url = gateway + OPENAI_GATEWAY_PATH
    if judge["url"] and judge["url"].rstrip("/") != url and not judge["revision"]:
        raise UpError("Set EVAL_JUDGE_REVISION for the explicitly configured non-gateway URL.")
    return {"url": url, "model": model, "revision": f"mlflow-gateway:{endpoint_id}:{updated}"}


def discover_judge(cluster: Cluster, experiment: str, judge: dict) -> dict:
    """Resolve missing judge settings without persisting any credentials."""
    try:
        gateway = _gateway_url(cluster)
        token = cluster.oc("whoami", "-t").strip()
        with MlflowEvalsClient(gateway, cluster.namespace, token=token) as client:
            identity = _gateway_identity(client, gateway, experiment, judge)
    except (HTTPError, MlflowResultsError) as error:
        raise UpError(
            "Cluster MLflow did not provide a versioned AI Gateway endpoint for the judge. "
            "Set EVAL_JUDGE_URL, EVAL_JUDGE_MODEL and EVAL_JUDGE_REVISION for a served model."
        ) from error
    if cluster.get("secret", JUDGE_SECRET):
        identity["secretName"] = JUDGE_SECRET
    return identity
