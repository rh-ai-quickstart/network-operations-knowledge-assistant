"""Register NOKA's provider and submit a Telecom QA job to Eval Hub."""

import argparse
import json
import os
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import httpx
from common.mlflow import MlflowEvalsClient
from common.telecom_gate import BENCHMARK_ID, SAMPLE_COUNT, correct_count
from evalhub import SyncEvalHubClient
from evalhub.models.api import BenchmarkConfig, JobSubmissionRequest, ModelConfig

from evals.base_score_cache import load_base, save_base

PROVIDER_NAME = "NOKA Telecom QA"
PROVIDERS_PATH = "/api/v1/evaluations/providers"
METRICS = ("accuracy", "correct_count", "sample_count")
TOKEN_FILE = Path("/var/run/secrets/kubernetes.io/serviceaccount/token")
JOB_TIMEOUT_SECONDS = 7200
PROVIDER_REQUEST_TIMEOUT_SECONDS = 30


def provider_definition(image: str) -> dict:
    return {
        "name": PROVIDER_NAME,
        "description": f"NOKA accuracy on a seeded random sample of {SAMPLE_COUNT} GSMA TeleQnA questions",
        "runtime": {
            "k8s": {
                "image": image,
                "entrypoint": ["/app/.venv/bin/python", "-m", "evals.telecom_adapter"],
                "cpu_request": "100m",
                "memory_request": "256Mi",
                "cpu_limit": "1",
                "memory_limit": "512Mi",
            }
        },
        "benchmarks": [
            {
                "id": BENCHMARK_ID,
                "name": PROVIDER_NAME,
                "category": "general",
                "metrics": list(METRICS),
                "primary_score": {"metric": "accuracy", "lower_is_better": False},
            }
        ],
    }


def register_provider(client: httpx.Client, image: str) -> str:
    if "@sha256:" not in image:
        raise ValueError("Register the provider with a digest-pinned adapter image")
    response = client.get(PROVIDERS_PATH, params={"scope": "tenant"})
    response.raise_for_status()
    current = response.json()["items"]
    matches = [provider for provider in current if provider["name"] == PROVIDER_NAME]
    if len(matches) > 1:
        raise ValueError(f"Multiple Eval Hub providers named {PROVIDER_NAME}")
    if matches:
        provider_id = matches[0]["resource"]["id"]
        response = client.put(f"{PROVIDERS_PATH}/{provider_id}", json=provider_definition(image))
    else:
        response = client.post(PROVIDERS_PATH, json=provider_definition(image))
    response.raise_for_status()
    return response.json()["resource"]["id"]


def service_url(url: str, namespace: str) -> str:
    parsed = urlsplit(url)
    host = parsed.hostname
    if parsed.scheme != "http" or not host or "." in host or not parsed.port:
        raise ValueError("Expected an HTTP endpoint with a run-owned service name and port")
    if parsed.username or parsed.path or parsed.query or parsed.fragment:
        raise ValueError("Expected a service URL without credentials or paths")
    return urlunsplit(("http", f"{host}.{namespace}.svc:{parsed.port}", "", "", ""))


def _score(job, provider_id: str) -> dict:
    if job.state != "completed" or not job.results:
        raise ValueError(f"Eval Hub job {job.id} ended in state {job.state}")
    [benchmark] = job.results.benchmarks
    if benchmark.id != BENCHMARK_ID or benchmark.provider_id != provider_id:
        raise ValueError("Eval Hub result benchmark identity mismatch")
    score = {"job_id": job.id, **{metric: benchmark.metrics[metric] for metric in METRICS}}
    correct_count(score)
    return score


def evaluate(client, args) -> dict:
    endpoints = json.loads(args.endpoints.read_bytes())
    rag = endpoints["phase"] == "rag"
    endpoint = service_url(endpoints["bff_url" if rag else "model_url"], args.serving_namespace)
    request = JobSubmissionRequest(
        name=f"noka-{endpoints['phase']}-{endpoints['run_id']}",
        model=ModelConfig(url=endpoint, name=endpoints["model_name"]),
        benchmarks=[
            BenchmarkConfig(
                id=BENCHMARK_ID,
                provider_id=args.provider_id,
                parameters={"num_samples": SAMPLE_COUNT, "transport": "rag" if rag else "direct"},
            )
        ],
    )
    job = client.jobs.submit(request)
    score = _score(client.jobs.wait_for_completion(job.id, timeout=args.timeout), args.provider_id)
    return {
        **score,
        "phase": endpoints["phase"],
        "run_id": endpoints["run_id"],
        "candidate_manifest_sha256": endpoints["candidate_manifest_sha256"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--tenant", required=True)
    commands = parser.add_subparsers(dest="command", required=True)
    register = commands.add_parser("register")
    register.add_argument("--image", required=True)
    job = commands.add_parser("evaluate")
    job.add_argument("--provider-id", required=True)
    job.add_argument("--serving-namespace", required=True)
    job.add_argument("--experiment", default="")
    job.add_argument("--endpoints", type=Path, required=True)
    job.add_argument("--output", type=Path, required=True)
    job.add_argument("--timeout", type=float, default=JOB_TIMEOUT_SECONDS)
    job.add_argument("--base-cache-key", default="")
    cache = commands.add_parser("base-cache")
    cache.add_argument("--provider-id", required=True)
    cache.add_argument("--candidate", type=Path, required=True)
    cache.add_argument("--serving-runtime", type=json.loads, required=True)
    cache.add_argument("--key-output", type=Path, required=True)
    cache.add_argument("--score-output", type=Path, required=True)
    args = parser.parse_args()
    token = os.environ.get("EVAL_HUB_TOKEN") or TOKEN_FILE.read_text().strip()
    if args.command != "evaluate":
        headers = {"Authorization": f"Bearer {token}", "X-Tenant": args.tenant}
        with httpx.Client(
            base_url=args.url, headers=headers, timeout=PROVIDER_REQUEST_TIMEOUT_SECONDS
        ) as client:
            provider_command(client, args)
        return
    with SyncEvalHubClient(base_url=args.url, auth_token=token, tenant=args.tenant) as client:
        score = evaluate(client, args)
    if args.experiment:
        log_score(args.experiment, score)
    if args.base_cache_key:
        if score["phase"] != "base":
            raise ValueError("Only a base result can be stored in the base cache")
        score = save_base(score, args.base_cache_key)
    write_output(args.output, json.dumps(score, sort_keys=True))


def log_score(experiment: str, score: dict) -> None:
    with MlflowEvalsClient.from_env() as client:
        client.log_finished_run(
            experiment,
            {f"telecom_qa.{metric}": score[metric] for metric in METRICS},
            run_name=f"eval-hub-{score['job_id']}",
            run_tags={
                "noka.run_id": score["run_id"],
                "noka.eval_hub.job_id": score["job_id"],
                "noka.eval_hub.phase": score["phase"],
                "noka.eval_hub.benchmark": BENCHMARK_ID,
            },
        )


def write_output(path: Path, contents: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(contents, encoding="utf-8")


def provider_command(client: httpx.Client, args) -> None:
    if args.command == "register":
        print(register_provider(client, args.image))
        return
    response = client.get(f"{PROVIDERS_PATH}/{args.provider_id}")
    response.raise_for_status()
    candidate = json.loads(args.candidate.read_bytes())
    key, score = load_base(candidate, response.json(), args.serving_runtime)
    write_output(args.key_output, key)
    write_output(args.score_output, score)


if __name__ == "__main__":
    main()
