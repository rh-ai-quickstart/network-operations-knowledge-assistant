"""Store the base Telecom QA score by immutable benchmark and model identity."""

import hashlib
import json
from contextlib import closing

from botocore.exceptions import ClientError
from common.s4 import PIPELINE_RECEIPT_PREFIX, S4Settings, s4_client
from common.telecom_gate import BENCHMARK_ID, SAMPLE_COUNT, correct_count

CACHE_MISS = "miss"
MISSING_OBJECT_CODES = {"404", "NoSuchKey", "NotFound"}
CONDITIONAL_WRITE_CODES = {"412", "PreconditionFailed", "409", "ConditionalRequestConflict"}


def cache_key(candidate: dict, provider: dict, serving_runtime: dict) -> str:
    (benchmark,) = [entry for entry in provider["benchmarks"] if entry["id"] == BENCHMARK_ID]
    image = provider["runtime"]["k8s"]["image"]
    if "@sha256:" not in image:
        raise ValueError("Base score caching requires a digest-pinned Eval Hub adapter")
    identity = {
        "base_model": candidate["base_model"],
        "base_revision": candidate["base_revision"],
        "benchmark": benchmark,
        "num_samples": SAMPLE_COUNT,
        "provider_id": provider["resource"]["id"],
        "runtime": provider["runtime"],
        "serving_runtime": serving_runtime,
    }
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    return f"{PIPELINE_RECEIPT_PREFIX}/base-{BENCHMARK_ID}-{digest}.json"


def read_score(client, bucket: str, key: str) -> dict | None:
    try:
        with closing(client.get_object(Bucket=bucket, Key=key)["Body"]) as body:
            score = json.load(body)
    except ClientError as error:
        if error.response.get("Error", {}).get("Code") not in MISSING_OBJECT_CODES:
            raise
        return None
    if score["phase"] != "base" or score["cache_key"] != key:
        raise ValueError("Base score cache identity mismatch")
    correct_count(score)
    return score


def load_base(candidate: dict, provider: dict, serving_runtime: dict) -> tuple[str, str]:
    settings = S4Settings.from_env()
    key = cache_key(candidate, provider, serving_runtime)
    score = read_score(s4_client(settings), settings.bucket, key)
    return key, json.dumps(score, sort_keys=True) if score else CACHE_MISS


def save_base(score: dict, key: str) -> dict:
    settings = S4Settings.from_env()
    client = s4_client(settings)
    evidence = {**score, "cache_key": key}
    try:
        client.put_object(
            Bucket=settings.bucket, Key=key, Body=json.dumps(evidence).encode(), IfNoneMatch="*"
        )
    except ClientError as error:
        if error.response.get("Error", {}).get("Code") not in CONDITIONAL_WRITE_CODES:
            raise
        winner = read_score(client, settings.bucket, key)
        if winner is None:
            raise
        return winner
    return evidence
