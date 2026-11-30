"""Fetch pre-built artifacts from the S4 bucket (CPU-path bootstrap).

On a fresh no-GPU cluster this pulls the once-trained fine-tuned student
model (pre-converted GGUF) so the full demo runs without reproducing the
training pipeline. Only artifacts with an in-cluster consumer belong here:
the SDG outputs and eval questions are deliberately NOT fetched — the SDG
and OSFT stages are notebook/GPU-path only and evals run in CI against the
fixtures shipped inside the evals package, so nothing in-cluster read the
copies this job used to download (APPENG-7096).

When MLFLOW_MODEL_NAME is set (chart: serving.cpu.modelRegistry), the
served GGUF is resolved through the platform MLflow model registry instead
of a hardcoded S3 key: the registered version's ``s3://`` source is
downloaded ETag-idempotently, so every deploy reuses the staged copy. A
fresh cluster with an empty registry self-stages once — download from
MODEL_URL, upload to S4, register the version — after which the registry
is the single source of truth. The served model's local destination and
S3 key follow serving.cpu.modelPath (SERVED_MODEL_PATH env, set by the
chart), so serving a different GGUF never collides with the default one.
"""

import logging
import os
import shutil
import urllib.request
from pathlib import Path

from bootstrap.mlflow_registry import register_model_version, resolve_model_version
from bootstrap.s4 import S4Settings, file_md5_etag, remote_etag, s4_client

logger = logging.getLogger(__name__)

# S3 key -> default local destination (relative to ARTIFACTS_DIR).
# Every entry must have an in-cluster consumer: the served GGUF is read by
# llama-server off the shared models volume. sdg/sdg_output.jsonl (SDG
# notebook output, consumed by the GPU-path TrainJob) and the eval
# questions (CI reads the fixtures shipped in packages/evals) have none —
# do not re-add them.
DEFAULT_ARTIFACTS = {
    "models/gpt-oss-20b.gguf": "models/gpt-oss-20b.gguf",
}
# The served-model entry of DEFAULT_ARTIFACTS. In registry mode its S3
# location comes from the registered version's source instead, and the
# key doubles as the staging location on a fresh cluster.
SERVED_MODEL_KEY = "models/gpt-oss-20b.gguf"
# Where the served GGUF lands, relative to ARTIFACTS_DIR — the chart sets
# this from serving.cpu.modelPath so a changed model (make deploy
# MODEL_URL=.../other.gguf) relocates both the file and its S3 key.
SERVED_MODEL_PATH_ENV = "SERVED_MODEL_PATH"
DOWNLOAD_CHUNK_BYTES = 1024 * 1024


class ArtifactError(Exception):
    """Artifact fetch failed (bad source URI or missing model source)."""


def fetch_artifacts(
    settings: S4Settings | None = None,
    artifacts: dict[str, str] | None = None,
    artifacts_dir: str | Path | None = None,
    client=None,
    version_resolver=None,
    url_downloader=None,
    version_registerer=None,
) -> dict[str, str]:
    """Download each artifact unless the local copy already matches.

    Returns a mapping of source (S3 key, or the model's s3:// URI in
    registry mode) -> local path for everything present after the run.
    Existing files with matching content are skipped (idempotent). With
    MLFLOW_MODEL_NAME set, the served model is resolved through (and
    self-staged into) the platform MLflow registry.
    """
    settings = settings or S4Settings.from_env()
    artifacts = dict(artifacts) if artifacts is not None else dict(DEFAULT_ARTIFACTS)
    artifacts_dir = Path(artifacts_dir or os.environ.get("ARTIFACTS_DIR", "artifacts"))
    client = client or s4_client(settings)
    version_resolver = version_resolver or resolve_model_version
    url_downloader = url_downloader or download_url
    version_registerer = version_registerer or register_model_version

    results: dict[str, str] = {}
    # The served model is optional in the caller's map (None when absent).
    model_destination = artifacts.pop(SERVED_MODEL_KEY, None)
    registry_name = os.environ.get("MLFLOW_MODEL_NAME", "")
    if registry_name:
        # Registry mode: the destination follows the chart's
        # serving.cpu.modelPath (SERVED_MODEL_PATH env) so a changed
        # MODEL_URL lands the file where llama-server looks, and the
        # staging S3 key follows the destination's filename.
        destination_rel = _served_model_destination(model_destination)
        model_key = _model_s3_key(destination_rel)
        destination = artifacts_dir / destination_rel
        model_uri = _fetch_registered_model(
            settings,
            client,
            registry_name,
            model_key,
            destination,
            version_resolver,
            url_downloader,
            version_registerer,
        )
        results[model_uri] = str(destination)
    elif model_destination is not None:
        # Legacy path: the map's key IS the S3 source — fetch the model
        # from S4 only when asked to, under the given key.
        artifacts[SERVED_MODEL_KEY] = model_destination

    for key, relative_path in sorted(artifacts.items()):
        destination = artifacts_dir / relative_path
        _fetch_s3_object(client, settings.bucket, key, destination)
        results[key] = str(destination)
    return results


def download_url(url: str, destination: Path, token: str = "") -> None:
    """Stream a file download to destination (bearer auth when token set)."""
    request = urllib.request.Request(url)
    if token:
        request.add_header("Authorization", f"Bearer {token}")
    logger.info("downloading %s -> %s", url, destination)
    with urllib.request.urlopen(request) as response, destination.open("wb") as handle:
        shutil.copyfileobj(response, handle, DOWNLOAD_CHUNK_BYTES)


def _fetch_registered_model(
    settings: S4Settings,
    client,
    name: str,
    model_key: str,
    destination: Path,
    version_resolver,
    url_downloader,
    version_registerer,
) -> str:
    """Fetch the served GGUF via the MLflow registry; self-stage once.

    Returns the model's s3:// URI. Resolution failure (empty registry,
    e.g. a fresh cluster) falls back to one-time staging: populate the
    S4 object at model_key from MODEL_URL when missing, then register
    the version.
    """
    version = version_resolver(name)
    if version is None:
        source = _stage_model_once(
            settings, client, name, model_key, destination, url_downloader, version_registerer
        )
    else:
        source = version["source"]
        logger.info("resolved MLflow model %s version %s -> %s", name, version["version"], source)
    bucket, key = _parse_s3_uri(source)
    _fetch_s3_object(client, bucket, key, destination)
    return source


def _stage_model_once(
    settings: S4Settings,
    client,
    name: str,
    model_key: str,
    destination: Path,
    url_downloader,
    version_registerer,
) -> str:
    """Populate S4 and the registry for a not-yet-registered model."""
    if remote_etag(client, settings.bucket, model_key) is None:
        url = os.environ.get("MODEL_URL", "")
        if not url:
            raise ArtifactError(
                f"{name} is not registered in the MLflow registry, S4 has no "
                f"{model_key}, and MODEL_URL is not set — cannot stage "
                "the served model"
            )
        logger.info("staging %s from MODEL_URL into S4 (one-time)", name)
        destination.parent.mkdir(parents=True, exist_ok=True)
        url_downloader(url, destination, os.environ.get("HF_TOKEN", ""))
        client.upload_file(str(destination), settings.bucket, model_key)
    source = f"s3://{settings.bucket}/{model_key}"
    version_registerer(name=name, source=source)
    logger.info("registered MLflow model %s -> %s", name, source)
    return source


def _served_model_destination(map_entry: str | None) -> str:
    """Where the served GGUF lands, relative to ARTIFACTS_DIR.

    Precedence: the SERVED_MODEL_PATH env (the chart sets it from
    serving.cpu.modelPath, so a changed MODEL_URL relocates the file),
    the caller's artifact-map entry, then the default key.
    """
    return os.environ.get(SERVED_MODEL_PATH_ENV) or map_entry or SERVED_MODEL_KEY


def _model_s3_key(destination_rel: str) -> str:
    """S3 key for the served GGUF — follows the destination's filename."""
    return f"models/{Path(destination_rel).name}"


def _fetch_s3_object(client, bucket: str, key: str, destination: Path) -> None:
    """Download bucket/key to destination unless already current."""
    if _already_current(client, bucket, key, destination):
        logger.info("skip (up to date): %s", key)
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    logger.info("fetching %s/%s -> %s", bucket, key, destination)
    client.download_file(bucket, key, str(destination))


def _parse_s3_uri(uri: str) -> tuple[str, str]:
    """Split an s3://bucket/key URI into (bucket, key)."""
    prefix = "s3://"
    if not uri.startswith(prefix):
        raise ArtifactError(f"unsupported model source (expected s3://bucket/key): {uri}")
    bucket, _, key = uri[len(prefix) :].partition("/")
    if not bucket or not key:
        raise ArtifactError(f"unsupported model source (expected s3://bucket/key): {uri}")
    return bucket, key


def _already_current(client, bucket: str, key: str, destination: Path) -> bool:
    """True when the local file exists and matches the remote ETag."""
    if not destination.is_file():
        return False
    etag = remote_etag(client, bucket, key)
    if etag is None:
        logger.warning("missing in S4 (keeping any local copy): %s", key)
        return True
    return etag == file_md5_etag(destination)
