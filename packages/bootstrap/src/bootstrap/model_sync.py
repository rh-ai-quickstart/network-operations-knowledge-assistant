"""Stage the served model into S4 and the platform MLflow registry.

Runs as a post-install/post-upgrade hook in two modes:

- HF snapshot mode (the llm-service paths, cpu/gpu, driven by
  MODEL_ID): the full HuggingFace repo snapshot. Deliberately
  decoupled from the model-cache PVC: that volume is RWO with
  zone-level node affinity (EBS CSI WaitForFirstConsumer), so a
  separate pod mounting it can be scheduled onto a node the volume is
  not attached to and block forever on Multi-Attach. Instead the
  snapshot is fetched from HuggingFace into scratch space (the
  predictor does the same into the PVC, in parallel) and uploaded to
  S4.
- single-file mode (the cpu-dev path, driven by MODEL_URL): the one
  GGUF the llama-server path serves, downloaded over plain HTTP (a
  GGUF repo holds every quant — snapshot_download would pull 100+ GB).
  See sync_single_file_model.

The S4 copy is the durable fallback and the source recorded in the
platform MLflow model registry. The PVC remains the serving source on
every subsequent deploy (vLLM's HF cache reuse); restoring from S4 is
manual (see README).
"""

import logging
import os
from pathlib import Path
from urllib.parse import urlparse

from common.mlflow import (
    find_model_version,
    register_model_version,
    resolve_model_version,
)
from common.s4 import S4Settings, ensure_bucket, remote_etag, s4_client

from bootstrap.artifacts import download_url

logger = logging.getLogger(__name__)

DEFAULT_MODEL_ID = "openai/gpt-oss-20b"
DEFAULT_SCRATCH_DIR = "/scratch"
# Shared by the fresh path (_register_mlflow) and the marker-present
# branch so both log identically when MLflow is not configured.
MLFLOW_UNSET_SKIP_MESSAGE = (
    "MLflow registration skipped (MLFLOW_TRACKING_URI/MLFLOW_WORKSPACE unset)"
)
# gpt-oss repos carry two full-weight duplicates (original/ BF16,
# metal/model.bin) on top of the MXFP4 safetensors vLLM reads; the full
# repo overflows the sync pod's ephemeral-storage limit and the S4 volume.
IGNORE_PATTERNS = ("original/*", "metal/*")
# Written after the last snapshot file; its presence is the "already
# staged" signal, so a job that died mid-upload re-uploads instead of
# leaving a partial copy (single-file mode checks the object itself).
COMPLETE_MARKER = "_complete"


class ModelSyncError(Exception):
    """Model sync failed (download or cache-layout error)."""


def sync_model(
    settings: S4Settings | None = None,
    client=None,
    model_id: str | None = None,
    scratch_dir: str | Path | None = None,
    downloader=None,
    model_url: str | None = None,
    version_resolver=None,
    url_downloader=None,
    version_finder=None,
) -> dict[str, str]:
    """Mirror the model into S4 once and register it in MLflow.

    MODEL_URL (or the model_url argument) selects single-file mode —
    the cpu-dev GGUF path (sync_single_file_model); without it the
    HuggingFace snapshot path runs (MODEL_ID). The snapshot path skips
    the download entirely when S4 already holds a complete copy
    (completion marker present), but the marker gates only the
    download/upload: a run whose registration failed (or a fresh MLflow
    DB against a surviving S4 bucket) still registers, so a Job retry
    never exits 0 with the model unregistered. The registration consult
    matches on name AND source: a version registered at a different
    source (e.g. MODEL_ID swapped under a constant MLFLOW_MODEL_NAME)
    does not count as registered, so the new S4 copy gets its own
    version. Returns ``{s3_url: local_path}``.
    """
    settings = settings or S4Settings.from_env()
    client = client or s4_client(settings)
    if model_url or os.environ.get("MODEL_URL"):
        return sync_single_file_model(
            settings=settings,
            client=client,
            model_url=model_url,
            scratch_dir=scratch_dir,
            version_resolver=version_resolver,
            url_downloader=url_downloader,
        )
    model_id = model_id or os.environ.get("MODEL_ID", DEFAULT_MODEL_ID)
    scratch_dir = Path(scratch_dir or os.environ.get("MODEL_SCRATCH_DIR", DEFAULT_SCRATCH_DIR))
    if downloader is None:
        downloader = download_snapshot
    version_finder = version_finder or find_model_version

    prefix = model_s3_prefix(model_id)
    ensure_bucket(client, settings.bucket)
    s3_url = f"s3://{settings.bucket}/{prefix}"
    registry_name = _snapshot_registry_name(model_id)

    if _s4_has_model(client, settings.bucket, prefix):
        logger.info("model already staged in S4; checking MLflow registration")
        if _mlflow_configured():
            if version_finder(registry_name, s3_url) is None:
                _register_mlflow(registry_name, s3_url)
        else:
            logger.info(MLFLOW_UNSET_SKIP_MESSAGE)
        return {s3_url: "(already staged)"}

    snapshot_dir = downloader(model_id, scratch_dir)
    if not snapshot_dir.is_dir():
        raise ModelSyncError(f"downloader returned no snapshot directory: {snapshot_dir}")
    uploaded = upload_snapshot(client, settings.bucket, prefix, snapshot_dir)
    logger.info("model sync complete: %d files at %s", len(uploaded), s3_url)
    _register_mlflow(registry_name, s3_url)
    return {s3_url: str(snapshot_dir)}


def sync_single_file_model(
    settings: S4Settings | None = None,
    client=None,
    model_url: str | None = None,
    scratch_dir: str | Path | None = None,
    version_resolver=None,
    url_downloader=None,
) -> dict[str, str]:
    """Stage the single served file (cpu-dev GGUF) into S4 and MLflow.

    The cpu-dev path serves one GGUF behind an HTTP URL
    (serving.cpu.modelUrl), not an HF repo, so it is fetched with a
    plain HTTP download (bearer HF_TOKEN when set — the same contract
    as the llama-server entrypoint) instead of snapshot_download. The
    file uploads under ``s3://<bucket>/models/<name>/`` with the
    completion marker and registers as a version of the MLflow model
    ``<name>`` (MLFLOW_MODEL_NAME; the chart derives it from
    serving.cpu.modelRegistry.modelName). The registry is consulted
    first: a version already staged by another hook (the bootstrap
    fetch-artifacts self-stage, which runs at a lower hook weight)
    whose S4 source object still exists means there is nothing to do,
    so the two stagers never duplicate work; a registered version
    whose source object is gone (bucket reprovisioned) falls through
    to re-staging so the durable S4 copy is restored. A run that died
    between upload and register finds the staged file and only
    registers.
    """
    settings = settings or S4Settings.from_env()
    client = client or s4_client(settings)
    model_url = model_url or os.environ.get("MODEL_URL", "")
    if not model_url:
        raise ModelSyncError("single-file model sync requires MODEL_URL")
    scratch_dir = Path(scratch_dir or os.environ.get("MODEL_SCRATCH_DIR", DEFAULT_SCRATCH_DIR))
    version_resolver = version_resolver or resolve_model_version
    url_downloader = url_downloader or download_url

    name = _single_file_registry_name(model_url)
    if _mlflow_configured():
        version = version_resolver(name)
        if version is not None:
            if _s4_source_exists(client, version["source"]):
                logger.info(
                    "MLflow model %s already registered (version %s); nothing to do",
                    name,
                    version["version"],
                )
                return {version["source"]: "(already registered)"}
            logger.warning(
                "MLflow model %s version %s source %s is missing from S4; re-staging",
                name,
                version["version"],
                version["source"],
            )

    file_name = Path(urlparse(model_url).path).name
    prefix = model_s3_prefix(name)
    ensure_bucket(client, settings.bucket)
    stage_dir = scratch_dir / name
    destination = stage_dir / file_name
    source = f"s3://{settings.bucket}/{prefix}/{file_name}"
    if not _s4_source_exists(client, source):
        stage_dir.mkdir(parents=True, exist_ok=True)
        try:
            url_downloader(model_url, destination, os.environ.get("HF_TOKEN", ""))
        except Exception as error:  # noqa: BLE001 - surfaced as a sync failure
            raise ModelSyncError(f"download of {model_url} failed: {error}") from error
        if not destination.is_file():
            raise ModelSyncError(f"download produced no file at {destination}")
        # A stale marker (modelUrl filename changed under the same
        # registry name) would make upload_snapshot a no-op.
        client.delete_object(Bucket=settings.bucket, Key=f"{prefix}/{COMPLETE_MARKER}")
        upload_snapshot(client, settings.bucket, prefix, stage_dir)
    _register_mlflow(name, source)
    return {source: str(destination)}


def model_s3_prefix(model_id: str) -> str:
    """S3 key prefix for a model id ("org/name" -> "models/org/name")."""
    return f"models/{model_id}"


def download_snapshot(model_id: str, scratch_dir: Path) -> Path:
    """Fetch the model from HuggingFace into scratch_dir (HF cache layout).

    Returns the snapshot directory (symlinks into ``blobs/``, revision
    pinned by ``refs/main`` — huggingface_hub resolves it). Uses the
    ambient HF_TOKEN when set; anonymous access works for ungated models
    such as gpt-oss-20b. The original/ and metal/ weight duplicates are
    excluded (see IGNORE_PATTERNS) — vLLM serves the MXFP4 safetensors
    only.
    """
    from huggingface_hub import snapshot_download

    logger.info("downloading %s from HuggingFace into %s", model_id, scratch_dir)
    try:
        return Path(
            snapshot_download(
                repo_id=model_id, cache_dir=str(scratch_dir), ignore_patterns=IGNORE_PATTERNS
            )
        )
    except Exception as error:  # noqa: BLE001 - surfaced as a sync failure
        raise ModelSyncError(f"HuggingFace download of {model_id} failed: {error}") from error


def upload_snapshot(client, bucket: str, prefix: str, snapshot_dir: Path) -> list[str]:
    """Upload every snapshot file to ``s3://bucket/prefix/`` unless staged.

    Staged means the completion marker is present; a partial upload has
    no marker and is re-uploaded (object writes are idempotent
    overwrites). Returns the S3 keys written, marker included (empty
    when S4 already holds a complete copy).
    """
    marker_key = f"{prefix}/{COMPLETE_MARKER}"
    if marker_key in _list_prefix_keys(client, bucket, prefix):
        logger.info("skip (already in S4): %s", prefix)
        return []

    keys: list[str] = []
    for path in sorted(snapshot_dir.rglob("*")):
        # Snapshot entries are symlinks into blobs/; is_file() follows them.
        if not path.is_file():
            continue
        key = f"{prefix}/{path.relative_to(snapshot_dir).as_posix()}"
        logger.info("uploading %s (%d bytes)", key, path.stat().st_size)
        client.upload_file(str(path), bucket, key)
        keys.append(key)
    client.put_object(Bucket=bucket, Key=marker_key, Body=b"")
    keys.append(marker_key)
    return keys


def _list_prefix_keys(client, bucket: str, prefix: str) -> set[str]:
    """Every object key under ``prefix``, following S3 pagination.

    A single ``list_objects_v2`` call returns at most 1000 keys, and a
    model prefix holds one object per snapshot file — a large snapshot
    would silently truncate the staged check (and re-upload a complete
    copy) without the continuation-token loop.
    """
    keys: set[str] = set()
    request: dict = {"Bucket": bucket, "Prefix": prefix}
    while True:
        page = client.list_objects_v2(**request)
        keys.update(entry["Key"] for entry in page.get("Contents", []))
        token = page.get("NextContinuationToken")
        if not token:
            return keys
        request["ContinuationToken"] = token


def _s4_has_model(client, bucket: str, prefix: str) -> bool:
    return f"{prefix}/{COMPLETE_MARKER}" in _list_prefix_keys(client, bucket, prefix)


def _s4_source_exists(client, source: str) -> bool:
    """True when the S3 object an ``s3://`` source URI points at exists.

    Non-S3 sources cannot be checked with this client and count as
    present — re-staging one would mint a duplicate registry version on
    every deploy. A source in a bucket this client cannot see (e.g. an
    old bucket name) heads as missing and does trigger a re-stage.
    """
    parsed = urlparse(source)
    if parsed.scheme != "s3" or not parsed.netloc or not parsed.path:
        logger.warning("cannot verify model source %s; treating as present", source)
        return True
    return remote_etag(client, parsed.netloc, parsed.path.lstrip("/")) is not None


def _snapshot_registry_name(model_id: str) -> str:
    """Registration name for the snapshot path: MLFLOW_MODEL_NAME or the
    model id's short name."""
    return os.environ.get("MLFLOW_MODEL_NAME") or model_id.split("/")[-1]


def _single_file_registry_name(model_url: str) -> str:
    """Registration name for single-file mode: MLFLOW_MODEL_NAME (the
    chart derives it from serving.cpu.modelRegistry.modelName) or, for
    direct CLI use, the downloaded file's stem (extension stripped)."""
    return os.environ.get("MLFLOW_MODEL_NAME") or Path(urlparse(model_url).path).stem


def _mlflow_configured() -> bool:
    """True when the platform MLflow connection env is set."""
    return bool(os.environ.get("MLFLOW_TRACKING_URI") and os.environ.get("MLFLOW_WORKSPACE"))


def _register_mlflow(name: str, source: str) -> None:
    """Register the S4 copy in the platform MLflow (no-op when unset)."""
    if not _mlflow_configured():
        logger.info(MLFLOW_UNSET_SKIP_MESSAGE)
        return
    version = register_model_version(name=name, source=source)
    logger.info("registered MLflow model %s version %s -> %s", name, version, source)
