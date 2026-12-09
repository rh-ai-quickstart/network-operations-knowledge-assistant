"""Resolve comparison inputs to immutable references before compiling the pipeline."""

import json
from urllib.parse import quote

from noka_pipeline.compile import config_from_values

from .cluster import UpError, command, request
from .config import COMMIT_SHA, EVAL_IMAGES, PINNED_IMAGE, RUN_LOCAL_EMBEDDING

MCQ_DATASET = "GSMA/ot-lite"
HF_API = "https://huggingface.co/api"
HF_DEFAULT_REF = "main"


def _pin_image(option: str, image: str) -> str:
    if PINNED_IMAGE.fullmatch(image):
        return image
    try:
        digest = command(
            "skopeo", "inspect", "--no-tags", "--format", "{{.Digest}}", f"docker://{image}"
        ).strip()
    except UpError as error:
        raise UpError(
            f"Cannot resolve {option} from {image}. {error} "
            "Publish the configured tag, authenticate to its registry, or supply the image explicitly."
        ) from error
    pinned = f"{image}@{digest}"
    if not PINNED_IMAGE.fullmatch(pinned):
        raise UpError(f"Missing SHA-256 digest for {option} from {image}.")
    return pinned


def _hf_sha(kind: str, repo: str) -> str:
    url = f"{HF_API}/{kind}/{quote(repo, safe='/')}/revision/{HF_DEFAULT_REF}"
    try:
        revision = json.loads(request(url)).get("sha")
    except (OSError, ValueError) as error:
        raise UpError(f"Cannot resolve Hugging Face {kind}/{repo}@{HF_DEFAULT_REF}.") from error
    if not isinstance(revision, str) or not COMMIT_SHA.fullmatch(revision):
        raise UpError(f"Hugging Face returned no commit SHA for {kind}/{repo}@{HF_DEFAULT_REF}.")
    return revision


def _resolve_image(target: dict, key: str, option: str, fallback: str) -> None:
    configured = target.get(key)
    pinned = _pin_image(option, configured or fallback)
    if pinned != configured:
        print(f"Resolved {option}={pinned}", flush=True)
    target[key] = pinned


def _resolve_revision(target: dict, key: str, option: str, kind: str, repo: str) -> None:
    if not target[key]:
        target[key] = _hf_sha(kind, repo)
        print(f"Resolved {option}={target[key]}", flush=True)


def _chart_image(image: dict) -> str:
    return f"{image['repository']}:{image['tag']}"


def resolve_comparison_pins(values: dict) -> None:
    pipeline = values["pipelines"]
    compiled = config_from_values(values)
    for key, option in EVAL_IMAGES.items():
        _resolve_image(pipeline["evalImages"], key, option, getattr(compiled.images, key))
    pipeline["evalVllmImage"] = pipeline["evalImages"]["vllm"]

    rag = pipeline["evalRag"]
    _resolve_image(rag, "ogxImage", "EVAL_OGX_IMAGE", _chart_image(values["ogx-ai"]["image"]))
    _resolve_image(
        rag, "databaseImage", "EVAL_PGVECTOR_IMAGE", _chart_image(values["pgvector"]["image"])
    )
    _resolve_revision(
        values["osft"], "baseRevision", "OSFT_BASE_REVISION", "models", compiled.base_model
    )
    _resolve_revision(pipeline, "evalMcqRevision", "EVAL_MCQ_REVISION", "datasets", MCQ_DATASET)
    embedding = pipeline["evalEmbedding"]
    if embedding["url"] == RUN_LOCAL_EMBEDDING:
        _resolve_revision(
            embedding,
            "revision",
            "EVAL_EMBEDDING_REVISION",
            "models",
            values["embedding"]["modelId"],
        )

    for option, value in (
        ("EVAL_EMBEDDING_URL", embedding["url"]),
        ("EVAL_OGX_STORAGE", rag["ogxStorage"]),
        ("EVAL_PGVECTOR_STORAGE", rag["databaseStorage"]),
        ("EVAL_BASE_GPU_STORAGE", compiled.vllm_resources["requests"]["ephemeral-storage"]),
        (
            "EVAL_CANDIDATE_GPU_STORAGE",
            compiled.candidate_resources["requests"]["ephemeral-storage"],
        ),
        ("EVAL_RETRIEVAL_PROBE_QUERY", rag["retrievalProbeQuery"]),
    ):
        print(f"Using {option}={value}", flush=True)
