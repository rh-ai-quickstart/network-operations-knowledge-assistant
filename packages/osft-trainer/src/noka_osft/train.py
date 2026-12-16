"""Run Training Hub OSFT and publish its final Hugging Face checkpoint."""

import json
import logging
import math
import os
import re
import shutil
import tempfile
import time
from dataclasses import asdict
from pathlib import Path

from common.checkpoint_manifest import write_manifest
from common.s4 import S4Settings, s4_client

from noka_osft.checkpoint_store import (
    CheckpointUploadError,
    download_checkpoint,
    upload_checkpoint,
    uploaded_checkpoint_uri,
)
from noka_osft.config import TrainConfig
from noka_osft.rank_placement import coordinate_training_launch, reassign_node_rank
from noka_osft.samples import SampleError, parse_samples, write_samples
from noka_osft.sources import read_train_data
from noka_osft.worker import training_worker

logger = logging.getLogger(__name__)

METADATA_FILENAME = "train_metadata.json"
CHECKPOINT_NAME_ENV = "CHECKPOINT_NAME"
TARGET_PATTERNS_ENV = "OSFT_TARGET_PATTERNS"
IGNORE_LABEL = -100
QWEN3_ROTARY_BUFFERS = {"model.rotary_emb.inv_freq", "model.rotary_emb.original_inv_freq"}
SAFETENSORS_INDEX = "model.safetensors.index.json"
# mini_trainer/osft_utils.py MODEL_CONFIGS["gpt-oss"]. Explicit patterns
# preserve the backend's GPT-OSS targets for resumed checkpoints with arbitrary paths.
GPT_OSS_TARGETS = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj"]


def _target_patterns(config: TrainConfig) -> list[str] | None:
    """SVD adapter targets: GPT-OSS defaults, overridable per deploy.

    Fewer patterns shrink the target weights' GPU footprint during the
    shard load and the SVD — the escape hatch when a card sits at a
    knife-edge memory ceiling (q,v is the classic LoRA target set).
    """
    override = os.getenv(TARGET_PATTERNS_ENV, "").strip()
    if override:
        patterns = [pattern.strip() for pattern in override.split(",") if pattern.strip()]
        if not patterns or any(
            not re.fullmatch(r"[A-Za-z0-9_]+\.[A-Za-z0-9_]+", pattern) for pattern in patterns
        ):
            raise ValueError(
                f"{TARGET_PATTERNS_ENV} must be comma-separated module.weight names "
                f"(e.g. {','.join(GPT_OSS_TARGETS[:2])}), got {override!r}"
            )
        return patterns
    if "gpt-oss" in config.base_model.lower():
        return GPT_OSS_TARGETS
    return None


def _preserve_failure_logs(work_dir: Path, settings: S4Settings) -> None:
    """Keep the failed attempt's training logs past the tempdir cleanup.

    mini_trainer writes per-node training logs inside the scratch dir
    that this module deletes on exit — and the scratch is a pod-local
    emptyDir, so a local copy dies with the pod too. When S4 is
    configured the logs are uploaded instead, where they outlive the
    run. Best-effort by design: diagnostics must never mask the
    training failure that triggered them.
    """
    logs = sorted(work_dir.glob("training_log_*"))
    if not logs:
        return
    stamp = f"{time.strftime('%Y%m%d-%H%M%S')}-{work_dir.name}"
    if settings.configured():
        try:
            client = s4_client(settings)
            for log in logs:
                client.put_object(
                    Bucket=settings.bucket,
                    Key=f"failed-run-logs/{stamp}/{log.name}",
                    Body=log.read_bytes(),
                    ContentType="text/plain",
                )
            logger.warning(
                "uploaded failed-attempt training logs to s3://%s/failed-run-logs/%s",
                settings.bucket,
                stamp,
            )
            return
        except Exception as error:  # noqa: BLE001 - best-effort diagnostics
            logger.warning("could not upload failed training logs: %s", error)
    keep = work_dir.parent / "failed-run-logs" / stamp
    try:
        keep.mkdir(parents=True, exist_ok=True)
        for log in logs:
            shutil.copy2(log, keep / log.name)
        logger.warning("preserved failed-attempt training logs at %s", keep)
    except OSError as error:
        logger.warning("could not preserve failed training logs: %s", error)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    run_training(TrainConfig.from_cli(argv))
    return 0


def resolve_checkpoint_name(output_dir: str) -> str:
    """S3 segment for the upload: the TrainJob env, else the dir name."""
    return os.environ.get(CHECKPOINT_NAME_ENV) or Path(output_dir).name


def preflight_upload(config: TrainConfig, settings: S4Settings) -> None:
    """Refuse misconfiguration BEFORE the model download and GPU time.

    Two failure modes that would otherwise look like success: an
    in-cluster run with no S4 env (the checkpoint dies with the
    emptyDir pod, exit 0), and a reused checkpoint name (the upload is
    a marker-skip no-op, the fresh run is silently discarded).
    """
    if config.upload_required and not settings.configured():
        raise CheckpointUploadError(
            "--upload-required is set but the S4 env is not configured — "
            "refusing to train into a pod that cannot upload its checkpoint"
        )
    if not settings.configured():
        return
    checkpoint_name = resolve_checkpoint_name(config.output_dir)
    existing = uploaded_checkpoint_uri(config.base_model, checkpoint_name, settings=settings)
    if existing:
        raise CheckpointUploadError(
            f"checkpoint name {checkpoint_name!r} already uploaded ({existing}) — "
            "bump it for a new run (chart: osft.checkpointName / env: "
            f"{CHECKPOINT_NAME_ENV}); refusing to discard a fresh training run"
        )


def run_training(config: TrainConfig) -> Path | None:
    """Launch training once per node. The coordinator publishes the checkpoint."""
    # Before any model download or GPU time: when the pool is mixed, move
    # torchrun rank 0 (the pod that stages the full model in CPU RAM) onto
    # a node that can hold it. training_hub's get_torchrun_params and the
    # publish check below both read PET_NODE_RANK afterwards.
    reassign_node_rank()
    settings = S4Settings.from_env(default_bucket="")
    preflight_upload(config, settings)
    output_dir = Path(config.output_dir).resolve()
    if output_dir.exists() and (not output_dir.is_dir() or any(output_dir.iterdir())):
        raise FileExistsError(f"checkpoint output must be empty: {output_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="noka-osft-", dir=output_dir.parent) as scratch:
        work_dir = Path(scratch)
        model_path = _resolve_model_source(config, work_dir, settings)
        samples_path = work_dir / "messages.jsonl"
        samples = parse_samples(read_train_data(config.train_data_path, settings).splitlines())
        write_samples(samples, samples_path)
        data_path = work_dir / "data.jsonl"
        sample_count = _prepare_dataset(model_path, samples_path, data_path, config.max_seq_len)
        # Model and data are local on this pod: block until every pod is
        # ready before launching torchrun, so no pod's NCCL bootstrap
        # races rank 0's slower model fetch (peers exhaust NCCL connect
        # retries against a not-yet-listening rank 0 and the run dies).
        coordinate_training_launch()
        try:
            _train(config, model_path, data_path, work_dir)
        except BaseException:
            _preserve_failure_logs(work_dir, settings)
            raise
        # training_hub/utils.py get_torchrun_params consumes PET_NODE_RANK.
        if int(os.getenv("PET_NODE_RANK", "0")) != 0:
            return None
        _publish_checkpoint(config, settings, work_dir, output_dir, sample_count)
    return output_dir


def _resolve_model_source(config: TrainConfig, work_dir: Path, settings: S4Settings) -> str:
    resume = config.resume_from_checkpoint
    if resume.startswith("s3://"):
        staged = work_dir / "resume"
        logger.info("staging resume checkpoint %s to %s", resume, staged)
        download_checkpoint(resume, staged, settings=settings)
        _verify_parent(staged, config)
        return str(staged)
    if resume:
        _verify_parent(Path(resume), config)
        return resume
    if config.base_revision:
        from huggingface_hub import snapshot_download

        return snapshot_download(config.base_model, revision=config.base_revision)
    return config.base_model


PARENT_PLAN_FIELDS = ("unfreeze_rank_ratio", "target_patterns")


def _verify_parent(parent: Path, config: TrainConfig) -> None:
    metadata_path = parent / METADATA_FILENAME
    if not metadata_path.is_file():
        logger.warning(
            "parent checkpoint has no %s; skipping parent verification", METADATA_FILENAME
        )
        return
    metadata = json.loads(metadata_path.read_bytes())
    # The base model must always match; the revision only when this run pins one.
    if metadata.get("base_model") != config.base_model:
        raise ValueError(
            f"parent checkpoint base model {metadata.get('base_model')!r} does not match "
            f"this run's base model {config.base_model!r}"
        )
    if config.base_revision and metadata.get("base_revision") != config.base_revision:
        raise ValueError(
            f"parent checkpoint base revision {metadata.get('base_revision')!r} does not "
            f"match the pinned {config.base_revision!r}"
        )
    # A plan derived from a mismatched parent silently trains the wrong
    # weights, so refuse resumes that would change the training plan.
    current_plan = {
        "unfreeze_rank_ratio": config.unfreeze_rank_ratio,
        "target_patterns": _target_patterns(config),
    }
    for field in PARENT_PLAN_FIELDS:
        if field not in metadata:
            logger.warning(
                "parent checkpoint metadata does not record %r; skipping that check", field
            )
            continue
        if metadata[field] != current_plan[field]:
            raise ValueError(
                f"parent checkpoint {field}={metadata[field]!r} differs from this run's "
                f"{current_plan[field]!r}; resuming would produce a different training plan"
            )


def _prepare_dataset(model_path: str, samples_path: Path, data_path: Path, limit: int) -> int:
    # instructlab/training/data_process.py process_messages_into_input_ids
    # filters long rows. Reuse its chat masking and clip the aligned arrays
    # before sending the processed JSONL to Training Hub instead.
    from instructlab.training.data_process import configure_tokenizer, unmask_sample

    tokenizer = configure_tokenizer(model_path)
    count = 0
    right_truncated = 0
    max_observed_len = 0
    with (
        samples_path.open(encoding="utf-8") as samples,
        data_path.open("w", encoding="utf-8") as dataset,
    ):
        for line in samples:
            encoded = unmask_sample(json.loads(line), tokenizer)
            _unmask_tool_call_spans(encoded, tokenizer)
            seq_len = len(encoded["labels"])
            if seq_len > max_observed_len:
                max_observed_len = seq_len
            if seq_len > limit:
                right_truncated += 1
            example = _truncate_sample(encoded, limit)
            json.dump(example, dataset)
            dataset.write("\n")
            count += 1
    if right_truncated:
        logger.warning(
            "%d of %d training samples exceeded max_seq_len=%d (longest=%d tokens); "
            "raise OSFT_MAX_SEQ_LEN to prevent tail/EOS truncation",
            right_truncated,
            count,
            limit,
            max_observed_len,
        )
    return count


# Harmony special tokens bounding an assistant tool-call turn: a
# function-call channel opens with "<|start|>assistant to=..." and closes
# at "<|call|>" (both single tokens in the gpt-oss tokenizer).
_TOOL_CALL_START_TOKEN = "<|start|>"
_TOOL_CALL_END_TOKEN = "<|call|>"
_TOOL_CALL_TURN_PREFIX = "<|start|>assistant to="
_HARMONY_MESSAGE_TOKEN = "<|message|>"


def _require_json_arguments(decoded_tool_call: str) -> None:
    """Fail the run unless the rendered tool-call arguments are a JSON object.

    The gpt-oss template renders ``arguments|tojson``; fed the OpenAI
    wire-format string instead of the parsed dict it double-encodes the
    arguments, the fine-tuned model learns to emit the double-encoded
    form, and every tool-calling chat crashes at serving time. Catching
    it here stops the run before any GPU time is spent.
    """
    arguments = decoded_tool_call.rsplit(_HARMONY_MESSAGE_TOKEN, 1)[-1]
    arguments = arguments.split(_TOOL_CALL_END_TOKEN, 1)[0].strip()
    try:
        parsed = json.loads(arguments)
    except json.JSONDecodeError as error:
        raise ValueError(f"rendered tool-call arguments are not JSON: {arguments!r}") from error
    if not isinstance(parsed, dict) or not parsed:
        raise ValueError(
            "rendered tool-call arguments must be a single-encoded JSON object, "
            f"got {type(parsed).__name__}: {arguments!r}"
        )


def _unmask_tool_call_spans(encoded: dict, tokenizer) -> None:
    """Supervise the assistant tool-call turns instructlab leaves masked.

    instructlab's unmask_sample wraps only assistant ``content`` (and
    reasoning) fields; a tool-call turn carries ``content: null`` and its
    rendered harmony span stays fully masked — the model would get zero
    gradient on emitting the call, which the fine-tune must learn as part
    of the serving shape. Unmask every
    ``<|start|>assistant to=…<|call|>`` span — after
    ``_require_json_arguments`` has checked the rendered arguments are a
    single-encoded JSON object; the final answer and the input turns are
    untouched.
    """
    start_id = tokenizer.convert_tokens_to_ids(_TOOL_CALL_START_TOKEN)
    end_id = tokenizer.convert_tokens_to_ids(_TOOL_CALL_END_TOKEN)
    if not isinstance(start_id, int) or not isinstance(end_id, int) or start_id == end_id:
        # A tokenizer without these special tokens has no tool-call spans.
        return
    input_ids = encoded["input_ids"]
    labels = encoded["labels"]
    # Validated scan (2026-12-14): the inner window must stop only at
    # <|call|>, the prefix check must include the leading <|start|>, and
    # a non-matching window advances by ONE token — skipping ahead to
    # the window end silently swallows the real tool-call turn.
    i = 0
    while i < len(input_ids):
        if input_ids[i] == start_id:
            j = i
            while j < len(input_ids) and input_ids[j] != end_id:
                j += 1
            if j < len(input_ids):
                decoded = tokenizer.decode(input_ids[i : j + 1])
                if decoded.startswith(_TOOL_CALL_TURN_PREFIX):
                    _require_json_arguments(decoded)
                    for k in range(i, j + 1):
                        labels[k] = input_ids[k]
                    i = j + 1
                    continue
        i += 1


def _supervised_span_starts(labels: list[int]) -> list[int]:
    """Start index of every contiguous non-ignored label span."""
    starts: list[int] = []
    in_span = False
    for idx, label in enumerate(labels):
        if label != IGNORE_LABEL:
            if not in_span:
                starts.append(idx)
                in_span = True
        else:
            in_span = False
    return starts


def _truncate_sample(encoded: dict, limit: int) -> dict:
    labels = encoded["labels"]
    span_starts = _supervised_span_starts(labels)
    if not span_starts:
        raise SampleError("chat template produced no supervised tokens")
    first_target = span_starts[0]
    # Keep prompts that fit. When a prompt consumes the whole window,
    # trim its left edge to keep the answer and at least one context token.
    start = 0
    if first_target >= limit:
        start = min(len(labels) - limit, first_target - 1)
    end = start + limit
    # In multi-turn tool conversations, unmasking the early file_search call
    # pulls first_target inside [0, limit), so right-truncating at `limit`
    # would drop or clip the final assistant answer (stripping trailing
    # citation markers and the closing return token) without tripping the
    # all-IGNORE check below. Refuse to train on truncated tool conversations.
    last_supervised = max(idx for idx, label in enumerate(labels) if label != IGNORE_LABEL)
    if len(span_starts) > 1 and end <= last_supervised:
        raise SampleError(
            f"sample length {len(labels)} exceeds max_seq_len={limit} and would truncate "
            f"the final assistant turn (tokens {span_starts[-1]}..{last_supervised}); "
            "raise OSFT_MAX_SEQ_LEN"
        )
    input_ids = encoded["input_ids"][start:end]
    labels = labels[start:end]
    if all(label == IGNORE_LABEL for label in labels[1:]):
        raise SampleError("chat template produced no supervised tokens after the causal shift")
    return {"input_ids": input_ids, "labels": labels, "len": len(input_ids)}


def _train(config: TrainConfig, model_path: str, data_path: Path, work_dir: Path) -> None:
    from training_hub import osft

    # training_hub/algorithms/osft.py MiniTrainerOSFTBackend passes kwargs
    # through mini_trainer/training_types.py TrainingArgs, including train_dtype.
    with training_worker():
        osft(
            model_path=model_path,
            data_path=str(data_path),
            use_processed_dataset=True,
            ckpt_output_dir=str(work_dir),
            target_patterns=_target_patterns(config),
            unfreeze_rank_ratio=config.unfreeze_rank_ratio,
            num_epochs=config.epochs,
            effective_batch_size=config.effective_batch_size,
            learning_rate=config.learning_rate,
            max_seq_len=config.max_seq_len,
            max_tokens_per_gpu=config.max_tokens_per_gpu,
            seed=config.seed,
            train_dtype="bfloat16",
            checkpoint_at_epoch=False,
            save_final_checkpoint=True,
        )


def _publish_checkpoint(
    config: TrainConfig, settings: S4Settings, work_dir: Path, output_dir: Path, sample_count: int
) -> None:
    # mini_trainer/train.py save_model writes hf_format/samples_<count>
    # on global rank zero. Publish exactly that directory, without logs or another disk copy.
    checkpoints = [
        path
        for path in (work_dir / "hf_format").glob("samples_*")
        if (path / "config.json").is_file() and any(path.glob("model*.safetensors"))
    ]
    if len(checkpoints) != 1:
        raise RuntimeError(f"expected one final Hugging Face checkpoint, found {len(checkpoints)}")
    _check_training_metrics(work_dir)
    checkpoint = checkpoints[0]
    _normalize_checkpoint(checkpoint)
    # target_patterns comes from env/model defaults, not the config dataclass;
    # record it so a resumed run can verify its plan against this parent.
    metadata = {
        **asdict(config),
        "samples": sample_count,
        "target_patterns": _target_patterns(config),
    }
    (checkpoint / METADATA_FILENAME).write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    if config.base_revision:
        write_manifest(checkpoint)
    checkpoint.rename(output_dir)
    _upload_or_keep_local(config, settings, output_dir)


def _normalize_checkpoint(checkpoint: Path) -> None:
    config = json.loads((checkpoint / "config.json").read_bytes())
    if config.get("model_type") != "qwen3":
        return
    # Mini Trainer exports these generated RoPE buffers. Qwen3 reconstructs
    # them from its config, and vLLM expects only the persisted weights.
    index_path = checkpoint / SAFETENSORS_INDEX
    if not index_path.is_file():
        _strip_rotary_buffers(checkpoint / "model.safetensors")
        return
    index = json.loads(index_path.read_bytes())
    weight_map = index["weight_map"]
    buffer_names = QWEN3_ROTARY_BUFFERS & weight_map.keys()
    if not buffer_names:
        return
    shards = {weight_map.pop(name) for name in buffer_names}
    removed_bytes = sum(_strip_rotary_buffers(checkpoint / shard) for shard in sorted(shards))
    if "total_size" in index.get("metadata", {}):
        index["metadata"]["total_size"] -= removed_bytes
    index_path.write_text(json.dumps(index, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _strip_rotary_buffers(shard: Path) -> int:
    from safetensors import safe_open
    from safetensors.torch import save_file

    with safe_open(shard, framework="pt", device="cpu") as source:
        keys = set(source.keys())
        buffers = keys & QWEN3_ROTARY_BUFFERS
        if not buffers:
            return 0
        removed_bytes = sum(source.get_tensor(name).nbytes for name in buffers)
        weights = {name: source.get_tensor(name) for name in sorted(keys - buffers)}
        with tempfile.TemporaryDirectory(prefix="noka-export-", dir=shard.parent) as scratch:
            replacement = Path(scratch) / shard.name
            save_file(weights, replacement, metadata=source.metadata())
            replacement.replace(shard)
    return removed_bytes


def _check_training_metrics(work_dir: Path) -> None:
    # mini_trainer/train.py logs each optimizer step's all-reduced loss
    # and grad norm into training_metrics_<node_rank>.jsonl.
    parsed_steps = 0
    with (work_dir / "training_metrics_0.jsonl").open(encoding="utf-8") as metrics:
        for line in metrics:
            step_metrics = json.loads(line)
            if not all(math.isfinite(step_metrics[key]) for key in ("loss", "grad_norm")):
                raise RuntimeError(
                    f"non-finite training metrics at step {step_metrics['step']}; "
                    "refusing to publish checkpoint"
                )
            parsed_steps += 1
    if parsed_steps == 0:
        raise RuntimeError(
            "training metrics file has no recorded steps; refusing to publish checkpoint"
        )


def _upload_or_keep_local(config: TrainConfig, settings: S4Settings, output_dir: Path) -> None:
    """Upload the checkpoint when S4 is configured; else keep it local."""
    if not settings.configured():
        logger.warning(
            "S4 env not set and --upload-required not passed — checkpoint stays local at %s",
            output_dir,
        )
        return
    checkpoint_name = resolve_checkpoint_name(config.output_dir)
    result = upload_checkpoint(
        output_dir, config.base_model, checkpoint_name=checkpoint_name, settings=settings
    )
    if not result.uploaded:
        # The preflight already refused reused names: a marker here means
        # a concurrent run took the name while this one trained.
        raise CheckpointUploadError(
            f"checkpoint name {checkpoint_name!r} was completed by a concurrent run "
            f"while this one trained ({result.uri}) — refusing to discard this run's "
            "checkpoint; bump the name and re-run"
        )
    logger.info("checkpoint uploaded to %s (raw prefix; promotion is gate-controlled)", result.uri)


if __name__ == "__main__":
    raise SystemExit(main())
