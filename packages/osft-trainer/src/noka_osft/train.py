"""OSFT training entry point (GAP-12): ``python -m noka_osft.train``.

Loads the base model, attaches OSFT adapters, fine-tunes them on the SDG
training data, merges the updates back, and saves a vanilla HF-format
(safetensors) checkpoint. When the S4 env is set (the chart always sets
it for the in-cluster TrainJob) the checkpoint is uploaded to the raw
S4 prefix — the eval-gated promotion flow (``packages/bootstrap``
``checkpoint_sync``) is what moves it to the serving prefix, never this
trainer.

Torch and transformers are imported lazily inside ``run_training`` so
pure-logic tests (config, data parsing, S4 wiring) need no torch; the
imports are not a config-error guard — training config is validated in
``TrainConfig`` before they happen, but data errors surface after.
"""

import json
import logging
import os
import random
from dataclasses import asdict
from pathlib import Path

from noka_osft.checkpoint_store import (
    CheckpointUploadError,
    upload_checkpoint,
    uploaded_checkpoint_uri,
)
from noka_osft.config import TrainConfig
from noka_osft.s4 import S4Settings
from noka_osft.samples import ChatSample, parse_samples
from noka_osft.sources import read_train_data

logger = logging.getLogger(__name__)

IGNORE_LABEL = -100
METADATA_FILENAME = "train_metadata.json"
MAX_GRAD_NORM = 1.0
CHECKPOINT_NAME_ENV = "CHECKPOINT_NAME"


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    config = TrainConfig.from_cli(argv)
    run_training(config)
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


def run_training(config: TrainConfig) -> Path:
    """Train, merge, save; returns the checkpoint directory."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from noka_osft.osft import attach_adapters, merge_adapters, trainable_parameter_count

    settings = S4Settings.from_env()
    preflight_upload(config, settings)

    random.seed(config.seed)
    torch.manual_seed(config.seed)
    # Resolve the device once: without placement a ~21B model trains on
    # CPU despite the TrainJob's GPU request (OOM or a multi-day crawl).
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("training on %s", device.type)

    data_text = read_train_data(config.train_data_path)
    samples = parse_samples(data_text.splitlines())
    logger.info(
        "loaded %d samples; unfreeze_rank_ratio=%s epochs=%d effective_batch_size=%d",
        len(samples),
        config.unfreeze_rank_ratio,
        config.epochs,
        config.effective_batch_size,
    )

    tokenizer = AutoTokenizer.from_pretrained(config.base_model)
    if tokenizer.pad_token is None:
        if tokenizer.eos_token is None:
            raise ValueError(
                f"tokenizer for {config.base_model} has neither pad nor eos token; "
                "cannot batch variable-length samples"
            )
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(config.base_model, torch_dtype="auto")

    attach_adapters(model, config.unfreeze_rank_ratio, config.seed)
    model.to(device)
    trainable = trainable_parameter_count(model)
    total = sum(parameter.numel() for parameter in model.parameters())
    logger.info("OSFT attached: %d trainable of %d parameters", trainable, total)

    dataset = [tokenize_sample(tokenizer, sample) for sample in samples]
    fallback_samples = sum(1 for example in dataset if example["full_loss_fallback"])
    if fallback_samples:
        logger.warning(
            "chat template does not extend the prompt into the full conversation "
            "for %d/%d samples; falling back to full-sequence loss for those",
            fallback_samples,
            len(dataset),
        )
    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=config.learning_rate,
    )
    model.train()
    for epoch in range(1, config.epochs + 1):
        order = list(range(len(dataset)))
        random.shuffle(order)
        optimizer.zero_grad()
        for step, sample_index in enumerate(order, start=1):
            loss = loss_for_sample(model, dataset[sample_index], device)
            (loss / config.gradient_accumulation_steps).backward()
            if step % config.gradient_accumulation_steps == 0 or step == len(order):
                torch.nn.utils.clip_grad_norm_(
                    (p for p in model.parameters() if p.requires_grad), MAX_GRAD_NORM
                )
                optimizer.step()
                optimizer.zero_grad()
            if step % 10 == 0 or step == len(order):
                logger.info(
                    "epoch %d/%d step %d/%d loss %.4f",
                    epoch,
                    config.epochs,
                    step,
                    len(order),
                    loss.item(),
                )

    merge_adapters(model)
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    metadata = {
        **asdict(config),
        "samples": len(samples),
        "trainable_parameters": trainable,
        "full_sequence_loss_samples": fallback_samples,
    }
    (output_dir / METADATA_FILENAME).write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    logger.info("saved merged HF checkpoint to %s", output_dir)

    if settings.configured():
        checkpoint_name = resolve_checkpoint_name(config.output_dir)
        s3_uri = upload_checkpoint(
            output_dir, config.base_model, checkpoint_name=checkpoint_name, settings=settings
        )
        logger.info("checkpoint uploaded to %s (raw prefix; promotion is gate-controlled)", s3_uri)
    else:
        logger.warning(
            "S4 env not set and --upload-required not passed — checkpoint stays local at %s",
            output_dir,
        )
    return output_dir


def tokenize_sample(tokenizer, sample: ChatSample) -> dict:
    """One sample as padded-ready lists: input_ids and prompt-masked labels.

    Labels carry IGNORE_LABEL for every prompt token, so the loss trains
    only on the assistant completion. When the tokenizer's chat template
    does not extend the prompt into the full conversation (exotic
    templates), fall back to full-sequence loss — still a valid SFT
    signal. The fallback is counted per sample here and reported once
    per run (warning + ``full_sequence_loss_samples`` in
    ``train_metadata.json``), never silently and never per-sample.
    """
    prefix_messages = ([{"role": "system", "content": sample.system}] if sample.system else []) + [
        {"role": "user", "content": sample.user}
    ]
    full_messages = prefix_messages + [{"role": "assistant", "content": sample.assistant}]
    # return_dict=True is the common denominator: transformers 4.x returns
    # a bare id list without it, 5.x a BatchEncoding with it.
    prompt_ids = tokenizer.apply_chat_template(
        prefix_messages, add_generation_prompt=True, return_dict=True
    )["input_ids"]
    full_ids = tokenizer.apply_chat_template(full_messages, return_dict=True)["input_ids"]
    if full_ids[: len(prompt_ids)] == prompt_ids:
        labels = [IGNORE_LABEL] * len(prompt_ids) + full_ids[len(prompt_ids) :]
        full_loss_fallback = False
    else:
        labels = list(full_ids)
        full_loss_fallback = True
    return {
        "input_ids": list(full_ids),
        "labels": labels,
        "full_loss_fallback": full_loss_fallback,
    }


def loss_for_sample(model, example: dict, device=None):
    """Per-sample cross-entropy (micro-batch of one, padded by the model)."""
    import torch

    input_ids = torch.tensor([example["input_ids"]], dtype=torch.long, device=device)
    labels = torch.tensor([example["labels"]], dtype=torch.long, device=device)
    attention_mask = torch.ones_like(input_ids)
    return model(input_ids=input_ids, attention_mask=attention_mask, labels=labels).loss


if __name__ == "__main__":
    raise SystemExit(main())
