"""OSFT training entry point (GAP-12): ``python -m noka_osft.train``.

Loads the base model — or, when ``--resume-from-checkpoint`` is given,
a previously uploaded checkpoint (the GAP-05 incremental-refresh seam)
— attaches OSFT adapters, fine-tunes them on the SDG
training data, merges the updates back, and saves a vanilla HF-format
(safetensors) checkpoint. When the S4 env is set (the chart always sets
it for the in-cluster TrainJob) the checkpoint is uploaded to the raw
S4 prefix — the eval-gated promotion flow (``packages/bootstrap``
``checkpoint_sync``) is what moves it to the serving prefix, never this
trainer.

Torch and transformers are imported lazily inside the training helpers
(``_build_setup`` & co.) so pure-logic tests (config, data parsing, S4
wiring) need no torch; the imports are not a config-error guard —
training config is validated in ``TrainConfig`` before they happen, but
data errors surface after.
"""

import json
import logging
import math
import os
import random
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

from noka_osft.checkpoint_store import (
    CheckpointUploadError,
    download_checkpoint,
    upload_checkpoint,
    uploaded_checkpoint_uri,
)
from noka_osft.config import TrainConfig
from noka_osft.s4 import S4Settings
from noka_osft.samples import ChatSample, parse_samples
from noka_osft.sources import read_train_data

CHECKPOINT_SHARD_SIZE = "2GB"

logger = logging.getLogger(__name__)

IGNORE_LABEL = -100
METADATA_FILENAME = "train_metadata.json"
MAX_GRAD_NORM = 1.0
CHECKPOINT_NAME_ENV = "CHECKPOINT_NAME"


@dataclass
class _TrainingSetup:
    """What the epoch loop and the save step need (torch objects)."""

    model: object
    tokenizer: object
    device: object
    dataset: list
    sample_count: int
    fallback_samples: int
    trainable: int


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
    settings = S4Settings.from_env()
    preflight_upload(config, settings)

    setup = _build_setup(config)
    _train_epochs(config, setup)
    output_dir = _save_checkpoint(config, setup)
    _upload_or_keep_local(config, settings, output_dir)
    return output_dir


def _resolve_model_source(config: TrainConfig) -> str | Path:
    """Where ``from_pretrained`` loads the starting weights from.

    Empty ``resume_from_checkpoint``: the base-model id (fresh run). An
    s3:// URI: a previously uploaded checkpoint — this is the GAP-05
    incremental-refresh seam. The trainer stages it to a scratch
    directory itself (``download_checkpoint``; a marker-gated download,
    so a partial upload is refused, not trained on), which is why the
    chart path needs no PVC staging step. A local path: an
    already-staged checkpoint (Workbench runs). ``base_model`` keeps
    naming the served model id either way, so the caller must not point
    the flag at a checkpoint of a DIFFERENT model.
    """
    resume = config.resume_from_checkpoint
    if not resume:
        return config.base_model
    if resume.startswith("s3://"):
        # mkdtemp, not TemporaryDirectory: the staged files must still
        # exist when _build_setup loads from them, and from_pretrained
        # may keep them mapped after loading — deleting the dir on scope
        # exit is not safe. In-cluster the pod's emptyDir reclaims it on
        # exit; locally a stale dir is a few GB, not lost state.
        staged = Path(tempfile.mkdtemp(prefix="noka-osft-resume-"))
        logger.info("staging resume checkpoint %s to %s", resume, staged)
        download_checkpoint(resume, staged)
        return staged
    return Path(resume)


def _build_setup(config: TrainConfig) -> _TrainingSetup:
    """Seed, resolve the device, load data/model, attach adapters, tokenize."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from noka_osft.osft import attach_adapters, trainable_parameter_count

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

    # No pad-token fallback: the training loop uses a micro-batch of one
    # (no padding), so tokenizer.pad_token is never read. Revisit when
    # real batching exists.
    model_source = _resolve_model_source(config)
    tokenizer = AutoTokenizer.from_pretrained(model_source)
    model = AutoModelForCausalLM.from_pretrained(model_source, dtype="auto")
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
    return _TrainingSetup(
        model=model,
        tokenizer=tokenizer,
        device=device,
        dataset=dataset,
        sample_count=len(samples),
        fallback_samples=fallback_samples,
        trainable=trainable,
    )


def _train_epochs(config: TrainConfig, setup: _TrainingSetup) -> None:
    """The epoch loop: per-sample loss, gradient accumulation, AdamW."""
    import torch

    optimizer = torch.optim.AdamW(
        (parameter for parameter in setup.model.parameters() if parameter.requires_grad),
        lr=config.learning_rate,
    )
    setup.model.train()
    for epoch in range(1, config.epochs + 1):
        order = list(range(len(setup.dataset)))
        random.shuffle(order)
        optimizer.zero_grad()
        for step, sample_index in enumerate(order, start=1):
            loss = loss_for_sample(setup.model, setup.dataset[sample_index], setup.device)
            _assert_finite_loss(loss, epoch, step)
            (loss / config.gradient_accumulation_steps).backward()
            if step % config.gradient_accumulation_steps == 0 or step == len(order):
                _optimizer_step(setup.model, optimizer)
            if step % 10 == 0 or step == len(order):
                logger.info(
                    "epoch %d/%d step %d/%d loss %.4f",
                    epoch,
                    config.epochs,
                    step,
                    len(order),
                    loss.item(),
                )


def _assert_finite_loss(loss, epoch: int, step: int) -> None:
    """A NaN/inf loss means the run diverged — refuse to certify it.

    Without this guard a diverged run folds NaN into the merged weights,
    uploads, writes the ``_complete`` marker, and exits 0 — poisoning
    the checkpoint name for future runs.
    """
    if not math.isfinite(loss.item()):
        raise RuntimeError(
            f"non-finite loss at epoch {epoch} step {step} — training diverged; "
            "refusing to save or upload a NaN checkpoint"
        )


def _optimizer_step(model, optimizer) -> None:
    """Clip gradients, apply one optimizer step, zero the gradients."""
    import torch

    torch.nn.utils.clip_grad_norm_(
        (parameter for parameter in model.parameters() if parameter.requires_grad), MAX_GRAD_NORM
    )
    optimizer.step()
    optimizer.zero_grad()


def _assert_finite_weights(model) -> None:
    """No NaN/inf weights may reach the saved checkpoint.

    ``_assert_finite_loss`` fires BEFORE backward(), but a finite loss
    can still produce inf gradients (bf16 backward overflow):
    ``clip_grad_norm_`` with ``total_norm=inf`` clamps to a zero scale,
    inf * 0 = NaN, and the optimizer step folds NaN into the weights.
    On the last step of the last epoch there is no further forward pass
    to catch it — this sweep, after the adapters are merged, is the only
    thing between NaN weights and save/upload/``_complete``/exit 0.
    """
    import torch

    offending = [
        name for name, parameter in model.named_parameters() if not torch.isfinite(parameter).all()
    ]
    if offending:
        raise RuntimeError(
            f"non-finite weights after training in {offending[:5]} — training diverged "
            "(finite loss with inf gradients on the final step); refusing to save "
            "or upload a NaN checkpoint"
        )


def _save_checkpoint(config: TrainConfig, setup: _TrainingSetup) -> Path:
    """Merge the adapters and write the vanilla HF checkpoint + metadata."""
    from noka_osft.osft import merge_adapters

    merge_adapters(setup.model)
    _assert_finite_weights(setup.model)
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    setup.model.save_pretrained(output_dir, max_shard_size=CHECKPOINT_SHARD_SIZE)
    setup.tokenizer.save_pretrained(output_dir)
    metadata = {
        **asdict(config),
        "samples": setup.sample_count,
        "trainable_parameters": setup.trainable,
        "full_sequence_loss_samples": setup.fallback_samples,
    }
    (output_dir / METADATA_FILENAME).write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    logger.info("saved merged HF checkpoint to %s", output_dir)
    return output_dir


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
        # The preflight refused reused names BEFORE training; a marker at
        # upload time means a concurrent run took the name while this one
        # trained (the marker-skip refusal here, and the conditional
        # marker-write refusal in checkpoint_store, are the two points
        # that catch the race). Skipping would discard this run's
        # checkpoint with a green exit — fail instead.
        raise CheckpointUploadError(
            f"checkpoint name {checkpoint_name!r} was completed by a concurrent run "
            f"while this one trained ({result.uri}) — refusing to discard this run's "
            "checkpoint; bump the name and re-run"
        )
    logger.info("checkpoint uploaded to %s (raw prefix; promotion is gate-controlled)", result.uri)


def tokenize_sample(tokenizer, sample: ChatSample) -> dict:
    """One sample as id lists: input_ids and prompt-masked labels.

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
    """Per-sample cross-entropy (micro-batch of one, no padding)."""
    import torch

    input_ids = torch.tensor([example["input_ids"]], dtype=torch.long, device=device)
    labels = torch.tensor([example["labels"]], dtype=torch.long, device=device)
    attention_mask = torch.ones_like(input_ids)
    return model(input_ids=input_ids, attention_mask=attention_mask, labels=labels).loss


if __name__ == "__main__":
    raise SystemExit(main())
