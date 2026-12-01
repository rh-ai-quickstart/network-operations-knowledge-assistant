"""End-to-end training on a tiny CPU model (torch + transformers required —
skipped when the heavy ``train`` dependency group is not installed).

Installs the heavy runtime with: uv sync --group train
"""

import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from noka_osft.checkpoint_store import CheckpointUploadError, UploadResult  # noqa: E402
from noka_osft.config import TrainConfig  # noqa: E402
from noka_osft.samples import ChatSample  # noqa: E402
from noka_osft.train import (  # noqa: E402
    METADATA_FILENAME,
    _resolve_model_source,
    run_training,
    tokenize_sample,
)

CHAT_TEMPLATE = (
    "{% for message in messages %}"
    "{{ message['role'] }}: {{ message['content'] }}\n"
    "{% endfor %}"
    "{% if add_generation_prompt %}assistant: {% endif %}"
)

# A template whose full rendering does NOT start with the generation-
# prompt rendering (the prompt branch emits a different prefix token):
# prompt-masking is impossible, tokenize_sample must fall back to
# full-sequence loss.
NON_PREFIX_TEMPLATE = (
    "{% if add_generation_prompt %}<prompt> {% else %}<full> {% endif %}"
    "{% for message in messages %}"
    "{{ message['role'] }}: {{ message['content'] }}\n"
    "{% endfor %}"
)


def build_tiny_base_model(tmp_path, chat_template=CHAT_TEMPLATE):
    """A 2-layer llama-like model + word-level tokenizer on disk."""
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import (
        LlamaConfig,
        LlamaForCausalLM,
        PreTrainedTokenizerFast,
    )

    vocab = [
        "<pad>",
        "<unk>",
        "user:",
        "assistant:",
        "system:",
        "<prompt>",
        "<full>",
        "alarm",
        "site",
        "down",
        "check",
        "power",
        "runbook",
        "triage",
        "ok",
        "yes",
        "no",
        "the",
        "a",
        "is",
    ]
    tokenizer = Tokenizer(
        models.WordLevel(vocab={word: index for index, word in enumerate(vocab)}, unk_token="<unk>")
    )
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, pad_token="<pad>", chat_template=chat_template
    )
    config = LlamaConfig(
        vocab_size=len(vocab),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
    )
    model = LlamaForCausalLM(config)
    base_dir = tmp_path / "base-model"
    model.save_pretrained(base_dir)
    fast.save_pretrained(base_dir)
    return base_dir


def train_data_path(tmp_path):
    path = tmp_path / "sdg_output.jsonl"
    rows = [
        {"instruction": "alarm site down", "response": "check power ok"},
        {"instruction": "triage the runbook", "response": "the site is ok"},
        {"question": "alarm?", "answer": "check the power"},
    ]
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    return path


def test_tokenization_masks_prompt_tokens(tmp_path):
    base_dir = build_tiny_base_model(tmp_path)
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(base_dir)
    example = tokenize_sample(
        tokenizer,
        ChatSample(user="alarm site down", assistant="check power ok"),
    )
    assert example["input_ids"]
    assert len(example["labels"]) == len(example["input_ids"])
    assert example["labels"][0] == -100  # prompt tokens are masked
    assert example["full_loss_fallback"] is False
    trainable = [label for label in example["labels"] if label != -100]
    assert trainable, "assistant tokens must be trainable"
    assert trainable == example["input_ids"][-len(trainable) :]

    # System-prompt branch: the system turn is part of the prompt, so it
    # must be masked like the user turn (longer masked prefix, still no
    # fallback).
    def masked_prefix_length(tokenized):
        return next(index for index, label in enumerate(tokenized["labels"]) if label != -100)

    with_system = tokenize_sample(
        tokenizer,
        ChatSample(
            user="alarm site down", assistant="check power ok", system="you are a NOC agent"
        ),
    )
    assert with_system["full_loss_fallback"] is False
    assert masked_prefix_length(with_system) > masked_prefix_length(example)


def test_tokenization_falls_back_to_full_sequence_loss(tmp_path):
    # Template whose full rendering is not an extension of the prompt
    # rendering: prompt-masking is impossible; the sample must fall back
    # to full-sequence loss (flagged, so the run reports it once and
    # train_metadata.json counts it).
    base_dir = build_tiny_base_model(tmp_path, chat_template=NON_PREFIX_TEMPLATE)
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(base_dir)
    example = tokenize_sample(
        tokenizer,
        ChatSample(user="alarm site down", assistant="check power ok"),
    )
    assert example["full_loss_fallback"] is True
    assert example["labels"] == example["input_ids"]  # nothing masked


def test_run_training_produces_hf_checkpoint(tmp_path, monkeypatch):
    base_dir = build_tiny_base_model(tmp_path)
    output_dir = tmp_path / "output" / "model"
    # No S4 env: the checkpoint must stay local, upload skipped.
    for name in ("S4_ENDPOINT", "S4_ACCESS_KEY", "S4_SECRET_KEY", "S4_BUCKET"):
        monkeypatch.delenv(name, raising=False)

    from transformers import AutoModelForCausalLM

    before = AutoModelForCausalLM.from_pretrained(base_dir)
    before_weight = before.model.layers[0].self_attn.q_proj.weight.clone()

    config = TrainConfig(
        base_model=str(base_dir),
        train_data_path=str(train_data_path(tmp_path)),
        output_dir=str(output_dir),
        unfreeze_rank_ratio=0.5,
        epochs=2,
        effective_batch_size=2,
        learning_rate=1e-2,
    )
    run_training(config)

    # Vanilla HF checkpoint: safetensors weights, tokenizer, metadata.
    files = {path.name for path in output_dir.iterdir()}
    assert "model.safetensors" in files
    assert "config.json" in files
    assert METADATA_FILENAME in files
    metadata = json.loads((output_dir / METADATA_FILENAME).read_text(encoding="utf-8"))
    assert metadata["samples"] == 3
    assert metadata["unfreeze_rank_ratio"] == 0.5
    assert metadata["full_sequence_loss_samples"] == 0
    assert metadata["upload_required"] is False

    # It is the base model with the learned update folded in — the merged
    # checkpoint loads as a plain model and its weights actually moved.
    after = AutoModelForCausalLM.from_pretrained(output_dir)
    assert not torch.equal(after.model.layers[0].self_attn.q_proj.weight, before_weight)


# ─── incremental refresh (GAP-05): --resume-from-checkpoint ────────


def resolve_config(resume_from_checkpoint=""):
    """A config for _resolve_model_source — no training happens, so the
    data/output paths never need to exist."""
    return TrainConfig(
        base_model="openai/gpt-oss-20b",
        train_data_path="unused.jsonl",
        output_dir="unused",
        unfreeze_rank_ratio=0.25,
        epochs=1,
        effective_batch_size=2,
        learning_rate=1e-4,
        resume_from_checkpoint=resume_from_checkpoint,
    )


def test_resolve_model_source_defaults_to_the_base_model():
    # Empty flag: fresh run, weights come from the hub id.
    config = resolve_config()
    assert _resolve_model_source(config) == "openai/gpt-oss-20b"


def test_resolve_model_source_passes_local_paths_through(tmp_path):
    staged = tmp_path / "staged-checkpoint"
    config = resolve_config(resume_from_checkpoint=str(staged))
    assert _resolve_model_source(config) == staged


def test_resolve_model_source_stages_s3_checkpoints(monkeypatch):
    # An s3:// URI is staged via download_checkpoint (marker-gated) to a
    # fresh scratch dir; from_pretrained then reads the staged copy.
    staged = {}

    def fake_download(uri, destination):
        staged["uri"] = uri
        staged["dir"] = Path(destination)
        Path(destination).mkdir(parents=True, exist_ok=True)
        return Path(destination)

    monkeypatch.setattr("noka_osft.train.download_checkpoint", fake_download)
    source = _resolve_model_source(resolve_config("s3://noka-artifacts/checkpoints/m/run-1"))
    assert staged["uri"] == "s3://noka-artifacts/checkpoints/m/run-1"
    assert source == staged["dir"]


def test_run_training_resumes_from_a_previous_checkpoint(tmp_path, monkeypatch):
    # The incremental-refresh path: a second run starts from the first
    # run's checkpoint (a local path here — the s3:// staging is covered
    # by the _resolve_model_source tests) and records the lineage in
    # train_metadata.json. Weights must move relative to BOTH the base
    # model and the resumed checkpoint.
    for name in ("S4_ENDPOINT", "S4_ACCESS_KEY", "S4_SECRET_KEY", "S4_BUCKET"):
        monkeypatch.delenv(name, raising=False)
    base_dir = build_tiny_base_model(tmp_path)
    from transformers import AutoModelForCausalLM

    def config_for(output_dir, resume_from_checkpoint=""):
        return TrainConfig(
            base_model=str(base_dir),
            train_data_path=str(train_data_path(tmp_path)),
            output_dir=str(output_dir),
            unfreeze_rank_ratio=0.5,
            epochs=1,
            effective_batch_size=2,
            learning_rate=1e-2,
            resume_from_checkpoint=resume_from_checkpoint,
        )

    first_output = tmp_path / "output" / "run-1"
    run_training(config_for(first_output))
    second_output = tmp_path / "output" / "run-2"
    run_training(config_for(second_output, resume_from_checkpoint=str(first_output)))

    metadata = json.loads((second_output / METADATA_FILENAME).read_text(encoding="utf-8"))
    assert metadata["resume_from_checkpoint"] == str(first_output)

    def q_proj_weight(model_dir):
        return (
            AutoModelForCausalLM.from_pretrained(model_dir).model.layers[0].self_attn.q_proj.weight
        )

    second_weight = q_proj_weight(second_output)
    assert not torch.equal(second_weight, q_proj_weight(base_dir))
    assert not torch.equal(second_weight, q_proj_weight(first_output))


def test_run_training_flushes_accumulated_gradient_at_epoch_end(tmp_path, monkeypatch):
    # Fewer samples than effective_batch_size (the chart default is 32;
    # an early hand-curated sdg_output.jsonl can be smaller — GAP-11):
    # the end-of-epoch flush is the ONLY optimizer step of the epoch.
    # Without the `step == len(order)` clause B never updates, the merged
    # checkpoint is byte-identical to the base model, and the run still
    # exits 0 (and would upload the useless checkpoint).
    for name in ("S4_ENDPOINT", "S4_ACCESS_KEY", "S4_SECRET_KEY", "S4_BUCKET"):
        monkeypatch.delenv(name, raising=False)
    base_dir = build_tiny_base_model(tmp_path)
    output_dir = tmp_path / "output" / "model"

    from transformers import AutoModelForCausalLM

    before_weight = (
        AutoModelForCausalLM.from_pretrained(base_dir)
        .model.layers[0]
        .self_attn.q_proj.weight.clone()
    )

    config = TrainConfig(
        base_model=str(base_dir),
        train_data_path=str(train_data_path(tmp_path)),
        output_dir=str(output_dir),
        unfreeze_rank_ratio=0.5,
        epochs=1,
        effective_batch_size=32,  # > the 3 samples: no modulo flush ever fires
        learning_rate=1e-2,
    )
    run_training(config)

    after_weight = (
        AutoModelForCausalLM.from_pretrained(output_dir).model.layers[0].self_attn.q_proj.weight
    )
    assert not torch.equal(after_weight, before_weight)


def test_run_training_counts_full_sequence_fallback_in_metadata(tmp_path, monkeypatch):
    # The path the TrainJob actually takes when the chat template breaks
    # prefix-extension: the fallback is counted once per run in
    # train_metadata.json, not logged per sample.
    for name in ("S4_ENDPOINT", "S4_ACCESS_KEY", "S4_SECRET_KEY", "S4_BUCKET"):
        monkeypatch.delenv(name, raising=False)
    base_dir = build_tiny_base_model(tmp_path, chat_template=NON_PREFIX_TEMPLATE)
    output_dir = tmp_path / "output" / "model"
    config = TrainConfig(
        base_model=str(base_dir),
        train_data_path=str(train_data_path(tmp_path)),
        output_dir=str(output_dir),
        unfreeze_rank_ratio=0.5,
        epochs=1,
        effective_batch_size=2,
        learning_rate=1e-2,
    )
    run_training(config)
    metadata = json.loads((output_dir / METADATA_FILENAME).read_text(encoding="utf-8"))
    assert metadata["full_sequence_loss_samples"] == 3  # every sample fell back


def test_run_training_uploads_checkpoint_when_s4_configured(tmp_path, monkeypatch):
    # The TrainJob's actual wiring: chart sets the S4_* env (via
    # noka.s4Env) and CHECKPOINT_NAME; the trainer resolves the name from
    # the env and uploads the finished checkpoint to the raw prefix.
    for name, value in [
        ("S4_ENDPOINT", "http://s4:7480"),
        ("S4_ACCESS_KEY", "k"),
        ("S4_SECRET_KEY", "s"),
        ("S4_BUCKET", "noka-artifacts"),
        ("CHECKPOINT_NAME", "run-42"),
    ]:
        monkeypatch.setenv(name, value)
    uploads = []

    def fake_upload_checkpoint(output_dir, base_model, checkpoint_name, settings):
        uploads.append((str(output_dir), base_model, checkpoint_name))
        return UploadResult(uri="s3://noka-artifacts/checkpoints/x/run-42", uploaded=True)

    # No S3 traffic from the test: the preflight marker probe is stubbed
    # out (it has its own tests in test_s4_and_store.py).
    monkeypatch.setattr("noka_osft.train.uploaded_checkpoint_uri", lambda *a, **k: None)
    monkeypatch.setattr("noka_osft.train.upload_checkpoint", fake_upload_checkpoint)

    base_dir = build_tiny_base_model(tmp_path)
    config = TrainConfig(
        base_model=str(base_dir),
        train_data_path=str(train_data_path(tmp_path)),
        output_dir=str(tmp_path / "output" / "model"),
        unfreeze_rank_ratio=0.5,
        epochs=1,
        effective_batch_size=2,
        learning_rate=1e-2,
    )
    output_dir = run_training(config)

    assert uploads == [(str(output_dir), str(base_dir), "run-42")]


def test_run_training_refuses_reused_checkpoint_name(tmp_path, monkeypatch):
    # A completed upload under the same name would make the upload a
    # silent no-op and discard the fresh run — the trainer must refuse
    # BEFORE training starts (no model download, no GPU time).
    for name, value in [
        ("S4_ENDPOINT", "http://s4:7480"),
        ("S4_ACCESS_KEY", "k"),
        ("S4_SECRET_KEY", "s"),
        ("S4_BUCKET", "noka-artifacts"),
        ("CHECKPOINT_NAME", "run-42"),
    ]:
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(
        "noka_osft.train.uploaded_checkpoint_uri",
        lambda *a, **k: "s3://noka-artifacts/checkpoints/x/run-42",
    )

    config = TrainConfig(
        base_model=str(build_tiny_base_model(tmp_path)),
        train_data_path=str(train_data_path(tmp_path)),
        output_dir=str(tmp_path / "output" / "model"),
        unfreeze_rank_ratio=0.5,
        epochs=1,
        effective_batch_size=2,
        learning_rate=1e-2,
    )
    with pytest.raises(CheckpointUploadError, match="already uploaded"):
        run_training(config)
    assert not (tmp_path / "output" / "model").exists()  # refused before any work


def test_upload_required_without_s4_env_fails_fast(tmp_path, monkeypatch):
    # In-cluster contract: --upload-required with an unset S4 env (e.g.
    # s4-credentials secret with empty keys) must fail loudly — a green
    # run would lose the checkpoint with the emptyDir pod.
    for name in ("S4_ENDPOINT", "S4_ACCESS_KEY", "S4_SECRET_KEY", "S4_BUCKET"):
        monkeypatch.delenv(name, raising=False)

    config = TrainConfig(
        base_model=str(build_tiny_base_model(tmp_path)),
        train_data_path=str(train_data_path(tmp_path)),
        output_dir=str(tmp_path / "output" / "model"),
        unfreeze_rank_ratio=0.5,
        epochs=1,
        effective_batch_size=2,
        learning_rate=1e-2,
        upload_required=True,
    )
    with pytest.raises(CheckpointUploadError, match="--upload-required"):
        run_training(config)
    assert not (tmp_path / "output" / "model").exists()


def test_run_training_fails_when_a_concurrent_run_took_the_name(tmp_path, monkeypatch):
    # The preflight passed (name was free), then a concurrent run
    # completed the same name while this one trained: the upload becomes
    # a marker-skip no-op. Silently returning would discard this run's
    # checkpoint with a green exit — the run must fail instead, after
    # having saved its checkpoint locally (nothing is lost, the operator
    # bumps the name and re-runs).
    for name, value in [
        ("S4_ENDPOINT", "http://s4:7480"),
        ("S4_ACCESS_KEY", "k"),
        ("S4_SECRET_KEY", "s"),
        ("S4_BUCKET", "noka-artifacts"),
        ("CHECKPOINT_NAME", "run-42"),
    ]:
        monkeypatch.setenv(name, value)
    monkeypatch.setattr("noka_osft.train.uploaded_checkpoint_uri", lambda *a, **k: None)
    monkeypatch.setattr(
        "noka_osft.train.upload_checkpoint",
        lambda *a, **k: UploadResult(
            uri="s3://noka-artifacts/checkpoints/x/run-42", uploaded=False
        ),
    )

    base_dir = build_tiny_base_model(tmp_path)
    output_dir = tmp_path / "output" / "model"
    config = TrainConfig(
        base_model=str(base_dir),
        train_data_path=str(train_data_path(tmp_path)),
        output_dir=str(output_dir),
        unfreeze_rank_ratio=0.5,
        epochs=1,
        effective_batch_size=2,
        learning_rate=1e-2,
    )
    with pytest.raises(CheckpointUploadError, match="concurrent run"):
        run_training(config)
    # Training completed and the checkpoint is safe on disk — only the
    # upload was refused.
    assert (output_dir / METADATA_FILENAME).exists()


def test_run_training_refuses_non_finite_loss(tmp_path, monkeypatch):
    # A NaN loss means the run diverged: without the guard the NaN folds
    # into the merged weights, the checkpoint uploads, the _complete
    # marker lands, and the run exits 0 — poisoning the name for future
    # runs. The guard fires before backward() and before any save.
    for name in ("S4_ENDPOINT", "S4_ACCESS_KEY", "S4_SECRET_KEY", "S4_BUCKET"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(
        "noka_osft.train.loss_for_sample",
        lambda model, example, device=None: torch.tensor(float("nan"), requires_grad=True),
    )

    config = TrainConfig(
        base_model=str(build_tiny_base_model(tmp_path)),
        train_data_path=str(train_data_path(tmp_path)),
        output_dir=str(tmp_path / "output" / "model"),
        unfreeze_rank_ratio=0.5,
        epochs=1,
        effective_batch_size=2,
        learning_rate=1e-2,
    )
    with pytest.raises(RuntimeError, match="non-finite loss"):
        run_training(config)
    assert not (tmp_path / "output" / "model").exists()  # refused before any save


def test_run_training_refuses_path_like_checkpoint_name(tmp_path, monkeypatch):
    # CHECKPOINT_NAME="model-1/" with S4 configured: the shifted prefix
    # boundary would make the upload's stale sweep delete the completed
    # model-1 checkpoint (its marker included) and exit 0 — the name
    # validation in checkpoint_s3_prefix must refuse in the preflight,
    # before any training.
    for name, value in [
        ("S4_ENDPOINT", "http://s4:7480"),
        ("S4_ACCESS_KEY", "k"),
        ("S4_SECRET_KEY", "s"),
        ("S4_BUCKET", "noka-artifacts"),
        ("CHECKPOINT_NAME", "model-1/"),
    ]:
        monkeypatch.setenv(name, value)

    config = TrainConfig(
        base_model="openai/gpt-oss-20b",  # never loaded: the preflight refuses first
        train_data_path="unused.jsonl",
        output_dir=str(tmp_path / "output" / "model"),
        unfreeze_rank_ratio=0.5,
        epochs=1,
        effective_batch_size=2,
        learning_rate=1e-2,
    )
    with pytest.raises(CheckpointUploadError, match="invalid checkpoint name"):
        run_training(config)
    assert not (tmp_path / "output" / "model").exists()  # refused before any work


def test_run_training_refuses_empty_checkpoint_name(tmp_path, monkeypatch):
    # --output-dir . with no CHECKPOINT_NAME env: Path(".").name == ""
    # — the sweep boundary would widen to every checkpoint of the base
    # model. Also refused by the preflight, before any work.
    for name, value in [
        ("S4_ENDPOINT", "http://s4:7480"),
        ("S4_ACCESS_KEY", "k"),
        ("S4_SECRET_KEY", "s"),
        ("S4_BUCKET", "noka-artifacts"),
    ]:
        monkeypatch.setenv(name, value)
    monkeypatch.delenv("CHECKPOINT_NAME", raising=False)

    config = TrainConfig(
        base_model="openai/gpt-oss-20b",
        train_data_path="unused.jsonl",
        output_dir=".",
        unfreeze_rank_ratio=0.5,
        epochs=1,
        effective_batch_size=2,
        learning_rate=1e-2,
    )
    with pytest.raises(CheckpointUploadError, match="invalid checkpoint name"):
        run_training(config)


def test_run_training_refuses_non_finite_weights(tmp_path, monkeypatch):
    # The loss guard fires BEFORE backward() and is not enough: a finite
    # loss with inf gradients (bf16 backward overflow) makes
    # clip_grad_norm_'s scale zero, and inf * 0 = NaN lands in the
    # weights on the FINAL optimizer step — after the last loss check,
    # with no further forward pass to catch it. The post-merge weight
    # sweep must refuse before any save.
    for name in ("S4_ENDPOINT", "S4_ACCESS_KEY", "S4_SECRET_KEY", "S4_BUCKET"):
        monkeypatch.delenv(name, raising=False)
    base_dir = build_tiny_base_model(tmp_path)

    def nan_step(model, optimizer):
        parameter = next(model.parameters())
        with torch.no_grad():
            parameter.fill_(float("nan"))

    monkeypatch.setattr("noka_osft.train._optimizer_step", nan_step)

    config = TrainConfig(
        base_model=str(base_dir),
        train_data_path=str(train_data_path(tmp_path)),
        output_dir=str(tmp_path / "output" / "model"),
        unfreeze_rank_ratio=0.5,
        epochs=1,
        # > the 3 samples, so the ONLY optimizer step is the end-of-epoch
        # flush: no forward pass follows the NaN landing in the weights,
        # which is exactly the hole the sweep exists to close.
        effective_batch_size=32,
        learning_rate=1e-2,
    )
    with pytest.raises(RuntimeError, match="non-finite weights"):
        run_training(config)
    assert not (tmp_path / "output" / "model").exists()  # refused before any save
