"""End-to-end training on a tiny CPU model (torch + transformers required —
skipped when the heavy ``train`` dependency group is not installed).

Installs the heavy runtime with: uv sync --group train
"""

import json

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from noka_osft.config import TrainConfig  # noqa: E402
from noka_osft.samples import ChatSample  # noqa: E402
from noka_osft.train import METADATA_FILENAME, run_training, tokenize_sample  # noqa: E402

CHAT_TEMPLATE = (
    "{% for message in messages %}"
    "{{ message['role'] }}: {{ message['content'] }}\n"
    "{% endfor %}"
    "{% if add_generation_prompt %}assistant: {% endif %}"
)


def build_tiny_base_model(tmp_path):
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
        tokenizer_object=tokenizer, pad_token="<pad>", chat_template=CHAT_TEMPLATE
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
    trainable = [label for label in example["labels"] if label != -100]
    assert trainable, "assistant tokens must be trainable"
    assert trainable == example["input_ids"][-len(trainable) :]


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

    # It is the base model with the learned update folded in — the merged
    # checkpoint loads as a plain model and its weights actually moved.
    after = AutoModelForCausalLM.from_pretrained(output_dir)
    assert not torch.equal(after.model.layers[0].self_attn.q_proj.weight, before_weight)
