# OSFT trainer (GAP-12)

In-cluster orthogonal-subspace fine-tuning (OSFT) of the served base
model on the SDG training data. Runs as the custom trainer step of the
TrainJob the chart renders (`osft.enabled` — see
`chart/templates/osft-trainjob.yaml`), or standalone:

```sh
python -m noka_osft.train \
    --base-model=openai/gpt-oss-20b \
    --train-data-path=s3://noka-artifacts/sdg/sdg_output.jsonl \
    --output-dir=/output/model \
    --unfreeze-rank-ratio=0.25
```

## What it does

1. Pulls the training JSONL (local path or `s3://` URI; S4 credentials
   come from the `S4_*` env the chart sets on the TrainJob).
2. Resolves the starting weights: the base model from HuggingFace
   (ungated for gpt-oss-20b) by default, or — when
   `--resume-from-checkpoint` is given (chart:
   `osft.resumeFromCheckpoint`) — a previously uploaded checkpoint,
   which the trainer downloads from S4 itself (marker-gated: a partial
   upload is refused, not trained on). That is the incremental-refresh
   seam (GAP-05): a refresh run continues from the previous promoted
   checkpoint (resolve it with `bootstrap`'s
   `checkpoint_sync.resolve_training_base`) instead of re-learning the
   corpus from scratch. The URI lands in `train_metadata.json` as the
   run's lineage.
3. Freezes every parameter.
4. Attaches OSFT adapters to the attention projections (and, on dense
   architectures such as llama/mistral, the MLP projections — on MoE
   models like gpt-oss the experts are fused 3D parameters, not
   `nn.Linear`, so only the attention projections are adapted; the
   trainer warns when that happens): a frozen random-orthogonal `A`
   (rank = `round(unfreeze_rank_ratio · min(in, out))`) and a trainable
   zero-initialized `B`, so the update `ΔW = BᵀA` lives in a fixed
   r-dimensional subspace of each layer's input space.
5. Fine-tunes only the `B` matrices (AdamW; prompt-masked loss — only
   assistant tokens count when the tokenizer's chat template extends
   the prompt into the full conversation. Templates that do not extend
   the prompt into the full conversation trigger a per-sample fallback
   to full-sequence loss — still a valid SFT signal, counted once per
   run in `train_metadata.json`), then folds `ΔW` back into the weights.
6. Saves a vanilla HF checkpoint (safetensors + tokenizer +
   `train_metadata.json` with lineage) and — when the S4 env is
   configured — uploads it under the **raw** prefix
   (`checkpoints/<base>/<name>`). A resumed run still needs a FRESH
   `osft.checkpointName`: it uploads under a new name, never over its
   parent.

## Relation to the promotion gate

The raw prefix is deliberately distinct from the gated promotion prefix
(`models/<base>/osft/<name>`, `packages/bootstrap` `checkpoint_sync`).
Nothing served reads the raw prefix. The flow that consumes it is
`bootstrap`'s `promote-checkpoint`: run the eval gate (`packages/evals`
`evals-gate`), then — only on a pass — stage the checkpoint to the
serving prefix and register it in MLflow. The KFP fine-tuning pipeline
(`packages/pipeline`) runs that whole flow in-pipeline (GAP-14), so a
green run ends with a promoted checkpoint. An already-uploaded
checkpoint name (S4 `_complete` marker) is refused by the trainer
before training starts — bump `osft.checkpointName` for a new run.

## Development

```sh
uv sync                # light deps only (CI runs lint + tests on these)
uv sync --group train  # + torch/transformers for the torch-marked tests
uv run pytest
```

The torch-dependent tests (`test_osft.py`, `test_train.py`) skip when
torch is absent — `uv run pytest` in CI exercises the pure logic
(config, data parsing, S4 wiring); `uv sync --group train` unlocks the
full suite, including a tiny-model end-to-end training run on CPU.
