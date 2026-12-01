# Notebooks (GPU path — reference stubs)

These notebooks cover the **GPU-path** stages of the quickstart that cannot
run on the CPU-only development default. They are written to run in an
**OpenShift AI Workbench** with a GPU accelerator profile and a served
teacher model. Nothing here is needed for the local CPU vertical slice.

| Notebook | Stage | Purpose |
|----------|-------|---------|
| [`sdg/knowledge_tuning.ipynb`](sdg/knowledge_tuning.ipynb) | Synthetic data generation | Turn the NOC runbook corpus into instruction/completion pairs using SDG Hub's built-in `knowledge_infusion` flows — the interactive/inspection counterpart of the in-cluster SDG Job |
| [`osft/osft_finetune.ipynb`](osft/osft_finetune.ipynb) | Fine-tuning | Orchestrate OSFT (orthogonal SFT) training of the base model on the generated data, via a `TrainJob` |

The SDG stage no longer requires the notebook: deploying with
`make deploy-sdg` (the GPU+SDG overlay, `-f chart/values-gpu.yaml -f
chart/values-sdg.yaml`) serves the gpt-oss-120b teacher in-cluster and
runs the same four flows as a post-install Job (`python -m bootstrap
run-sdg`) that writes `sdg/sdg_output.jsonl` to S4. The notebook remains
the way to inspect and iterate on the flows interactively.

The overall GPU pipeline is:

```
corpus/runbooks/*.md
        │  sdg job (run-sdg) / sdg/knowledge_tuning.ipynb   (SDG Hub, teacher = gpt-oss-120b via vLLM)
        ▼
sdg_output.jsonl  ──►  S4 bucket (sdg/ prefix)
        │  osft/osft_finetune.ipynb    (TrainJob → Training Hub)
        ▼
fine-tuned model  ──►  model registry  ──►  promoted after evals-gate passes
```

The promotion gate lives in `packages/evals` — the fine-tuned model must score
≥ 0.70 composite (0.5 × telecom MCQ accuracy + 0.5 × RAGAS mean) before it
replaces the served model.

**Continuous refresh** (re-runs on new corpus documents) is incremental: the
OSFT notebook (section 0) resolves the previous promoted checkpoint
(`bootstrap.checkpoint_sync.resolve_training_base`) and passes it to the
trainer as `--resume-from-checkpoint` — the trainer downloads it from S4
itself (marker-gated), so there is no manual staging step, and the chart
exposes the same knob as `osft.resumeFromCheckpoint`. The chain is recorded
in the registry at promotion time
(`promote-checkpoint --parent-checkpoint`, landing in
`CheckpointLineage.parent_checkpoint`). A promoted new version reaches the
GPU serving layer through the canary ramp in `bootstrap.canary`
(`canaryTrafficPercent` 10 → 25 → 50 → 100) instead of a hard cutover — see
that module's docstring for the KServe deployment-mode prerequisite.
