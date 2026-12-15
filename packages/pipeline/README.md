# Fine-tuning pipelines (Data Science Pipelines)

This package contains:

- **`noka_pipeline`** — KFP v2 pipeline definitions, compilation (`compile.py`), and submission (`trigger.py`) for OpenShift AI Data Science Pipelines (DSPA).
- **`noka_cli`** — the `make preflight` / `make up` orchestrator that reconciles Helm deployments, optionally provisions an `EvalHub` instance, compiles and submits pipelines, validates receipts, and activates promoted checkpoints.

For the end-to-end operator guide, hardware sizing, and Eval Hub setup, see [`docs/fine-tuning-pipeline.md`](../../docs/fine-tuning-pipeline.md).

## Split train and candidate-gate pipelines

![Split KFP Fine-Tuning and Eval Hub Candidate Gate](../../docs/images/noka-finetune-pipeline.jpg)

When Eval Hub gating is configured (`pipelines.gate.url` set or `EVAL_HUB_CREATE=true` via `make up`), the fine-tuning workflow compiles and deploys as **two independent KFP pipelines** so training and evaluation can run separately and the gate can reuse GPUs vacated by the trainer:

1. **`noka-fine-tuning`** (`chart/files/pipeline-train-manifest.yaml`):
   - Resolves pinned inputs and either generates synthetic training data via **SDG Hub** or reuses a validated dataset (`dataset_s3_key`).
   - Launches a per-run OSFT `TrainJob` (`osft-train-<runId>`) via Kubeflow Trainer v2 + Red Hat Training Hub (resuming from the previous promoted checkpoint when configured).
   - Verifies the raw checkpoint manifest and SHA-256 digest and publishes `candidate.json`.
2. **`noka-candidate-gate`** (`chart/files/pipeline-gate-manifest.yaml`):
   - Accepts any compatible checkpoint URI (`checkpoint_uri`) and validates its manifest.
   - Stands up ephemeral per-run serving endpoints (one GPU's worth of serving capacity at a time) and submits the tenant-scoped `telecom-qa` benchmark through **Eval Hub**:
     - **`report` mode:** scores the candidate on 5 randomly sampled TeleQnA questions against `pipelines.gate.demoMinCorrect` (default `2`) without automatic promotion.
     - **`enforce` mode:** compares pinned base model (no RAG), OSFT candidate (no RAG), and OSFT candidate + isolated RAG on the same seeded 5-question TeleQnA sample (with base-score caching when revision and benchmark config match).
   - On a passing `enforce` gate, stages the checkpoint to `models/<base>/osft/<checkpoint>` in S4, registers it in the platform **MLflow Model Registry** with parent-checkpoint lineage, and writes `gate.json` and `promotion.json`. On failure, stops before promotion.
   - Tears down all per-run endpoints in an always-run exit handler (`eval-endpoints-down`).

> **Legacy combined manifest (`chart/files/pipeline-manifest.yaml`):** When `pipelines.gate.url` is unset, `chart/templates/pipeline.yaml` falls back to rendering the legacy single-pipeline manifest (with in-pipeline lm-eval/RAGAS/judge scoring and optional `pipelines.evalReuseCollectionsRunId` collection reuse).

Caching is disabled on every step so teardown always executes and evaluation never scores a stale checkpoint.

## Configuration split

- **Baked at compile time** (from `chart/values.yaml` + overlays / `.env`): step images, base model and serving shape (vLLM args, resources, tolerations), SDG teacher, judge/embedding endpoints, MLflow settings, Eval Hub gate mode, and step wall-clock timeouts.
- **Substituted at Helm render time:** target `NAMESPACE`, KServe deployment mode (`NOKA_KSERVE_DEPLOYMENT_MODE`), and Eval Hub placeholders (`NOKA_EVAL_HUB_URL`, `NOKA_EVAL_HUB_TENANT`, `NOKA_EVAL_HUB_PROVIDER_ID`) in `chart/templates/pipeline.yaml`, so compiled manifests remain namespace-agnostic.
- **Per-run pipeline parameters:**
  - `noka-fine-tuning`: `epochs`, `effective_batch_size`, `learning_rate`, `unfreeze_rank_ratio`, `dataset_s3_key`, `wait_for_teacher_release`, etc.
  - `noka-candidate-gate`: `checkpoint_uri` (plus `corpus_manifest_uri` and `corpus_manifest_sha256` in `enforce` mode).

## Make targets

```bash
# Compile manifests from your .env profile into artifacts/ (same resolver as `make up`;
# requires EVAL_HUB_URL if EVAL_HUB_CREATE=true has not yet provisioned the cluster instance)
make pipelines-compile

# Refresh the checked-in default chart manifests in chart/files/ (legacy, train, and gate)
make pipelines-compile PIPELINE_COMPILE_DEFAULTS=1

# Submit a standalone training run against the deployed DSPA
make pipeline-run PIPELINE_LEG=train PIPELINE_PARAMS="--param epochs=1 --param dataset-s3-key=sdg/sdg_output.jsonl"

# Submit a standalone candidate-gate run for an existing checkpoint (enforce mode requires corpus manifest URI + SHA-256;
# omit the corpus-manifest params only when the gate was compiled with PIPELINE_GATE_MODE=report)
make pipeline-run PIPELINE_LEG=gate PIPELINE_PARAMS="--param checkpoint-uri=s3://<bucket>/checkpoints/... --param corpus-manifest-uri=s3://<bucket>/... --param corpus-manifest-sha256=<64-hex-sha256>"
```

Deploying the pipelines is handled by the Helm chart (`pipelines.enabled=true`): it deploys the DSPA, renders the compiled `Pipeline` + `PipelineVersion` CRs, and provisions the `pipeline-runner-<pipelines.name>-noka-steps` Role/RoleBinding.

## Development

```bash
cd packages/pipeline
uv sync
uv run pytest
```

The test suite covers in-process compilation of the train, gate, and legacy manifests, CLI preflight and `make up` reconciliation, Eval Hub discovery/registration, resilience/retries, and trigger parameter parsing without requiring a live cluster.
