# Fine-Tuning and Evaluation Pipeline

The optional GPU fine-tuning workflow trains **GPT-OSS 20B** on domain-specific synthetic Q&A data using **Orthogonal Subspace Fine-Tuning (OSFT)**, evaluates the resulting checkpoint through **Eval Hub**, and promotes passing checkpoints to S4 and the platform **MLflow Model Registry** before activating them for serving.

## Architecture: Two Split Pipelines

![Split KFP Fine-Tuning and Eval Hub Candidate Gate](images/noka-finetune-pipeline.jpg)

The workflow is split into two compiled KFP v2 pipelines managed by OpenShift AI Data Science Pipelines (DSPA):

1. **`noka-fine-tuning`** ([`chart/files/pipeline-train-manifest.yaml`](../chart/files/pipeline-train-manifest.yaml)):
   - Generates synthetic training data with **SDG Hub** (4 knowledge-tuning flows against a vLLM teacher) or reuses a validated S4 dataset (`DATASET_S3_KEY`).
   - Runs distributed OSFT training via **Kubeflow Trainer v2** (`TrainJob`) + **Red Hat Training Hub** (`noka-osft-trainer`).
   - Verifies the raw checkpoint manifest and SHA-256 digest and writes `candidate.json`.
2. **`noka-candidate-gate`** ([`chart/files/pipeline-gate-manifest.yaml`](../chart/files/pipeline-gate-manifest.yaml)):
   - Accepts any compatible checkpoint URI (from `noka-fine-tuning` or an existing S4 checkpoint) and reuses GPU capacity vacated by the trainer.
   - Stands up isolated per-run serving endpoints, submits the tenant-scoped `telecom-qa` benchmark through **Eval Hub**, and tears down all ephemeral endpoints in an exit handler.
   - Publishes run-scoped `gate.json` (and on pass in `enforce` mode, stages the checkpoint to `models/openai/gpt-oss-20b/osft/<checkpoint>`, registers it in MLflow with lineage tags, and writes `promotion.json`).

## Prerequisites & Hardware Sizing

### Cluster Operators
- **Data Science Pipelines** (`dsp` enabled in `DataScienceCluster`)
- **Kubeflow Trainer v2** (Training Operator)
- **Platform MLflow** (operator-managed in `redhat-ods-applications`)
- **Eval Hub** (TrustyAI operator's `EVALHUB` service — either created automatically by `make up` or pre-existing)

### SDG Teacher Options (External, In-Cluster `gpt-oss-120b`, or Dataset Reuse)

When `RUN_FINETUNE_PIPELINE=true`, you must supply synthetic training data in one of three ways (`make preflight` enforces this):

| Mode | `.env` Configuration | When to use |
|------|----------------------|-------------|
| **External teacher** *(recommended)* | `TEACHER_MODE=external`, `TEACHER_API_URL=https://...`, `TEACHER_MODEL=<model-id>`, optional `TEACHER_API_KEY` | Call any externally hosted OpenAI-compatible teacher endpoint (avoids dedicating a large multi-GPU pool to a 120B teacher; `TEACHER_API_KEY` is stored in the `sdg-teacher-key` Secret) |
| **In-cluster self-hosted teacher** | `TEACHER_MODE=in-cluster` (leave `TEACHER_API_URL` unset; default model `openai/gpt-oss-120b`) | Self-host the teacher as a dedicated vLLM Deployment (`sdg-teacher`) with a `70Gi` model-cache PVC. Hosting `openai/gpt-oss-120b` under SDG concurrency requires more GPU capacity than 2× L40S — override `sdg.teacher.args` (`--tensor-parallel-size`) and `sdg.teacher.resources` (or select a smaller `TEACHER_MODEL`) to fit your cluster's GPU topology |
| **Reuse existing dataset** | `DATASET_S3_KEY=sdg/sdg_output.jsonl` | Skip SDG generation completely and train directly on a validated S4 JSONL dataset (no teacher needed) |

> **Standalone in-cluster SDG (without KFP):** Run `make deploy-sdg` (layers `chart/values-gpu.yaml` and `chart/values-sdg.yaml`) to deploy the `openai/gpt-oss-120b` vLLM teacher and execute the SDG Job directly, writing `sdg/sdg_output.jsonl` to S4.

### GPU Capacity for OSFT Training
- **Minimum GPUs:** At least **3 GPU workers** — FSDP2 shards the ~39 GiB BF16 GPT-OSS 20B weights across workers (a single card OOMs at any sequence length).
- **Verified topology:** 5 nodes × 1 L40S (48 GB), peaking at ~17.6 GiB per card. Chart defaults are 8 workers on 48 GB cards (`values-gpu.yaml`) or 4 workers on A100 80GB (`GPU_PROFILE=a100-80gb`).
- **Sizing to available GPUs:** Set `OSFT_NUM_NODES` in `.env` to match free GPU nodes at submit time (`make preflight` / `make up` fails fast if capacity is short).
- **Memory & taints:** 52 GiB request / 56 GiB limit per trainer pod on 48 GB profiles (80 GiB on A100 80GB). On mixed GPU pools, set `OSFT_RANK0_MIN_NODE_MEMORY_GIB` so torchrun rank 0 lands on a node with enough host RAM to stage the base model. Trainer pods tolerate `nvidia.com/gpu`, `g5-gpu`, and `g6e-gpu` taints.
- **Speed lever:** Training is interconnect-bound rather than GPU-bound; raising `OSFT_EFFECTIVE_BATCH_SIZE` is the primary throughput lever.
- **Evaluation capacity:** Because `noka-candidate-gate` runs after `noka-fine-tuning` finishes, it reuses the vacated GPU capacity (one serving GPU at a time).

## Running End-to-End with `make up`

1. Configure `.env` for GPU fine-tuning (choose one teacher/dataset option):

   ```bash
   SERVING_DEVICE=gpu
   RUN_FINETUNE_PIPELINE=true
   # Create MLflow and Data Science Pipelines RBAC bindings (omit or keep false if an admin pre-provisioned them)
   MLFLOW_CREATE_RBAC=true

   # Option A: External OpenAI-compatible teacher
   TEACHER_MODE=external
   TEACHER_API_URL=https://your-teacher-endpoint/v1
   TEACHER_MODEL=openai/gpt-oss-120b
   TEACHER_API_KEY=<optional-token>

   # Option B: Self-hosted in-cluster teacher (leave TEACHER_API_URL empty; scale sdg.teacher GPUs/TP for 120B or set a smaller TEACHER_MODEL)
   # TEACHER_MODE=in-cluster

   # Option C: Reuse a validated S4 dataset (no teacher required)
   # DATASET_S3_KEY=sdg/sdg_output.jsonl

   # Only required for the legacy combined pipeline (not needed when using the split Eval Hub gate):
   # EVAL_JUDGE_URL=... / EVAL_JUDGE_MODEL=... / EVAL_JUDGE_REVISION=...
   ```

2. Choose how Eval Hub is wired:

   - **Fresh cluster (recommended):** Set `EVAL_HUB_CREATE=true` in `.env`. `make up` creates an `EvalHub` instance in the release namespace, waits for its route, registers the digest-pinned `noka-evals` image as the `telecom-qa` provider, and wires both into the gate automatically.
   - **Existing Eval Hub tenant:** Set `EVAL_HUB_URL`, `EVAL_HUB_NAMESPACE`, and `EVAL_HUB_PROVIDER_ID` in `.env`. To register the `noka-evals` provider manually:

     ```bash
     EVAL_HUB_TOKEN="$(oc whoami -t)" uv run --package noka-evals --group evalhub \
       python -m evals.evalhub_jobs --url "$EVAL_HUB_URL" --tenant "$EVAL_HUB_NAMESPACE" \
       register --image "$NOKA_EVALS_IMAGE_DIGEST_REF"
     ```

3. Choose the gate mode in `.env`:

   - **Quickstart demo (`PIPELINE_GATE_MODE=report`):** Scores the OSFT candidate on 5 randomly sampled TeleQnA questions. Prints the score, whether it met `PIPELINE_DEMO_MIN_CORRECT` (default `2`, range `0`–`5`), and the checkpoint URI. To activate the reported candidate manually, set `RUN_FINETUNE_PIPELINE=false` and `SERVING_CHECKPOINT_URI=<reported-uri>` in `.env`, then re-run `make up`.
   - **Gated retraining (`PIPELINE_GATE_MODE=enforce`, default):** Runs the three-way comparison on the same seeded 5-question TeleQnA sample: pinned base model (no RAG), OSFT candidate (no RAG), and OSFT candidate + isolated RAG. The RAG leg must answer at least 4/5 correctly (meeting the 70% floor), and both candidate legs must match or exceed the base score. Passing runs write `gate.json`, stage and verify the checkpoint in S4, register it in MLflow, and write `promotion.json`. Base scores are cached and reused when base revision and benchmark configuration match.

4. Validate and execute:

   ```bash
   make preflight
   make up
   ```

   If a leg fails, fix the configuration and retry with:

   ```bash
   make up RETRY_FAILED=1
   ```

## Serving a Promoted Checkpoint Directly

To serve an already-vetted checkpoint from MLflow Model Registry without running the pipeline:

1. Copy the promoted S3 URI (`s3://<bucket>/models/openai/gpt-oss-20b/osft/<checkpoint>`) from MLflow.
2. Set `SERVING_DEVICE=gpu`, `RUN_FINETUNE_PIPELINE=false`, and `SERVING_CHECKPOINT_URI=<uri>` in `.env`.
3. Run `make up` (or `make deploy` with the same `NAMESPACE`, `IMAGE_REGISTRY`, and `IMAGE_TAG`).

Verify the promoted `InferenceService` and Service selector:

```bash
oc -n <namespace> get isvc gpt-oss-20b-tuned
oc -n <namespace> get isvc gpt-oss-20b-tuned -o jsonpath='{.spec.predictor.initContainers[0].args[0]}{"\n"}'
oc -n <namespace> get svc gpt-oss-20b-vllm -o jsonpath='{.spec.selector.app}{"\n"}'
```

Expect the promoted S3 URI and selector `isvc.gpt-oss-20b-tuned-predictor`. Keep `SERVING_CHECKPOINT_URI` in `.env` so future deploys preserve the pin.

## Incremental Refresh & Lineage

- `make up` and default compiled KFP runs train from `osft.baseModel` (`osft.resumeFromCheckpoint` defaults to `""` in `chart/values.yaml`).
- Incremental resume from a prior promoted checkpoint is resolved automatically by the interactive notebook [`notebooks/osft/osft_finetune.ipynb`](../notebooks/osft/osft_finetune.ipynb) (via `checkpoint_sync.resolve_training_base`), or enabled in KFP/`TrainJob` runs when `osft.resumeFromCheckpoint` is explicitly set in Helm values before compiling/running (`--resume-from-checkpoint`).
- When resuming, the trainer downloads the parent checkpoint directly from S4 (marker-gated) and starts a fresh optimizer.
- Promotion records the parent chain in MLflow via `CheckpointLineage.parent_checkpoint` (`promote-checkpoint --parent-checkpoint`).

## Standalone Pipeline & Evaluation Commands

```bash
# Compile pipeline manifests from your .env profile into artifacts/
# (requires EVAL_HUB_URL if EVAL_HUB_CREATE=true has not yet provisioned the cluster instance)
make pipelines-compile

# Refresh checked-in default chart manifests in chart/files/
make pipelines-compile PIPELINE_COMPILE_DEFAULTS=1

# Submit a standalone training run with per-run parameter overrides
make pipeline-run PIPELINE_LEG=train PIPELINE_PARAMS="--param epochs=1 --param dataset-s3-key=sdg/sdg_output.jsonl"

# Evaluate an existing checkpoint through the candidate gate (enforce mode requires corpus manifest URI + SHA-256;
# omit the corpus-manifest params only when the gate was compiled with PIPELINE_GATE_MODE=report)
make pipeline-run PIPELINE_LEG=gate PIPELINE_PARAMS="--param checkpoint-uri=s3://<bucket>/checkpoints/... --param corpus-manifest-uri=s3://<bucket>/... --param corpus-manifest-sha256=<64-hex-sha256>"

# Run the nightly in-cluster evaluation Job (lm-eval MCQ + RAGAS + LLM-as-judge → MLflow)
make evals-in-cluster
```

For package-level details, see:
- [`packages/pipeline/README.md`](../packages/pipeline/README.md) — KFP pipeline compilation, triggers, and tests
- [`packages/osft-trainer/README.md`](../packages/osft-trainer/README.md) — Training Hub OSFT internals and memory budget
- [`packages/evals/README.md`](../packages/evals/README.md) — MCQ, RAGAS, LLM-as-judge, and nightly in-cluster eval Job
- [`notebooks/README.md`](../notebooks/README.md) — Interactive SDG and OSFT workbench notebooks
