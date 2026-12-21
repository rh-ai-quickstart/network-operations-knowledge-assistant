# Deployment and Configuration

All cluster operations go through `Makefile` targets that wrap the Helm chart in [`chart/`](../chart/Chart.yaml).

## Deploying with `make up`

All cluster deployments go through `make up` (and `make deploy`, which is an alias for `make up`), backed by `packages/pipeline/src/noka_cli`. It reads your gitignored `.env`, validates cluster prerequisites and GPU capacity, reconciles the Helm release, waits for verified serving, seeds and verifies the corpus, and prints the chatbot URL.

Select your profile in `.env`:

| Profile | `.env` settings | Behavior |
|---------|-----------------|----------|
| **Cluster GPU (default, base model)** | `SERVING_DEVICE=gpu` | Layers `chart/values-gpu.yaml`, schedules on any available NVIDIA GPU (`GPU_PROFILE=custom`), and serves the base `openai/gpt-oss-20b` model out of the box |
| **Cluster GPU (existing checkpoint)** | `SERVING_DEVICE=gpu`, `SERVING_CHECKPOINT_URI=s3://...` | Layers `chart/values-gpu.yaml`, validates and activates the promoted checkpoint |
| **Cluster GPU (train + gate + activate)** | `SERVING_DEVICE=gpu`, `RUN_FINETUNE_PIPELINE=true` | Auto-provisions EvalHub (`EVAL_HUB_CREATE=true`), compiles and runs `noka-fine-tuning` and `noka-candidate-gate`, verifies receipts, and activates on pass |
| **Cluster vLLM CPU** | `SERVING_DEVICE=cpu` | vLLM CPU ServingRuntime + KServe (no GPU required) |
| **Cluster CPU dev** | `SERVING_DEVICE=cpu-dev` | Layers `chart/values-dev.yaml` (llama.cpp); defaults to `Qwen/Qwen2.5-0.5B-Instruct` unless `MODEL_URL`/`MODEL_ID`/`STUDENT_MODEL` is set |
| **Local Compose** | `SERVING_DEVICE=compose` | Starts the local `podman compose` stack (no OpenShift cluster required) |

```bash
test -e .env || cp .env.example .env
# Edit .env for your target profile
make preflight
make up
```

To pass extra Helm flags (`--set`, `-f`, etc.) without editing the chart, set `HELM_EXTRA_ARGS` in `.env` or pass it on the command line:

```bash
make up HELM_EXTRA_ARGS="--set ui.replicas=2 --set bff.ogxReasoningEffort=low"
```

If a training or gate attempt fails, fix the underlying issue and resume with:

```bash
make up RETRY_FAILED=1
```

## Building and Pushing Custom Images

To deploy from your own registry instead of `quay.io/rh-ai-quickstart`, set `IMAGE_REGISTRY` and `IMAGE_TAG` in `.env` (default tag is `0.1.0`):

```bash
export IMAGE_TAG=0.1.0
make containers-build IMAGE_REGISTRY="$IMAGE_REGISTRY" IMAGE_TAG="$IMAGE_TAG"
make push-images IMAGE_REGISTRY="$IMAGE_REGISTRY" IMAGE_TAG="$IMAGE_TAG"
```

This builds and pushes the six application images: `noka-bff`, `noka-ui`, `noka-bootstrap`, `noka-llama-server`, `noka-guardrails`, and `noka-evals`. If you enable OSFT fine-tuning, also build and push the trainer image:

```bash
make containers-build-osft containers-push-osft IMAGE_REGISTRY="$IMAGE_REGISTRY" IMAGE_TAG="$IMAGE_TAG"
```

## Optional Feature Configuration

### Embedding Model

By default, OGX loads **GSMA OTel-Embedding-109M** (`farbodtavakkoli/OTel-Embedding-109M`, dimension `768`) inline on CPU via `sentence-transformers` — no extra pod or GPU is required.

Because pgvector stores fixed-width vectors, changing embedding models or dimensions cannot re-embed an existing vector store in place. Point `bff.ogxVectorStoreName` at a fresh name and let the seed job rebuild it.

For larger embedding models that require a GPU (for example, `farbodtavakkoli/OTel-Embedding-600M` at dimension `1024`), switch to the dedicated vLLM pooling Deployment (`embedding.provider=vllm`) in `.env`:

```bash
EMBEDDING_MODE=vllm-pooling-gpu
EMBEDDING_MODEL=farbodtavakkoli/OTel-Embedding-600M
EMBEDDING_DIMENSION=1024
OGX_VECTOR_STORE_NAME=noc-corpus-600m
```

Do **not** include the `sentence-transformers/` prefix in `EMBEDDING_MODEL` — `make up` writes it directly to `embedding.modelId`, and the seed Job adds the provider prefix automatically.

### NeMo Guardrails (Chat Moderation)

The chart deploys **NeMo Guardrails** (`noka-guardrails`) as a private CPU workload for fail-closed **input** safety and topic moderation, paired with in-process **output** redaction in `noka-bff`:

- **`make up` default:** `ENABLE_GUARDRAILS=true` across all cluster modes (set `ENABLE_GUARDRAILS=false` in `.env` to disable).

When enabled:
- `noka-bff` sends user prompts to `noka-guardrails` (`/v1/checks`) before forwarding to OGX; a rejection blocks the request, and an unavailable moderator or invalid verdict fails closed without calling the model.
- For chat output, `noka-bff` buffers the completed model reply and citations in-process, applies local sensitive-data redaction (`[REDACTED]`), and enforces output size (`128 KiB`) and citation (`32`) limits before streaming to the UI (it does not call `noka-guardrails` on chat answers; only `POST /api/retrieve` moderates retrieved chunks via `noka-guardrails`).
- Guarded deployments keep the OGX route disabled so browser traffic always flows through the BFF.
- `make verify-deploy` probes Guardrails health and verifies both benign approval and disallowed-content blocking.

### Authentication (Per-User Chat History)

By default (`AUTH_ENABLED=true`), `make up` enables OpenShift `oauth-proxy` so viewers authenticate with their cluster account and see only their own chat sessions (accessing another user's session returns `404`). The BFF trusts identity headers only over the proxy's loopback hop (`proxy_headers=False`).

Prerequisites (validated by `make preflight` and `make up`):
1. Route host — auto-discovered from the cluster ingress domain, or set explicitly via `UI_ROUTE_HOST` in `.env`. The OAuth redirect URL is `https://<host>/oauth2/callback`.
2. An `OAuthClient` named `AUTH_CLIENT_ID` (default `noka`) with `grantMethod: auto` and that redirect URI.
3. A Secret named `AUTH_SECRET_NAME` (default `noka-oauth-proxy`) with `client-secret` and `cookie-secret` keys.

Set `AUTH_ENABLED=false` in `.env` for single-user anonymous demos or deployments running the in-cluster eval Job without a browser OAuth session.

### Swapping the Served GGUF (`cpu-dev` Path)

On `SERVING_DEVICE=cpu-dev`, setting `MODEL_URL=https://.../other.gguf` (in `.env` or on the `make deploy` command line) switches the served GGUF: the shared-volume path, S4 key, and MLflow registered-model name all derive from the filename. Set `MODEL_NAME` to override the derived MLflow registry name. Set `serving.cpu.modelRegistry.enabled=false` to bypass MLflow and use the plain S4/`modelUrl` path.

### GSMA Corpus Subsets

To supplement the 10 bundled runbooks with public GSMA telecom standards from HuggingFace (requires cluster egress to `huggingface.co` and `datasets-server.huggingface.co`), set in `.env`:

```bash
GSMA_ENABLED=true
GSMA_SOURCES=3gpp,etsi,oran,itu,tcc
GSMA_PER_SOURCE=5
GSMA_3GPP_RELEASE=Rel-19
```

## Validating and Deleting Deployments

```bash
# Standalone smoke test (Helm release, UI route, BFF health/ready, chat smoke, Helm test, Guardrails canary)
make verify-deploy NAMESPACE=<your-namespace>

# Remove the Helm release (retains s4-data, model-cache, pg-data-pgvector-0, and optional sdg-teacher-cache / embedding-vllm-cache PVCs)
make undeploy NAMESPACE=<your-namespace>
```

Uninstalling removes the release workloads and can delete the Helm-managed `ogx-ai-data` PVC while retaining `s4-data`, `model-cache`, `pg-data-pgvector-0` (StatefulSet `volumeClaimTemplates`), and—when enabled—`sdg-teacher-cache` and `embedding-vllm-cache` (`helm.sh/resource-policy: keep`). Deleting the OpenShift project removes all remaining claims and namespaced resources.

## Environment Variables Reference

User-facing settings live in `.env` (copy from [`.env.example`](../.env.example)). `make up`, `make preflight`, and `make pipelines-compile` parse `.env` directly; other `Makefile` targets include `.env` and export BFF variables into `make dev-api`. In-cluster pods read their environment from Helm values, not `.env`.

### Deployment & Serving

| Variable | Default | Purpose |
|----------|---------|---------|
| `IMAGE_REGISTRY` | `quay.io/rh-ai-quickstart` | Container registry for application images |
| `IMAGE_TAG` | `0.1.0` | Tag for application images |
| `NAMESPACE` | `noka` | Target OpenShift namespace |
| `SERVING_DEVICE` | `gpu` | `gpu` (vLLM GPU + KServe, base model out of the box), `cpu` (vLLM CPU + KServe), `cpu-dev` (`values-dev.yaml`), or `compose` |
| `GPU_PROFILE` | `custom` | `custom` (any available NVIDIA GPU), `l40s-48gb`, `a100-80gb`, or `a100-40gb` |
| `SERVING_MAX_MODEL_LEN` | `32768` (`8192` on CPU) | Context window kept in sync across vLLM `--max-model-len`, `promotedMaxModelLen`, and OGX `maxTokens` |
| `SERVING_GPU_MEMORY_UTILIZATION` | `0.9` | vLLM `--gpu-memory-utilization` fraction in `(0, 1]` |
| `SERVING_TEMPERATURE` | `0` | vLLM default sampling temperature in `[0, 2]` |
| `SERVING_REPETITION_PENALTY` | `1.03` | vLLM default `repetition_penalty` in `(0, 2]` (merged into `--override-generation-config`) |
| `SERVING_CHECKPOINT_URI` | *(empty)* | Exact S3 URI of a promoted GPU checkpoint (`s3://<bucket>/models/openai/gpt-oss-20b/osft/<checkpoint>`) |
| `ENABLE_GUARDRAILS` | `true` | Enable NeMo Guardrails input moderation and BFF output redaction |
| `AUTH_ENABLED` | `true` | Enable OpenShift `oauth-proxy` per-user authentication (`AUTH_CLIENT_ID`, `AUTH_SECRET_NAME`, `UI_ROUTE_HOST`, `UI_ROUTE_TIMEOUT`) |
| `BFF_REASONING_EFFORT` | `low` | OpenAI Responses `reasoning.effort` (`""`, `low`, `medium`, `high`) forwarded by BFF |
| `BFF_VERBOSITY` | `high` | OpenAI Responses `text.verbosity` (`""`, `low`, `medium`, `high`) forwarded by BFF |
| `BFF_EMPTY_COMPLETION_FALLBACK` | `tools_disabled` | Retry mode when a completion ends without visible text (`""` or `tools_disabled`) |
| `BFF_CHAT_SYSTEM_PROMPT` | *(built-in)* | Optional override for the BFF system prompt (`CHAT_SYSTEM_PROMPT`); empty keeps `DEFAULT_SYSTEM_PROMPT` |
| `BFF_MAX_FILE_SEARCH_CALLS` | `1` | Per-request cap on built-in `file_search` calls (OGX `max_tool_calls`) |
| `BFF_MAX_FILE_SEARCH_RESULTS` | `12` | Per-call cap on `file_search` results (OGX `max_num_results`, 1–50); empty keeps OGX's default result window |
| `BFF_MIN_RELEVANCE` | *(empty)* | Pre-generation retrieval gate: below this normalized relevance (0–1) the chat answers "not documented" without calling the model; unset disables the gate |
| `MODEL_CACHE_SIZE` / `S4_STORAGE_SIZE` | `60Gi` / `60Gi` | PVC sizes for `model-cache` and `s4-data` |
| `HF_TOKEN` | *(empty)* | Optional HuggingFace token applied as the `hf-token` Secret via stdin (only needed for gated models or `GSMA/ot-lite` eval pulls) |
| `MODEL_URL` / `MODEL_NAME` | *(empty)* | `cpu-dev` GGUF download URL and optional MLflow registry name override |
| `HELM_EXTRA_ARGS` | *(empty)* | Additional `--set` / `-f` flags forwarded to Helm by `make up` (can be set in `.env` or on the command line) |

### BFF & UI

| Variable | Default | Purpose |
|----------|---------|---------|
| `VITE_API_BASE_URL` | `http://localhost:8000` | BFF URL for local UI dev; leave empty in-cluster (same-origin `/api`) |
| `OGX_BASE_URL` | `http://localhost:8321` (`.env.example`; Python defaults: `http://ogx:8321` in BFF, `http://ogx-ai:8321` in `seed-corpus`) | OGX orchestrator endpoint (set in-cluster by Helm) |
| `OGX_MODEL` | *(empty locally)* | Served model id registered in OGX (e.g., `noka-llm/openai/gpt-oss-20b`) |
| `OGX_VECTOR_STORE_NAME` | `noc-corpus` | Vector store name resolved to OGX's id at runtime (`OGX_VECTOR_STORE_ID` overrides) |
| `OGX_VECTOR_STORE_TTL_SECONDS` | `300` | Cache TTL for name-resolved vector store id |
| `OGX_API_KEY` | *(empty)* | Optional API key for OGX |
| `MODEL_TIMEOUT_SECONDS` | `60` (`900` in-cluster) | Per-read-gap timeout (and guarded buffered-collection budget) for model calls |
| `CORS_ORIGINS` | `http://localhost:5173` | Comma-separated allowed CORS origins |

### Storage, Corpus & MLflow

| Variable | Default | Purpose |
|----------|---------|---------|
| `S4_ENDPOINT` / `S4_SECURE` | `http://localhost:7480` / `false` (`.env.example`; Python defaults when unset: `""` / `true`) | Object-store endpoint and TLS flag |
| `S4_ACCESS_KEY` / `S4_SECRET_KEY` | *(empty locally)* | Object-store credentials |
| `S4_BUCKET` | `noka-artifacts` (`.env.example`; Python default when unset: `network-operations-knowledge-assistant`) | Bucket for corpus, datasets, and checkpoints |
| `OGX_WAIT_SECONDS` | `900` | Seed job wait budget for OGX `/v1/health` (`corpus.ogxWaitSeconds`) |
| `EMBEDDING_MODE` | `inline-cpu` | Embedding provider mode for `make up`: `inline-cpu` (default) or `vllm-pooling-gpu` |
| `EMBEDDING_MODEL` / `EMBEDDING_DIMENSION` | `farbodtavakkoli/OTel-Embedding-109M` (`make up`) or `sentence-transformers/farbodtavakkoli/OTel-Embedding-109M` (local `seed-corpus`) / `768` | Embedding model and vector dimension. Do **not** include the `sentence-transformers/` prefix in `EMBEDDING_MODEL` when running `make up` (it is written straight to `embedding.modelId` and prefixed by the seed Job) |
| `GSMA_ENABLED` / `GSMA_SOURCES` / `GSMA_PER_SOURCE` / `GSMA_3GPP_RELEASE` | `false` / `3gpp,etsi,oran,itu,tcc` / `5` / `Rel-19` | Optional GSMA standards subset fetch settings |
| `MLFLOW_TRACKING_URI` | `https://mlflow.redhat-ods-applications.svc:8443` | Platform MLflow tracking URL |
| `MLFLOW_CREATE_RBAC` | `true` | Controls whether `make up` creates MLflow and pipeline RBAC bindings; set `MLFLOW_CREATE_RBAC=false` on restricted namespaces where admins pre-provision RBAC |

### Fine-Tuning, SDG Teacher & Evaluation

| Variable | Default | Purpose |
|----------|---------|---------|
| `RUN_FINETUNE_PIPELINE` | `false` | Enable the GPU fine-tuning and Eval Hub gate pipelines in `make up` |
| `TEACHER_MODE` | `external` | `external` (call `TEACHER_API_URL`, recommended) or `in-cluster` (self-host the vLLM teacher; scale `sdg.teacher` GPUs/TP for `gpt-oss-120b` or use a smaller `TEACHER_MODEL`) |
| `TEACHER_API_URL` / `TEACHER_API_KEY` | *(empty)* | External OpenAI-compatible teacher endpoint and optional bearer token (stored in `sdg-teacher-key` Secret) |
| `TEACHER_MODEL` | `openai/gpt-oss-120b` | Teacher model ID used by SDG Hub flows (and served by `sdg-teacher` when `TEACHER_MODE=in-cluster`) |
| `TEACHER_GPU_COUNT` / `TEACHER_CACHE_SIZE` | `2` / `70Gi` | GPU count (`--tensor-parallel-size` + `nvidia.com/gpu`) and weight-cache PVC size for `TEACHER_MODE=in-cluster` |
| `DATASET_S3_KEY` | *(empty)* | Reuse a pre-generated S4 JSONL dataset (e.g. `sdg/sdg_output.jsonl`) instead of running SDG |

See [docs/fine-tuning-pipeline.md](fine-tuning-pipeline.md) and [`.env.example`](../.env.example) for `OSFT_*`, `SDG_*`, `EVAL_HUB_*`, `PIPELINE_GATE_MODE`, `PIPELINE_DEMO_MIN_CORRECT`, and `EVAL_*` variables.

## Security Notes

- **On-cluster inference:** No external AI API is called in the answer path; model serving, pgvector, S4, OGX, and Guardrails are cluster-local Services with no external Routes.
- **Secret handling:** `make deploy` applies `HF_TOKEN` into the `hf-token` Secret over stdin (never via Helm `--set`). For bare Helm installs, pre-create `hf-token` (`HF_TOKEN` key) and `eval-judge-key` (`EVAL_JUDGE_API_KEY` key) where needed.
- **Demo credentials:** Default cluster-internal credentials for pgvector (`postgres` / `rag_password`) and S4 (`s4admin` / `s4secret`) are for demo use only — rotate them via `--set` overrides for any non-demo deployment.
- **Least-privilege RBAC:** Application pods run under a namespace-scoped ServiceAccount. The only ClusterRole-referencing RoleBindings are the optional MLflow and Data Science Pipelines bindings scoped to the release namespace. `make up` defaults to `MLFLOW_CREATE_RBAC=true` (creating both bindings out of the box); on restricted clusters, have an admin pre-provision them and set `MLFLOW_CREATE_RBAC=false` in `.env`.
- **TLS:** OpenShift Routes use edge TLS termination with HTTP-to-HTTPS redirect; in-cluster MLflow traffic uses TLS verified with the OpenShift service CA.
