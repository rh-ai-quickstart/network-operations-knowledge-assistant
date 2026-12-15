# Network Operations Knowledge Assistant

Give telecom NOC engineers grounded, source-cited answers from their runbooks with an on-cluster RAG assistant on OpenShift AI.

## Table of Contents

- [Overview](#overview)
- [Detailed description](#detailed-description)
  - [See it in action](#see-it-in-action)
  - [Architecture diagrams](#architecture-diagrams)
- [Requirements](#requirements)
  - [Minimum hardware requirements](#minimum-hardware-requirements)
  - [Minimum software requirements](#minimum-software-requirements)
  - [Required user permissions](#required-user-permissions)
- [Deploy](#deploy)
  - [Prerequisites](#prerequisites)
  - [Installation](#installation)
  - [Validating the deployment](#validating-the-deployment)
  - [Delete](#delete)
- [Repository structure](#repository-structure)
- [References](#references)
- [Technical details](#technical-details)
- [Tags](#tags)

## Overview

Network Operations Centers at mobile operators maintain hundreds of internal runbooks, vendor equipment manuals, and incident playbooks — and engineers waste precious minutes searching through them during outages, when speed matters most. A general-purpose LLM can't help: it doesn't know the operator's topology, escalation procedures, or vendor-specific configurations. This quickstart deploys a chat assistant that answers telecom operational questions with responses grounded in the operator's own documents, complete with inline source citations. It is aimed at telecom operators and enterprise teams building domain-specific AI assistants, and at ML platform teams evaluating open-model alternatives to proprietary LLM APIs.

## Detailed description

During a network incident, a NOC engineer typically needs to recall the exact first-response steps for a specific RAN alarm, the escalation criteria for a BTS failure, or the BGP flap recovery procedure — knowledge spread across runbooks, vendor manuals, and playbooks that predate the engineer and each other. Searching them under pressure is slow and error-prone, and a generic AI assistant asked the same questions will either refuse or hallucinate plausible-but-wrong procedures — which is worse than no answer during an outage.

This quickstart addresses that with a retrieval-augmented assistant built entirely from open components on Red Hat OpenShift AI. The demo corpus ships with telecom runbooks covering alarm triage and incident response, IP/transport troubleshooting, RAN operations, 5G/EPC core network procedures, and escalation and vendor coordination. When an engineer asks a question, the assistant retrieves the relevant passages, generates an answer with the served model, and shows the source documents inline, so every answer can be traced back to the runbook it came from. The served model is OpenAI's open-weights GPT-OSS 20B, running on-cluster — no external AI API is called anywhere in the answer path.

Beyond the deployed assistant, the build-time pipeline generates synthetic data from the corpus, runs orthogonal subspace fine-tuning (OSFT) of GPT-OSS 20B with Red Hat Training Hub, and evaluates the result before promotion. Deployment offers two serving paths — a GPU path (vLLM + KServe) for full-fidelity serving, and a CPU path (vLLM CPU ServingRuntime + KServe, the chart default) for clusters without GPUs — selected with a single Helm values flag. A self-serve llama.cpp dev flag (`SERVING_DEVICE=cpu-dev`) is also available for quick iteration on the serving layer.


### See it in action

- [Demo script](docs/demo-script.md) — a ~10-minute guided walkthrough (setup, primary user journey, architecture callout, cleanup) for presenting this quickstart.

### Architecture diagrams

[Mermaid source](docs/images/architecture-diagram.mmd)

```mermaid
flowchart TB
  User([User]) --> Route["OpenShift Route"] --> UI["Chat UI"] --> BFF["Chat API"]
  BFF -->|"Input and buffered output checks when enabled"| MOD["NeMo Guardrails — fail closed"]
  BFF -->|"Responses API + file search"| OGX["OGX RAG orchestration"]
  OGX --> VEC["PostgreSQL + pgvector"]
  OGX --> SERVE["GPU serving — GPT-OSS 20B, vLLM + KServe"]
  OGX --> CPU["CPU serving — GPT-OSS 20B, vLLM CPU + KServe"]
  OGX -.-> DEV["CPU development — llama.cpp"]
  S4["S4 object storage"] --> ING["Docling parse, chunk and embed"] --> OGX

  UP["make up — preflight, Helm deployment and corpus seeding"] --> DSPA["Data Science Pipelines — optional GPU fine-tuning"]
  DSPA --> DATA["Generate synthetic data with SDG Hub or reuse a validated dataset"]
  S4 --> DATA
  DATA --> FT["GPT-OSS 20B OSFT — Kubeflow Trainer v2 + Red Hat Training Hub"]
  FT -->|"Candidate checkpoint"| S4
  DSPA --> BASE["Pinned base model without retrieval"]
  FT --> OSFT["OSFT candidate without retrieval"]
  FT --> RAG["Same OSFT candidate with isolated RAG"]
  BASE --> GATE["Three-way comparison gate"]
  OSFT --> GATE
  RAG --> GATE
  GATE -->|"Pass"| PROMOTE["Stage in S4 and register in MLflow"]
  PROMOTE -->|"Run-scoped gate and promotion receipts"| VERIFY["make up — validate receipts and checkpoint"]
  VERIFY -->|"Activate and smoke-test"| SERVE
  S4 -->|"Validate an existing vetted GPU checkpoint"| SERVE
  GATE -->|"Fail"| STOP["Stop before promotion"]
```

The chat API sends questions to OGX, which retrieves indexed runbook passages and uses the configured model to generate answers with citations. When moderation is enabled, the API checks input and buffers model output until Guardrails approves it. The GPU fine-tuning path prepares a candidate, compares all three evaluation legs, and verifies the promoted checkpoint before activation.

## Requirements

> _This section groups all prerequisites users need before deploying_

### Minimum hardware requirements

**Application stack (both paths):**
- CPU: 1 vCPU (request) / 2 vCPU (limit) — BFF, UI, and OGX combined
- Memory: 3 GiB (request) / 7 GiB (limit) — BFF 256 Mi/512 Mi, UI 128 Mi/256 Mi, OGX 2 Gi/6 Gi
- Storage: ~30 GiB persistent — vector store (5 Gi), object store for corpus and artifacts (20 Gi), OGX data (2 Gi)

**LLM — GPU path (vLLM + KServe, verified path):**
- CPU: 4 vCPU (request) / 8 vCPU (limit)
- Memory: 8 GiB (request) / 16 GiB (limit)
- GPU: 1 NVIDIA GPU — verified on L40S; A10G and A100 80GB also work (the predictor tolerates the standard GPU-node taints)
- Storage: 30 GiB persistent model-cache PVC (holds the ~13 GB GPT-OSS 20B MXFP4 snapshot across restarts) plus 10 GiB ephemeral scratch

**Fine-tuning pipeline (`make up` with `RUN_FINETUNE_PIPELINE=true`):**
- GPU: at least 3 GPU workers — FSDP2 shards the ~39 GiB BF16 GPT-OSS 20B across workers, and a single card OOMs at any sequence length. Verified on 5 nodes with one L40S (48 GB) each, peaking at ~17.6 GiB per card; the chart defaults to 8 workers on 48 GB cards (4 on A100 80GB). Set `OSFT_NUM_NODES` to the cards free at submit time — `make up` preflight fails fast with "Profile needs N GPU nodes. Reduce OSFT_NUM_NODES or add capacity." instead of hanging mid-train.
- One GPU per node is enough; A10G (24 GB) and L40S (48 GB) both work — the trainer tolerates the standard GPU taints plus the `g5-gpu` and `g6e-gpu` taints.
- Memory: 52 GiB (request) / 56 GiB (limit) per trainer pod; rank0 additionally lands on a node meeting `OSFT_RANK0_MIN_NODE_MEMORY_GIB`.
- The candidate-gate leg reuses GPU capacity the trainer vacates, so no extra cards are needed for evaluation.
- Training speed is interconnect-bound, not GPU-bound: extra workers beyond ~3 barely change step time; `OSFT_EFFECTIVE_BATCH_SIZE` is the real speed lever.

**LLM — CPU path (vLLM CPU ServingRuntime + KServe, chart default):**
- CPU: 4 vCPU (request) / 8 vCPU (limit)
- Memory: 12 GiB (request) / 24 GiB (limit)
- Storage: 30 GiB persistent model-cache PVC (holds the ~13 GB GPT-OSS 20B snapshot across restarts) plus 10 GiB ephemeral scratch

**LLM — CPU dev flag (`SERVING_DEVICE=cpu-dev`, llama.cpp):**
- CPU: 1 vCPU (request) / 4 vCPU (limit)
- Memory: 12 GiB (request) / 16 GiB (limit)
- Storage: 25 GiB shared volume for the GGUF checkpoint

> **Note**: The dev-flag llama.cpp path exists for quick iteration on clusters without the OpenShift AI serving operators (and for the local compose stack); it is never used for real serving. The GPU path is the verified primary path.

### Minimum software requirements

- Red Hat OpenShift 4.x with Red Hat OpenShift AI installed (verified on a cluster running the OpenShift AI rhoai-v3.5 components)
- OpenShift AI Model Serving (KServe) with the vLLM ServingRuntime — required for both real serving paths (GPU and CPU)
- OpenShift AI platform MLflow (operator-managed, used for model registry; the chart creates the consuming RBAC)
- Client tools: `oc` CLI (4.x), `helm` 3.x, and `podman` (or `docker`) plus `make` for building images from source

### Required user permissions

This quickstart can be deployed by a regular OpenShift user with:

- Permission to create a project (namespace) and deploy into it via Helm
- Permission to run workloads that consume GPUs in that namespace (GPU path)

No cluster-admin access is needed for the base deployment. One caveat: the optional MLflow and Data Science Pipelines role bindings the chart can create reference cluster-scoped ClusterRoles, and OpenShift's escalation rules let only a user who already holds the granted permissions create such a binding — on restricted clusters an administrator must pre-provision that RBAC out-of-band (the chart's `mlflow.rbac.create=false` expects exactly that; `make up` exposes it as `MLFLOW_CREATE_RBAC`).


## Deploy

> _This section contains all deployment instructions_

### Prerequisites

Before deploying, ensure you have:

- Access to a Red Hat OpenShift cluster with OpenShift AI installed (see [Minimum software requirements](#minimum-software-requirements))
- `oc` CLI installed and logged in to the cluster
- `helm` CLI (3.x) installed
- `podman` (or `docker`) and `make`, if you will build the images yourself
- A container registry you can push to (for example, a personal Quay repository), unless you deploy from the pre-built images in the default `quay.io/rh-ai-quickstart` registry
- An optional HuggingFace token — only needed for gated models; GPT-OSS 20B and the embedding model are ungated, so most deployments need none

### Installation

All cluster operations go through Makefile targets; the targets wrap Helm, which is the sole cluster install entry point.

1. Clone the repository and configure your deployment:

```bash
git clone https://github.com/rh-ai-quickstart/network-operations-knowledge-assistant.git
cd network-operations-knowledge-assistant

cp .env.example .env
# For a private build, set IMAGE_REGISTRY in .env — no sourcing needed:
# the Makefile loads .env automatically and exports what deploy needs.
```

The `.env` file also holds optional settings such as `NAMESPACE`, `SERVING_DEVICE`, and `HF_TOKEN`.

2. (Only if using your own registry) Build and push the application images:

```bash
export IMAGE_TAG=0.2.4
make containers-build IMAGE_REGISTRY="$IMAGE_REGISTRY" IMAGE_TAG="$IMAGE_TAG"
make push-all-images REGISTRY="$IMAGE_REGISTRY" VERSION="$IMAGE_TAG"
```

This builds the six application images (`noka-bff`, `noka-ui`, `noka-bootstrap`, `noka-llama-server`, `noka-guardrails`, `noka-evals`) and pushes them to your registry. If you enable the fine-tuning path (`osft.enabled`), also build and push its trainer image: `make containers-build-osft containers-push-osft` (same `IMAGE_TAG`).

3. Deploy to your OpenShift cluster:

```bash
make preflight
make up
```

`make preflight` validates the selected deployment profile and the cluster's capabilities; `make up` reconciles the Helm release, waits for verified serving, seeds and verifies the corpus, and prints the chatbot URL (see [Deploy with `make up`](#deploy-with-make-up) for the per-profile details). The first install downloads model weights and seeds the corpus, so allow up to 30 minutes. If you built and pushed your own images in step 2, put the same registry and tag in `.env` (`IMAGE_REGISTRY`, `IMAGE_TAG`) so `make up` deploys them.

The lower-level `make deploy` target (a direct `helm upgrade --install` that creates the namespace if needed, pulls subchart dependencies, and waits for post-install jobs) remains available for scripted or standalone use — with one caveat: the chart's `serving.requirePromotedCheckpoint` value defaults to `true` and `make deploy` never overrides it, so on **any** profile a bare `make deploy` keeps the chatbot UI and BFF scaled to zero until a promoted checkpoint URI is pinned (`SERVING_CHECKPOINT_URI`) or the requirement is relaxed (`--set serving.requirePromotedCheckpoint=false`); until then `make verify-deploy` fails against it. Use `make up`, which applies the profile before starting the chatbot (on GPU it pins `SERVING_CHECKPOINT_URI` or runs the training pipeline; on CPU it sets `serving.requirePromotedCheckpoint=false`).

#### Model

The chart deploys its own model — OpenAI's open-weights **GPT-OSS 20B** (MXFP4) — so no external model endpoint or API key is needed:

- **GPU path** (`SERVING_DEVICE=gpu`): vLLM behind a KServe InferenceService, full fidelity. Requires a GPU (see [Minimum hardware requirements](#minimum-hardware-requirements)).
- **CPU path** (`SERVING_DEVICE=cpu`, the chart default): vLLM behind a KServe InferenceService via a vLLM CPU ServingRuntime — one serving technology on every path used for real serving, operator-managed.
- **CPU dev flag** (`SERVING_DEVICE=cpu-dev`): the self-serve llama.cpp stack serving the pre-converted GGUF checkpoint, for quick iteration on clusters without the OpenShift AI serving operators (and for the local compose stack); never used for real serving.

GPT-OSS 20B is ungated, so no HuggingFace token is required to download it. Model connectivity is verified after deployment by the included Helm test (part of `make verify-deploy`).

#### Embedding model

The RAG embedding model is configurable via the chart's `embedding.*` values. The default is the small GSMA **OTel-Embedding-109M** (768-dim), loaded inline by OGX's embedded sentence-transformers provider on CPU — no extra workload. To swap models, set `embedding.modelId` plus the matching `embedding.dimension`; because pgvector stores fixed-width vectors, an existing store cannot be re-embedded or re-dimensioned — point `bff.ogxVectorStoreName` at a fresh name and let the seed job rebuild it.

For embedding models too large for inline CPU serving, set `embedding.provider: vllm` (optionally with a larger `embedding.modelId`, e.g. `farbodtavakkoli/OTel-Embedding-600M` at dimension 1024):

```bash
make deploy HELM_SET="--set embedding.provider=vllm --set-string embedding.modelId=farbodtavakkoli/OTel-Embedding-600M --set embedding.dimension=1024"
```

This renders a dedicated vLLM `--runner pooling` Deployment (GPU) that OGX calls over the OpenAI-compatible embeddings API; the CPU inline default needs no GPU.

#### Guardrails (optional chat moderation)

The chart deploys NeMo Guardrails as a private CPU workload for chat input and output moderation. The Helm chart defaults to disabled, and the GPU profile for `make up` enables moderation by default. Set `ENABLE_GUARDRAILS` in `.env` to override the profile. Guarded deployments keep the OGX route disabled so browser clients use the BFF. To enable it with `make deploy`, run:

```bash
make deploy HELM_SET="--set guardrails.enabled=true"
```

Keep the Helm setting in your gitignored `.env` to apply it on subsequent deploys. When enabled, the BFF checks input before forwarding it and buffers the complete model reply and citations until output approval. A rejection blocks the content. An unavailable moderator or invalid verdict returns an error without releasing the content. The Services status check uses a moderation canary.

#### Authentication (optional per-user chat history)

By default the chatbot is anonymous and every viewer shares one chat history. For a shared deployment, set `auth.enabled: true` to put an OpenShift `oauth-proxy` sidecar in front of the BFF: viewers log in with their cluster account and each user sees only the conversations they created. Reading or deleting another user's session returns 404. The BFF trusts the identity headers only on the proxy's loopback hop.

Enabling it has three install prerequisites, enforced loudly at render or install time:

1. Set an explicit `ui.route.host` — the OAuth redirect URL is derived from it (`https://<host>/oauth2/callback`).
2. Provide an `OAuthClient` named `auth.clientId` with that redirect URI.
3. Provide a Secret (default name `noka-oauth-proxy`) with `client-secret` and `cookie-secret` keys matching it.

Creating the cluster-scoped `OAuthClient` needs elevated permissions. Either pre-provision it and keep `auth.createResources: false` (the default), or have a cluster admin install with `auth.createResources: true` plus `auth.clientSecret`/`auth.cookieSecret` — the chart then renders the Secret and OAuthClient too:

```bash
make deploy HELM_SET="--set auth.enabled=true --set ui.route.host=noka.apps.example.com --set auth.clientId=noka --set auth.createResources=true --set auth.clientSecret=<secret> --set auth.cookieSecret=<32-byte-secret>"
```

An authenticated deployment is not compatible with the in-cluster eval job or pipeline legs, which call the BFF without a browser session; keep `auth.enabled: false` there.

### Validating the deployment

`make up` already verifies the deployment it reconciles: it waits for verified serving, sends an end-to-end chat request, and prints the chatbot URL. The standalone smoke test below applies to `make deploy` runs where the chatbot is actually running — a pinned `SERVING_CHECKPOINT_URI` or `serving.requirePromotedCheckpoint=false` (see the `make deploy` caveat above; on a bare deploy the chatbot workloads are scaled to zero and the check fails by design):

1. Run the post-install smoke test:

   ```bash
   make verify-deploy NAMESPACE=<your-namespace>
   ```

   This checks the Helm release and UI route, probes the BFF through the UI proxy, and sends an end-to-end chat request. The Helm test checks internal OGX health and model registration. When Guardrails is enabled, the smoke test also checks its health and verifies that the moderation policy approves benign content and blocks disallowed content.

   During startup, the BFF `/ready` endpoint reports whether dependencies are configured. Open the **Services** tab for live dependency status while the predictor loads and the corpus seed job runs.

2. Open the application:

   The `verify-deploy` output prints the UI route host. Open `https://<ui-route-host>/` in a browser and ask an operational question, for example:

   > A cell site reports SITE_DOWN with three correlated alarms in five minutes. What is the triage procedure?

   The assistant streams an answer grounded in the seeded runbooks. When OGX returns file citation annotations, the UI displays the source documents below the reply.

3. Expected `verify-deploy` output (abridged):

   ```
   UI: OK (<ui-route-host>)
   {"status":"ok","service":"noka-bff", ...}
   == chat smoke test ==
   ... session ... done ... model noka-llm/openai/gpt-oss-20b ...
   == helm test ==
   PHASE: Succeeded
   ```

   If any check fails, inspect the post-install jobs and pods in the deploy namespace from the OpenShift console — the bootstrap, seed, and model-sync jobs must show `Complete` before the assistant can answer.

### Delete

To remove the deployment:

1. Uninstall the Helm release:

   ```bash
   make undeploy NAMESPACE=<your-namespace>
   ```

2. Helm keeps the model cache and the `s4-data` bucket claim (the chart renders both with `helm.sh/resource-policy: keep`), so the frozen dataset, model mirrors, and promoted checkpoints survive a reinstall. Uninstall can still delete the Helm-managed `ogx-ai-data` claim — back up any application data you need before uninstalling. Deleting the project also removes its remaining claims and other namespaced resources.

## Repository structure

```
.
├── chart/                     # Helm chart — the sole cluster install entry point
│   ├── values.yaml            # vLLM CPU + KServe defaults (real serving)
│   ├── values-gpu.yaml        # GPU overlay (vLLM + KServe via llm-service)
│   ├── values-dev.yaml        # Dev flag (cpu-dev: self-serve llama.cpp)
│   ├── values-ci.yaml         # CI values (Kind E2E: dev flag, no Routes, small model)
│   └── templates/             # BFF/UI/OGX wiring, jobs, RBAC, Helm test
├── packages/
│   ├── api/                   # Chatbot BFF (FastAPI) — /api/chat, health, OGX client
│   ├── ui/                    # Chat UI (React 19 + TypeScript + Vite)
│   ├── bootstrap/             # Artifact-fetch, corpus-seed, and model-sync jobs
│   ├── osft-trainer/          # In-cluster OSFT fine-tuning trainer (TrainJob step, GAP-12)
│   ├── evals/                 # lm-eval telecom-QA + RAGAS evaluation suites
│   └── pipeline/              # KFP fine-tuning chain (Data Science Pipelines, APPENG-7105)
├── serving/llama-server/      # Dev-flag llama.cpp server (Containerfile + entrypoint)
├── corpus/                    # Demo telecom runbooks baked into the bootstrap image
├── notebooks/                 # SDG and OSFT workbench notebooks (build-time pipeline)
├── compose/                   # Local podman-compose stack (CPU path, no cluster)
├── scripts/ci/                # CI helpers (Kind E2E, nightly evals)
├── agent-fleet/               # Optional multi-agent code-review fleet
├── docs/
│   ├── images/                # Architecture diagram (Mermaid source)
│   ├── demo-script.md         # ~10-minute demo walkthrough
│   └── openshift-ai-component-decisions.md  # Advisor-scan dispositions (keep/adopt/park)
└── README.md
```

## References

- [Red Hat OpenShift AI Documentation](https://docs.redhat.com/en/openshift-ai)
- [OpenAI GPT-OSS models](https://github.com/openai/gpt-oss)
- [vLLM Documentation](https://docs.vllm.ai)
- [KServe Documentation](https://kserve.github.io)
- [pgvector](https://github.com/pgvector/pgvector)
- [Docling](https://github.com/docling-project/docling)
- [MLflow](https://mlflow.org)

## Technical details

### Served model

GPT-OSS 20B (MXFP4, ~13 GB weights). On the GPU path the base model is served by vLLM (`vllm/vllm-openai:v0.11.1`) behind a KServe `InferenceService` (RawDeployment mode, 32768-token context); a promoted fine-tuned checkpoint takes over the same Service through the chart's promoted predictor, which runs a newer vLLM (`v0.34.0`) because tuned checkpoints need the newer Transformers tokenizer serialization. On the CPU path (the chart default) the model is served by the vLLM CPU ServingRuntime behind the same KServe `InferenceService` (8192-token context) — both downloaded once to a persistent 30 Gi `model-cache` PVC. The dev flag (`cpu-dev`) instead serves the pre-converted GGUF checkpoint with llama.cpp's `llama-server` in a 16 Gi pod. The model id is registered in the OGX orchestrator as `noka-llm/openai/gpt-oss-20b` and in the platform MLflow registry with its S3 artifact source.

**cpu-dev-path model source.** The GGUF is resolved through the platform MLflow model registry (registered model `gpt-oss-20b-gguf`, `serving.cpu.modelRegistry.modelName`): the bootstrap job looks up the highest registered version, takes its `s3://` source, and fetches the object onto the shared models volume — skipping the download entirely when the local file already matches (ETag check). On a fresh cluster with an empty registry, the first deploy self-stages once: the job downloads the GGUF from `serving.cpu.modelUrl`, uploads it to S4, and registers the version, so every later deploy resolves it from the registry. Set `serving.cpu.modelRegistry.enabled=false` for the plain S4/`modelUrl` path (the Kind CI overlay does — it has no platform MLflow).

**Serving a different model.** `make deploy MODEL_URL=https://.../other.gguf` (or `MODEL_URL` in `.env`) switches the served GGUF: the shared-volume path, the S4 key, and the MLflow registry name all derive from the URL's filename, so the new model stages and registers under its own name (`other`) instead of mixing versions into the default `gpt-oss-20b-gguf` entry. `MODEL_NAME` overrides the derived registry name.

**Continuous refresh.** Re-training on new corpus documents is incremental, not from-scratch: `packages/bootstrap` resolves the previous eval-gated checkpoint (`checkpoint_sync.resolve_training_base`) and passes it to the OSFT run as `--resume-from-checkpoint` — the trainer downloads it from S4 itself (marker-gated), so there is no manual staging step, and the chart exposes the same knob as `osft.resumeFromCheckpoint` — and the promoted version records the chain (`CheckpointLineage.parent_checkpoint` lineage tag in the platform MLflow, via `promote-checkpoint --parent-checkpoint`). Activation is a checkpoint pin, not a live traffic split: pin the promoted version's S3 URI (`SERVING_CHECKPOINT_URI` + `make up`) and the predictor restarts on it. A canary rollout plan (`packages/bootstrap/src/bootstrap/canary.py`) exists as an unwired prototype only — nothing calls it, and KServe Serverless mode, its prerequisite for live traffic splitting, is not deployed.

### Deploy with `make up`

Copy `.env.example` to `.env` and set the deployment profile.

- For local Compose, set `SERVING_DEVICE=compose`. For cluster CPU development, set `SERVING_DEVICE=cpu-dev`.
- For vLLM CPU serving on OpenShift, set `SERVING_DEVICE=cpu`.
- To serve an existing vetted GPU checkpoint, set `SERVING_DEVICE=gpu` and `SERVING_CHECKPOINT_URI`.
- To train and activate a GPU candidate, set `SERVING_DEVICE=gpu` and `RUN_FINETUNE_PIPELINE=true`. Configure the teacher or reusable dataset, independent judge, and pinned evaluation inputs in `.env`. Automatic promotion requires an authorized MLflow registry.

```bash
make preflight
make up
```

On OpenShift, `make up` reconciles the Helm release and seeds and verifies the corpus. In training mode it compiles the pipeline from resolved deployment values, submits the matching version to Data Science Pipelines, and monitors the run. It verifies the run-scoped `gate.json` and `promotion.json` receipts and the staged checkpoint before activating the GPU predictor. Failed comparisons stop promotion. After correcting a failed attempt, run `make up RETRY_FAILED=1` to retry it. The command prints the chatbot URL after readiness and chat verification.

### Fine-tuning pipelines

Set `SERVING_DEVICE=gpu` and `RUN_FINETUNE_PIPELINE=true` in `.env`. The cluster needs Data Science Pipelines, Kubeflow Trainer v2, MLflow, and an Eval Hub (the TrustyAI operator's EVALHUB service).

**Fresh cluster (recommended)**: set `EVAL_HUB_CREATE=true` in `.env`. `make up` creates the project's own EvalHub instance in the release namespace, waits for its route, registers the digest-pinned `noka-evals` image as the `telecom-qa` benchmark provider, and wires both into the gate automatically — no manual Eval Hub setup.

**Existing Eval Hub tenant**: set `EVAL_HUB_URL`, `EVAL_HUB_NAMESPACE`, and `EVAL_HUB_PROVIDER_ID` instead. To register the digest-pinned `noka-evals` image with a token that can manage providers in the selected tenant, use the returned provider ID in `.env`.

```bash
EVAL_HUB_TOKEN="$(oc whoami -t)" uv run --package noka-evals --group evalhub \
  python -m evals.evalhub_jobs --url "$EVAL_HUB_URL" --tenant "$EVAL_HUB_NAMESPACE" \
  register --image "$NOKA_EVALS_IMAGE_DIGEST_REF"
```

Run `make up` to start both pipelines. `noka-fine-tuning` generates or reuses SDG data, trains the OSFT checkpoint, verifies the manifest, and writes `candidate.json`. `noka-candidate-gate` accepts that checkpoint URI and runs the benchmark independently.

- **Quickstart demo**. Set `PIPELINE_GATE_MODE=report` to score the candidate on five randomly sampled TeleQnA questions. `make up` prints the score, whether it met the demo target, and the checkpoint URI. The target defaults to two correct answers. Set `PIPELINE_DEMO_MIN_CORRECT` in `.env` or `pipelines.gate.demoMinCorrect` in Helm values to choose an integer from 0 to 5. To activate it manually in the same release, set `RUN_FINETUNE_PIPELINE=false` and `SERVING_CHECKPOINT_URI` to the reported URI in `.env`, then run `make up`.
- **Gated retraining**. Set `PIPELINE_GATE_MODE=enforce` to compare the pinned base model, OSFT, and OSFT with RAG on the same seeded random sample of five TeleQnA questions. The RAG configuration must answer at least four correctly to meet the 70% floor. Both candidate configurations must match or exceed the base score. A passing run writes `gate.json`, stages and verifies the checkpoint, registers it in MLflow, and writes `promotion.json`. The base score is reused when the base revision and benchmark configuration match.

Use `make up RETRY_FAILED=1` to retry a failed leg. The trainer keeps the OSFT hyperparameters configured in the chart. For a standalone training run, pass per-run overrides through `make pipeline-run PIPELINE_LEG=train PIPELINE_PARAMS="--param epochs=1 --param dataset-s3-key=sdg/sdg_output.jsonl"`. To evaluate an existing checkpoint, run the gate leg with `--param checkpoint-uri=<s3-uri>` and, in enforce mode, the pinned corpus manifest URI and SHA-256.

`make pipelines-compile` resolves the deployment profile from `.env`. `make pipelines-compile PIPELINE_COMPILE_DEFAULTS=1` refreshes the default chart artifacts. The standalone chart TrainJob is available when pipelines are disabled. `make evals-in-cluster` runs the nightly quality checks.

#### Serve the promoted checkpoint

The Helm chart keeps the chatbot UI and API scaled to zero until a promoted checkpoint URI is configured. Both workloads wait for that predictor to become healthy before starting. Development deployments can pin an existing promoted checkpoint from the registry.

Copy the S3 artifact URI of the promoted GPT-OSS 20B version from MLflow Model Registry. Set `SERVING_DEVICE=gpu` and `SERVING_CHECKPOINT_URI` to that URI in your gitignored `.env`, then run `make deploy` with the same namespace, image registry, and image tag as your release. The URI must have the form `s3://<bucket>/models/openai/gpt-oss-20b/osft/<checkpoint>`.

The deploy uses the same Service address for the chatbot. The predictor loads the pinned checkpoint before it becomes ready. Check the URI and readiness, then send a message in the UI.

```bash
oc -n <namespace> get isvc gpt-oss-20b-tuned
oc -n <namespace> get isvc gpt-oss-20b-tuned -o jsonpath='{.spec.predictor.initContainers[0].args[0]}{"\n"}'
oc -n <namespace> get svc gpt-oss-20b-vllm -o jsonpath='{.spec.selector.app}{"\n"}'
```

Expect the promoted URI and the selector `isvc.gpt-oss-20b-tuned-predictor`. Keep `SERVING_CHECKPOINT_URI` in `.env` so future deployments keep the checkpoint pinned.


### Components

| Component | Image | Role |
|-----------|-------|------|
| Chat UI | `noka-ui` (React 19 + Vite) | Chat surface, streams SSE replies, renders inline `file_citation` sources |
| Chatbot BFF | `noka-bff` (FastAPI) | `/api/chat` proxy, session handling, graceful degradation if a dependency is down |
| RAG orchestration | `odh-ogx-core` (OGX) | Responses API with `file_search`, configurable embedding model (inline sentence-transformers on CPU by default; optional vLLM pooling server for larger models), vector-store binding |
| Vector store | PostgreSQL + pgvector | Content, embedding, and metadata rows for the corpus |
| Generation (GPU) | vLLM + KServe | Full-fidelity serving of GPT-OSS 20B |
| Generation (CPU) | vLLM CPU + KServe | Operator-managed serving of GPT-OSS 20B on GPU-less clusters |
| Generation (CPU dev flag) | `noka-llama-server` (llama.cpp) | Self-serve GGUF serving for local/dev iteration |
| Object store | aws-compatible-storage (S4) | Demo corpus, model artifacts, FT datasets |
| Fine-tuning pipeline | Data Science Pipelines (DSPA) | Versioned KFP orchestration of the SDG → OSFT → eval → promote chain (`pipelines.enabled`) |
| Bootstrap/seed | `noka-bootstrap` | Idempotent helm-hook jobs: artifact fetch, corpus chunk+embed+register, model sync |

Post-install jobs (bootstrap, seed, model-sync) are Helm hooks that short-circuit on completion markers, so re-deploys and upgrades are fast.

### Environment variables

User-facing configuration lives in `.env` (see `.env.example`). The Makefile loads it automatically: deploy-target variables are wired through to Helm, and the BFF variables below are exported into `make dev-api`'s process environment (the BFF reads the process environment, not the file — `make bff-env-wiring-guard` asserts this wiring). Containers do not read `.env`: in-cluster the chart sets their environment from its own values, and the local compose stack has its own env block (`compose.yml`):

| Variable | Component | Purpose |
|----------|-----------|---------|
| `IMAGE_REGISTRY` | Makefile | Registry for the application images (default `quay.io/rh-ai-quickstart`) |
| `NAMESPACE` | Makefile | Target namespace (default `noka`) |
| `SERVING_DEVICE` | Makefile | `cpu` (vLLM CPU + KServe, default), `gpu` (vLLM GPU + KServe, layers `chart/values-gpu.yaml`), or `cpu-dev` (self-serve llama.cpp, layers `chart/values-dev.yaml`) |
| `HF_TOKEN` | Makefile | Optional HuggingFace token; `make deploy` applies it as the `hf-token` Kubernetes Secret (never a helm `--set`). Only needed for gated models |
| `MODEL_URL` | Makefile | cpu-dev path: GGUF to serve — path, S4 key, and MLflow registry name derive from the filename |
| `MODEL_NAME` | Makefile | Optional override of the MLflow registered-model name derived from `MODEL_URL` |
| `VITE_API_BASE_URL` | UI | BFF base URL for local dev; leave empty in-cluster (same-origin `/api`) |
| `OGX_BASE_URL` | BFF | OGX orchestrator endpoint (set in-cluster by Helm) |
| `OGX_MODEL` | BFF | Served model id registered in OGX |
| `OGX_VECTOR_STORE_NAME` | BFF | Vector store holding the demo corpus; resolved to OGX's generated id at runtime |
| `OGX_VECTOR_STORE_ID` | BFF | Direct vector-store id override |
| `OGX_API_KEY` | BFF | Optional API key for OGX |
| `MODEL_TIMEOUT_SECONDS` | BFF | Budget for the model call inside a guarded chat request (default 60 locally; the chart sets `bff.modelTimeoutSeconds: "900"` in-cluster). It covers the buffered guardrails collection — one generation attempt plus one retry — not the whole HTTP request |
| `CORS_ORIGINS` | BFF | Comma-separated allowed CORS origins |
| `S4_ENDPOINT` / `S4_SECURE` | bootstrap/seed | Object-store endpoint and TLS flag |
| `S4_ACCESS_KEY` / `S4_SECRET_KEY` | bootstrap/seed | Object-store credentials |
| `S4_BUCKET` | bootstrap/seed | Bucket for corpus and artifacts (default `noka-artifacts`) |
| `OGX_WAIT_SECONDS` | seed | Seconds to wait for OGX health before seeding (chart: `corpus.ogxWaitSeconds`, default 900) |
| `EMBEDDING_MODEL` / `EMBEDDING_DIMENSION` | seed | Vector-store embedding model and output dimension (set in-cluster by Helm from the chart's `embedding.*` values; override only for local seed runs, and note an existing store cannot be re-embedded) |
| `MLFLOW_TRACKING_URI` | jobs | Platform MLflow tracking URL (in-cluster, set by Helm) |
| `HELM_SET` | Makefile | Extra `helm` flags for the deploy (e.g. `--set serving.cpu.modelUrl=...` to seed the registry on a fresh cluster) |
| `MODEL_PATH` / `MODEL_URL` | llama-server | GGUF location on the shared volume, or download URL when absent |
| `CTX_SIZE` / `PORT` | llama-server | Context window (default 8192) and listen port |
| `EVAL_MODEL_API_URL` / `EVAL_MODEL_NAME` | evals | OpenAI-compatible endpoint of the model under evaluation |

### Security notes

- No external AI API is called in the answer path; the model runs on-cluster, and model endpoints are cluster-local Services with no external Routes.
- For gated models, put `HF_TOKEN` in the gitignored `.env`. `make deploy` applies the `hf-token` Kubernetes Secret through stdin. Serving, ingestion, and OSFT workloads read the token from a Secret reference. For bare Helm installs, provision `hf-token` with an `HF_TOKEN` key and `eval-judge-key` with an `EVAL_JUDGE_API_KEY` key when the selected endpoints need authentication. Helm values accept Secret names for these credentials.
- The chart ships documented demo credentials for its cluster-internal services (pgvector password, object-store key). These services are ClusterIP-only with no external route, but **change them before any use beyond a demo** via the corresponding `--set` flags.
- The application pods run under a namespace-scoped ServiceAccount; the only cross-namespace RBAC is the chart-created role binding to the platform MLflow, limited to the release namespace.
- OpenShift Routes use edge TLS termination; in-cluster MLflow traffic uses TLS with the service CA.

## Tags

**Title:** Network Operations Knowledge Assistant
**Description:** Give telecom NOC engineers grounded, source-cited answers from their runbooks with an on-cluster RAG assistant on OpenShift AI.
**Industry:** Telecommunications
**Product:** OpenShift AI
**Use case:** knowledge management, network operations
**Partner:** N/A
**Contributor org:** Red Hat
