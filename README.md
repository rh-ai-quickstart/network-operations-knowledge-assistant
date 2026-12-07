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

![Architecture diagram: user traffic through the UI and BFF into OGX RAG orchestration, the pgvector vector store, and the device-keyed CPU/GPU generation backends, with S4 object storage feeding ingestion, and the SDG → fine-tuning → registry → evaluation build-time pipeline](docs/images/architecture-diagram.mmd)

```mermaid
flowchart TB
  User([User]) -->|HTTP| Route["OpenShift Route"]
  Route -->|HTTP| UI["Chat UI — React 19 + TypeScript + Vite, inline file_citation sources"]
  UI -->|"REST /api/chat"| BFF["Chatbot BFF — FastAPI, graceful degradation"]
  BFF -->|"Responses API /v1/responses + file_search"| OGX{{"RAG Orchestration — OGX, OTel-Embedding-109M inline (default)"}}
  OGX -->|"vector_io provider binding, content + embedding + metadata rows"| VEC{{"Vector Store — PostgreSQL + pgvector"}}

  BFF -->|"OpenAI chat/completions 🔒 switchable CPU/GPU"| CPUSERV["Generation Serving CPU — vLLM CPU ServingRuntime + KServe, GPT OSS 20B"]
  BFF -->|"OpenAI chat/completions 🔒 switchable CPU/GPU"| GPUSERV{{"Generation Serving GPU — vLLM + KServe, GPT-OSS 20B"}}
  OGX -->|"OpenAI chat/completions 🔒"| CPUSERV
  OGX -->|"OpenAI chat/completions 🔒"| GPUSERV
  DEV["Generation Serving CPU dev — llama.cpp llama-server, GPT OSS 20B GGUF (cpu-dev flag)"]
  BFF -.->|"OpenAI chat/completions (cpu-dev flag only)"| DEV

  S4{{"Object Storage — S4-backed S3 (aws-compatible-storage)"}}
  S4 -->|"S3 demo corpus 🔒"| ING{{"Document Ingestion — Docling parse, chunking, embedding"}}
  ING -->|"idempotent vector store registration"| OGX

  BOOT["Bootstrap / Artifact Fetch — Python script"]
  BOOT -->|"S3 🔒"| S4
  BOOT -->|"pre-converted fine-tuned GGUF checkpoint"| DEV
  EVAL["Evaluation — Eval Hub, lm-eval telecom-QA MCQ + RAGAS"]

  S4 -->|"datasets 🔒"| SDG["Synthetic Data Generation — SDG Hub (in-cluster Job, gpt-oss-120b teacher via vLLM; Workbench notebook for interactive iteration)"]
  SDG -->|"SDG outputs 🔒"| S4
  S4 -->|"synthetic dataset 🔒"| FT["Fine-tuning — OSFT on GPT OSS 20B, Training Hub / Kubeflow TrainJob"]
  FT -->|"checkpoint + GGUF 🔒"| S4
  FT -->|"lineage metadata"| REG["Model Registry — MLflow (Postgres backend + S4 artifacts)"]
  REG -.->|"registered model"| GPUSERV

  EVAL -.->|"composite >= 0.70 quality gate"| GPUSERV
  PLAY{{"Playground — RHOAI Gen AI Studio (optional, default off)"}} -.->|optional| GPUSERV

  SECRETS["Secrets & Connections — RHOAI Connections: HF token, S4 credentials, model endpoint URLs"]
  SECRETS -.->|"endpoint URLs 🔒"| BFF
  SECRETS -.->|"HF token 🔒"| SDG
  SECRETS -.->|"HF token 🔒"| FT
  SECRETS -.->|"S4 credentials 🔒"| ING

  subgraph legend ["Legend"]
    direction LR
    L_rect["Not a subchart"]
    L_hex{{"Ready subchart"}}
    L_sec["🔒 = Auth/secrets"]
  end
```

The runtime answer path is the left column: the user reaches the React chat UI through an OpenShift Route, the UI calls the FastAPI BFF, and the BFF forwards the query to the OGX RAG orchestrator, which retrieves passages from the PostgreSQL + pgvector vector store and augments the prompt sent to the generation backend. The generation backend is device-keyed, and every path used for real serving is vLLM behind a KServe InferenceService: the GPU path uses the standard vLLM ServingRuntime, the CPU path (the chart default) a vLLM CPU ServingRuntime. A development flag (`SERVING_DEVICE=cpu-dev`) keeps the self-serve llama.cpp stack for quick local iteration without the serving operators. The S4 object store holds the demo corpus, which a seed job parses (Docling), chunks, embeds, and registers into the vector store at install time. The right side shows the build-time pipeline (synthetic data generation, OSFT fine-tuning, MLflow model registry, and the evaluation quality gate) that produces a candidate model. A GPU deployment can load a promoted checkpoint from S4 after the candidate passes evaluation.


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
- No cluster-admin access required — the chart creates all of its RBAC (including the namespace-scoped MLflow role binding) inside the release namespace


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

This builds the five application images (`noka-bff`, `noka-ui`, `noka-bootstrap`, `noka-llama-server`, `noka-evals`) and pushes them to your registry. If you enable the fine-tuning path (`osft.enabled`), also build and push its trainer image: `make containers-build-osft containers-push-osft` (same `IMAGE_TAG`).

3. Deploy to your OpenShift cluster:

```bash
make deploy SERVING_DEVICE=gpu NAMESPACE=<your-namespace>
```

The target runs `helm upgrade --install`, creates the namespace if needed, pulls subchart dependencies, and waits for post-install jobs (the first install downloads model weights and seeds the corpus, so allow up to 30 minutes on the GPU path). If you built and pushed your own images in step 2, use the same registry and tag when deploying:

```bash
make deploy SERVING_DEVICE=gpu NAMESPACE=<your-namespace> \
  IMAGE_REGISTRY="$IMAGE_REGISTRY" IMAGE_TAG="$IMAGE_TAG"
```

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

Chat input/output moderation (NeMo Guardrails, deployed by the TrustyAI operator) is disabled by default: enabling it requires a TrustyAI operator build that ships the `NemoGuardrails` CR and `trustyai: Managed` on the DataScienceCluster (see the `guardrails` section of `chart/values.yaml`). Enable it with:

```bash
make deploy HELM_SET="--set guardrails.enabled=true"
```

This enablement is one-shot: nothing persists the flag, so the next plain `make deploy` re-disables guardrails. To keep it on across deploys, set `HELM_SET` in your gitignored `.env` (same format as `.env.example`).

On the OGX side, flipping `guardrails.enabled` only rewrites the `ogx-run-config` ConfigMap (the moderation endpoint OGX calls); the guardrails stack itself is created/removed outright by Helm when the flag flips, and the BFF rolls on its `noka.io/helm-revision` annotation. The ogx-ai subchart carries no rollout annotation of its own, so `make deploy` additionally passes a sha256 checksum of that ConfigMap — plus the `ogx-ai-env` Secret, whose `envFrom`-consumed data does not otherwise change the pod template — as the `noka.io/ogx-run-config-checksum` pod annotation (`scripts/ogx-run-config-checksum.sh`): the OGX pods roll when the config content changes and stay put otherwise. If you upgrade with bare `helm upgrade` instead of `make deploy`, the checksum is not injected: restart OGX manually after any run-config change (`oc rollout restart deployment/ogx-ai -n <namespace>`), otherwise chat streams unmoderated while the health endpoints stay green.

### Validating the deployment

1. Run the post-install smoke test:

   ```bash
   make verify-deploy NAMESPACE=<your-namespace>
   ```

   This checks the Helm release status, the UI and OGX routes, the BFF `/health` and `/ready` endpoints, the OGX `/v1/health` endpoint, sends a chat request end-to-end, and runs the included Helm test (`noka-test-model-access`, which verifies the served model is reachable and registered).

   During startup, the BFF `/ready` endpoint reports whether dependencies are configured. Open the **Services** tab for live dependency status while the predictor loads and the corpus seed job runs.

2. Open the application:

   The `verify-deploy` output prints the UI route host. Open `https://<ui-route-host>/` in a browser and ask an operational question, for example:

   > A cell site reports SITE_DOWN with three correlated alarms in five minutes. What is the triage procedure?

   The assistant streams an answer grounded in the seeded runbooks. When OGX returns file citation annotations, the UI displays the source documents below the reply.

3. Expected `verify-deploy` output (abridged):

   ```
   UI: OK (<ui-route-host>)
   {"status":"ok","service":"noka-bff", ...}
   {"status":"OK"}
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

2. Helm keeps the model cache. Uninstall can delete the Helm-managed `s4-data` and `ogx-ai-data` claims. Back up any application data you need before uninstalling. Deleting the project also removes its remaining claims and other namespaced resources.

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

GPT-OSS 20B (MXFP4, ~13 GB weights). On the GPU path it is served by vLLM 0.11.x behind a KServe `InferenceService` (rawDeployment mode, 32768-token context) and on the CPU path (the chart default) by the vLLM CPU ServingRuntime behind the same KServe `InferenceService` (8192-token context) — both downloaded once to a persistent 30 Gi `model-cache` PVC. The dev flag (`cpu-dev`) instead serves the pre-converted GGUF checkpoint with llama.cpp's `llama-server` in a 16 Gi pod. The model id is registered in the OGX orchestrator as `noka-llm/openai/gpt-oss-20b` and in the platform MLflow registry with its S3 artifact source.

**cpu-dev-path model source.** The GGUF is resolved through the platform MLflow model registry (registered model `gpt-oss-20b-gguf`, `serving.cpu.modelRegistry.modelName`): the bootstrap job looks up the highest registered version, takes its `s3://` source, and fetches the object onto the shared models volume — skipping the download entirely when the local file already matches (ETag check). On a fresh cluster with an empty registry, the first deploy self-stages once: the job downloads the GGUF from `serving.cpu.modelUrl`, uploads it to S4, and registers the version, so every later deploy resolves it from the registry. Set `serving.cpu.modelRegistry.enabled=false` for the plain S4/`modelUrl` path (the Kind CI overlay does — it has no platform MLflow).

**Serving a different model.** `make deploy MODEL_URL=https://.../other.gguf` (or `MODEL_URL` in `.env`) switches the served GGUF: the shared-volume path, the S4 key, and the MLflow registry name all derive from the URL's filename, so the new model stages and registers under its own name (`other`) instead of mixing versions into the default `gpt-oss-20b-gguf` entry. `MODEL_NAME` overrides the derived registry name.

**Continuous refresh.** Re-training on new corpus documents is incremental, not from-scratch: `packages/bootstrap` resolves the previous eval-gated checkpoint (`checkpoint_sync.resolve_training_base`) and passes it to the OSFT run as `--resume-from-checkpoint` — the trainer downloads it from S4 itself (marker-gated), so there is no manual staging step, and the chart exposes the same knob as `osft.resumeFromCheckpoint` — and the promoted version records the chain (`CheckpointLineage.parent_checkpoint` lineage tag in the platform MLflow, via `promote-checkpoint --parent-checkpoint`). New model versions are meant to reach the GPU serving layer through a canary ramp (`canary.canary_rollout_plan`, `canaryTrafficPercent` 10/25/50/100) rather than a hard cutover; the KServe Serverless-mode prerequisite for live traffic splitting is recorded in that module as remaining work.

### Deploy with `make up`

Copy `.env.example` to `.env`. For CPU development set `SERVING_DEVICE=cpu-dev`.
For GPU serving set `SERVING_DEVICE=gpu` and `SERVING_CHECKPOINT_URI` to a
vetted promoted checkpoint. Run the capability checks, then deploy:

```bash
make preflight
make up
```

The command prints the chatbot URL after seeding and chat verification.
Cluster credentials go through Kubernetes Secrets. GPU training and automatic
activation require a W-03-compatible pipeline with run-scoped promotion
receipts.

### Fine-tuning pipeline (Data Science Pipelines)

`make pipelines-compile` resolves the same `.env` values as `make up`
and writes `artifacts/pipeline-manifest.yaml` for inspection. To refresh
the committed default-profile artifact, run
`make pipelines-compile PIPELINE_COMPILE_DEFAULTS=1`.

For a standalone pipeline deployment, set `SERVING_DEVICE=gpu` in `.env`,
then explicitly compile into the local chart before deploying:

```bash
make pipelines-compile PIPELINE_OUTPUT=chart/files/pipeline-manifest.yaml
make deploy SERVING_DEVICE=gpu \
  HELM_SET="--set pipelines.enabled=true --set osft.enabled=true --set osft.trainJob.enabled=false"
make pipeline-run PIPELINE_PARAMS="--param epochs=5"
```

This path requires the Data Science Pipelines operator and installs the
DSPA, Pipeline, PipelineVersion and run-pod RBAC.

The TrainJob uses Kubeflow Trainer v2 to launch Red Hat Training Hub across GPUs. Set `osft.numNodes`, `osft.resources`, and `osft.tolerations` for your cluster. The sequence length and per-GPU token budget both default to 1024. See the [trainer guide](packages/osft-trainer/README.md) for the estimated GPT-OSS 20B memory budget and configuration.

#### Run one development epoch

With the updated bootstrap image and pipeline version deployed, select an existing SDG JSONL key in the configured S4 bucket:

```bash
make pipeline-run PIPELINE_PARAMS="--param epochs=1 --param dataset-s3-key=sdg/sdg_output.jsonl"
```

The CPU dataset step validates the rows and logs the source URI and SHA-256 snapshot URI before the trainer is created. Development runs produce a run-scoped raw checkpoint and skip evaluation and promotion. Leave `dataset_s3_key` empty to run the full pipeline.

The per-run hyperparameters (epochs, effective batch size, learning rate, unfreeze ratio) are pipeline parameters; everything about the model and stack is baked at compile time. Each run stands up its own serving path for the **tuned** checkpoint — a KServe InferenceService, a bridge Service (`noka-tuned-llm`, exposed to OGX as the inert `noka-llm-tuned` provider), and a per-run eval BFF — so the composite gate scores the candidate, not the deployed base model. The gate decides in-pipeline: a passing run stages the checkpoint to the gated `models/` prefix and registers it in MLflow; a failing run (or one killed mid-flight — the endpoints are an exit handler) leaves the serving layer untouched. The static chart TrainJob remains as the manual path when pipelines are disabled.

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
| `MODEL_TIMEOUT_SECONDS` | BFF | Timeout for model calls (default 60) |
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
- For gated models, put `HF_TOKEN` in the gitignored `.env`. `make deploy` applies the `hf-token` Kubernetes Secret through stdin. Serving, ingestion, and OSFT workloads read the token from a Secret reference.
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
