# Network Operations Knowledge Assistant

Give telecom NOC engineers grounded, source-cited answers from their runbooks with an on-cluster RAG assistant on OpenShift AI.

## Table of Contents

- [Overview](#overview)
- [Detailed description](#detailed-description)
  - [Architecture diagrams](#architecture-diagrams)
- [Evaluation results](#evaluation-results)
- [Requirements](#requirements)
  - [Minimum hardware requirements](#minimum-hardware-requirements)
  - [Minimum software requirements](#minimum-software-requirements)
  - [Required user permissions](#required-user-permissions)
- [Deploy](#deploy)
  - [Prerequisites](#prerequisites)
  - [Installation](#installation)
  - [Essential configuration](#essential-configuration)
  - [Validating the deployment](#validating-the-deployment)
  - [Delete](#delete)
- [Documentation](#documentation)
- [Repository structure](#repository-structure)
- [References](#references)
- [Tags](#tags)

## Overview

Network Operations Centers (NOCs) at mobile operators maintain hundreds of internal runbooks, vendor manuals, and incident playbooks. Searching through them during an outage is slow, and a generic LLM lacks operator-specific topology, alarm codes, and escalation procedures.

This quickstart deploys a domain-specific chat assistant on **Red Hat OpenShift AI** that answers telecom operational questions grounded in the operator's own documents, complete with inline source citations. No external AI API is called anywhere in the answer path.

## Detailed description

The assistant is built on a 3-layer open-source architecture:

1. **Shared Data Layer:** **Docling** parses bundled telecom runbooks (and optional GSMA standards subsets or proprietary operator documents) once from **S4** object storage, producing both token-aware embeddings in **PostgreSQL + pgvector** and structured sections for fine-tuning.
2. **Optional Fine-Tuning Layer:** Two **Data Science Pipelines (KFP v2)** pipelines generate synthetic Q&A data with **SDG Hub**, fine-tune **GPT-OSS 20B** using **Orthogonal Subspace Fine-Tuning (OSFT)** via **Red Hat Training Hub** and **Kubeflow Trainer v2**, evaluate candidates through **Eval Hub**, and promote passing checkpoints to S4 and the platform **MLflow Model Registry**.
3. **Inference Layer:** A **React 19** chat UI (`noka-ui`) and **FastAPI** BFF (`noka-bff`) stream grounded replies from **OGX** (`/v1/responses` with `file_search`) backed by **pgvector** and on-cluster **vLLM + KServe** serving of **GPT-OSS 20B**, with optional **NeMo Guardrails** moderation and **OpenShift OAuth** per-user chat history.

Deployment supports **GPU** (`SERVING_DEVICE=gpu`, verified primary path) and **CPU** (`SERVING_DEVICE=cpu`, chart default) via vLLM + KServe, plus a self-serve `llama.cpp` dev path (`SERVING_DEVICE=cpu-dev` and local `compose`).

### Architecture diagrams

![Network Operations Knowledge Assistant — 3-Layer Architecture on OpenShift AI](docs/images/noka-architecture-overview.jpg)

![Runtime RAG Answer Path — Grounded Incident Response](docs/images/noka-rag-flow.jpg)

![Split KFP Fine-Tuning and Eval Hub Candidate Gate](docs/images/noka-finetune-pipeline.jpg)

> Looking for the text diagram source? See [docs/images/architecture-diagram.mmd](docs/images/architecture-diagram.mmd). For full pipeline configuration and hardware sizing, see [docs/fine-tuning-pipeline.md](docs/fine-tuning-pipeline.md).

## Evaluation results

A paired LLM-as-judge comparison against the stock base model, both served behind the same RAG stack, measured a **40% relative correctness gain** after fine-tuning on SDG-generated synthetic data: fully-correct answers rose from **5/12 (0.417)** to **7/12 (0.583)** of the matched NOC question set, cutting the share of answers with missing or unsupported content from 58% to 42%. Off-topic refusal and availability held at 1.0.

| Metric | Base GPT-OSS 20B | OSFT fine-tuned |
|--------|------------------|-----------------|
| Correctness (paired NOC questions) | 5/12 (0.417) | 7/12 (0.583) |
| Off-topic refusal | 1.00 | 1.00 |
| Contrast (over-refusal canary) | 0.375 | 0.25 (within judge variance) |
| Availability | 1.00 | 1.00 |

An independent judge model grades every answer on two axes — **coverage** (all required runbook facts present) and **groundedness** (every claim supported by cited runbook quotes, retrieved chunks, or the reference answer) — with off-topic, over-refusal, and knowledge-gap canaries guarding refusal behavior. For the full methodology, fixture design, and caveats, see [docs/fine-tuning-pipeline.md](docs/fine-tuning-pipeline.md#evaluation-results-measured-hallucination-reduction).

## Requirements

### Minimum hardware requirements

| Workload | CPU (req / lim) | Memory (req / lim) | GPU | Persistent Storage |
|----------|-----------------|--------------------|-----|--------------------|
| **Application stack** (UI, BFF, OGX, pgvector, S4) | ~1 / 5.5 vCPU | ~3 / 9 GiB | None | ~67 GiB (S4 `60Gi`, pgvector `5Gi`, OGX `2Gi`) |
| **LLM — GPU path** (`SERVING_DEVICE=gpu`, verified) | 4 / 8 vCPU | 8 / 16 GiB | 1× NVIDIA GPU (L40S, A10G, or A100 80GB) | `60Gi` model-cache PVC + `10Gi` scratch |
| **LLM — CPU path** (`SERVING_DEVICE=cpu`, chart default) | 4 / 8 vCPU | 12 / 24 GiB | None | `60Gi` model-cache PVC + `10Gi` scratch |
| **LLM — CPU dev flag** (`SERVING_DEVICE=cpu-dev`, llama.cpp) | 1 / 4 vCPU | 12 / 16 GiB | None | `25Gi` shared GGUF volume |
| **OSFT fine-tuning** (`RUN_FINETUNE_PIPELINE=true`) | 7 / 8 vCPU per pod | 52 / 56 GiB per pod (80 GiB on A100) | ≥3 GPU workers (verified 5× L40S 48GB; chart default 8× 48GB or 4× A100 80GB) | `60Gi` emptyDir scratch per pod |
| **In-cluster SDG teacher** *(optional, `TEACHER_MODE=in-cluster`)* | 8 / 16 vCPU *(default)* | 32 / 64 GiB *(default)* | Multi-GPU node(s) sized for `gpt-oss-120b` (scale `sdg.teacher` TP & GPUs beyond 2× L40S; external teacher recommended) | `70Gi` teacher model-cache PVC + `4Gi` `/dev/shm` |

> **Note:** The `cpu-dev` llama.cpp path is for quick iteration on clusters without OpenShift AI serving operators (and local `podman-compose`); it is never used for real serving. See [docs/fine-tuning-pipeline.md](docs/fine-tuning-pipeline.md) for OSFT multi-GPU sizing and `OSFT_NUM_NODES`.

### Minimum software requirements

- Red Hat OpenShift 4.x with **Red Hat OpenShift AI** installed (verified on RHOAI 3.5+ components)
- OpenShift AI Model Serving (**KServe**) with the **vLLM ServingRuntime** (required for both GPU and CPU serving paths)
- OpenShift AI platform **MLflow** (operator-managed, used for model registry and eval tracking)
- For optional fine-tuning: **Data Science Pipelines**, **Kubeflow Trainer v2**, and **Eval Hub** (TrustyAI operator)
- Client tools: `oc` CLI (4.x), `helm` 3.x, `uv` (Python 3.12), `make`, and `podman` (or `docker`) if building images or running locally

### Required user permissions

A regular OpenShift user with permission to create a project (namespace), deploy via Helm, and schedule GPU workloads (on the GPU path) can deploy the base stack without `cluster-admin`.

> **Caveat:** Optional MLflow and Data Science Pipelines RoleBindings reference cluster-scoped `ClusterRole`s. `make up` defaults to `MLFLOW_CREATE_RBAC=true` (creating both bindings out of the box) — on restricted clusters, have an administrator pre-provision that RBAC out-of-band and set `MLFLOW_CREATE_RBAC=false` in `.env`. Enabling OpenShift OAuth (`AUTH_ENABLED=true`, the default) also requires a pre-provisioned cluster-scoped `OAuthClient` and Secret (or set `AUTH_ENABLED=false` for anonymous single-user demos).

## Deploy

### Prerequisites

- Logged in to an OpenShift cluster with `oc` and `helm` 3.x installed
- Optional container registry (for example, Quay) if building custom images instead of using `quay.io/rh-ai-quickstart`
- Optional `HF_TOKEN` only for gated models or `GSMA/ot-lite` eval pulls (`openai/gpt-oss-20b` and `OTel-Embedding-109M` are ungated)

### Installation

All cluster operations go through `Makefile` targets wrapping the Helm chart in `chart/`.

1. **Clone and configure `.env`:**

   ```bash
   git clone https://github.com/rh-ai-quickstart/network-operations-knowledge-assistant.git
   cd network-operations-knowledge-assistant

   cp .env.example .env
   ```

   Edit `.env` to adjust settings as needed (`NAMESPACE`, `SERVING_DEVICE=gpu|cpu|cpu-dev|compose`, `AUTH_ENABLED`, `HELM_EXTRA_ARGS`, and optional `IMAGE_REGISTRY`). By default, `SERVING_DEVICE=gpu` serves the base `openai/gpt-oss-20b` model out of the box on any available NVIDIA GPU (`GPU_PROFILE=custom`); set `SERVING_CHECKPOINT_URI` to serve a promoted checkpoint or `RUN_FINETUNE_PIPELINE=true` to run the fine-tuning pipeline.

2. **(Optional) Build and push custom images:**

   Skip this step to use the pre-built images in `quay.io/rh-ai-quickstart`.

   ```bash
   export IMAGE_TAG=0.1.0
   make containers-build IMAGE_REGISTRY="$IMAGE_REGISTRY" IMAGE_TAG="$IMAGE_TAG"
   make push-images IMAGE_REGISTRY="$IMAGE_REGISTRY" IMAGE_TAG="$IMAGE_TAG"
   ```

3. **Preflight and deploy:**

   ```bash
   make preflight
   make up
   ```

   `make preflight` validates your `.env` profile and cluster capabilities. `make up` reconciles the Helm release, waits for verified serving, seeds and verifies the corpus, and prints the chatbot URL. Allow up to 30 minutes on a fresh install while model weights download and the corpus seeds.

> **Custom Helm overrides:** All standard settings live in `.env`. To pass additional Helm flags (`--set`, `-f`, etc.) to `make up`, set `HELM_EXTRA_ARGS` in `.env` or pass `make up HELM_EXTRA_ARGS="--set ..."`. `make deploy` is an alias for `make up`. See [docs/deployment-and-configuration.md](docs/deployment-and-configuration.md) for details.

### Essential configuration

- **Serving paths:** Set `SERVING_DEVICE` in `.env` to `gpu` (default — vLLM GPU + KServe, 32k context, serves base model out of the box), `cpu` (vLLM CPU + KServe, 8k context), `cpu-dev` (llama.cpp dev flag), or `compose` (local `podman compose`).
- **Embeddings:** Defaults to inline CPU `farbodtavakkoli/OTel-Embedding-109M` (768-dim). Set `EMBEDDING_MODE=vllm-pooling-gpu` for larger GPU-served models (e.g., `OTel-Embedding-600M`, 1024-dim).
- **NeMo Guardrails:** Fail-closed **input** safety and topic moderation via `noka-guardrails`, paired with in-process buffered **output** and citation sensitive-data redaction (`[REDACTED]`) in `noka-bff`. Enabled by default across all cluster modes (`ENABLE_GUARDRAILS=true` in `.env`).
- **OpenShift OAuth:** Enabled by default (`AUTH_ENABLED=true`) to isolate chat history per cluster user behind `oauth-proxy`. Requires a pre-provisioned `OAuthClient` (`AUTH_CLIENT_ID=noka`) and Secret (`AUTH_SECRET_NAME=noka-oauth-proxy`); set `AUTH_ENABLED=false` in `.env` for anonymous single-user demos.
- **Fine-tuning, SDG teacher & Eval Hub:** Set `RUN_FINETUNE_PIPELINE=true` (with `SERVING_DEVICE=gpu`). `EVAL_HUB_CREATE=true` is the default when `EVAL_HUB_URL` is unset, automatically provisioning the project's EvalHub instance and registering `noka-evals`. For synthetic data generation, use an external OpenAI-compatible teacher (`TEACHER_MODE=external` + `TEACHER_API_URL`, recommended), reuse an existing dataset (`DATASET_S3_KEY`), or self-host a teacher in-cluster (`TEACHER_MODE=in-cluster`).

See [docs/deployment-and-configuration.md](docs/deployment-and-configuration.md) and [docs/fine-tuning-pipeline.md](docs/fine-tuning-pipeline.md) for all flags, environment variables, and security notes.

### Validating the deployment

`make up` validates serving and sends an end-to-end chat smoke test automatically. To run the standalone check against a running deployment:

```bash
make verify-deploy NAMESPACE=<your-namespace>
```

Open the printed UI URL (`https://<ui-route-host>/`) and try an operational question:

> A cell site reports SITE_DOWN with three correlated alarms in five minutes. What is the triage procedure?

The assistant streams a grounded answer with inline source citations below the reply. Open the **Services** tab in the UI to inspect live dependency health.

### Delete

```bash
make undeploy NAMESPACE=<your-namespace>
```

Helm retains the `s4-data` and `model-cache` PVCs (plus `sdg-teacher-cache` and `embedding-vllm-cache` when enabled, via `helm.sh/resource-policy: keep`) and Kubernetes retains the `pgvector` StatefulSet claim (`pg-data-pgvector-0`), so corpus artifacts, model caches, and promoted checkpoints survive reinstalls. Deleting the OpenShift project removes all remaining PVCs and resources.

## Documentation

| Guide | What it covers |
|-------|----------------|
| [docs/architecture.md](docs/architecture.md) | 3-layer architecture, knowledge domains, component inventory, serving paths, and design decisions |
| [docs/deployment-and-configuration.md](docs/deployment-and-configuration.md) | `make up` vs. `make deploy`, embeddings, NeMo Guardrails, OpenShift OAuth, env var reference, security notes |
| [docs/fine-tuning-pipeline.md](docs/fine-tuning-pipeline.md) | Split KFP pipelines (`noka-fine-tuning` + `noka-candidate-gate`), Eval Hub gating, OSFT GPU sizing, checkpoint serving |
| [docs/local-development.md](docs/local-development.md) | Local `podman-compose` stack, BFF/UI dev servers, local corpus seeding, lint/test commands |

Package-level READMEs: [corpus/README.md](corpus/README.md) · [packages/ui/README.md](packages/ui/README.md) · [packages/pipeline/README.md](packages/pipeline/README.md) · [packages/osft-trainer/README.md](packages/osft-trainer/README.md) · [packages/evals/README.md](packages/evals/README.md) · [notebooks/README.md](notebooks/README.md) · [serving/llama-server/README.md](serving/llama-server/README.md)

## Repository structure

```text
.
├── chart/                     # Umbrella Helm chart (sole cluster install entry point)
│   ├── values.yaml            # vLLM CPU + KServe defaults
│   ├── values-gpu.yaml        # GPU serving & OSFT overlay
│   ├── values-sdg.yaml        # In-cluster SDG teacher overlay
│   ├── values-auth.yaml       # OpenShift oauth-proxy overlay (AUTH_ENABLED=true)
│   ├── values-dev.yaml        # Dev flag (cpu-dev: self-serve llama.cpp)
│   ├── values-ci.yaml         # Kind E2E CI overlay
│   ├── files/                 # Compiled KFP pipeline manifests & guardrails rails config
│   └── templates/             # BFF/UI/OGX wiring, jobs, RBAC, promoted predictor, Helm test
├── packages/
│   ├── api/                   # Chatbot BFF (FastAPI) — /api/chat, sessions, guardrails, status
│   ├── ui/                    # Chat UI (React 19 + TypeScript + Vite + PatternFly)
│   ├── bootstrap/             # Artifact-fetch, corpus-seed, GSMA-fetch, model-sync, promotion
│   ├── common/                # Shared S4, MLflow, K8s, and evaluation policy helpers
│   ├── osft-trainer/          # In-cluster OSFT trainer (Kubeflow Trainer v2 + Training Hub)
│   ├── evals/                 # Eval Hub telecom-qa adapter, lm-eval MCQ, RAGAS, LLM-as-judge
│   └── pipeline/              # KFP train/gate pipelines and `noka_cli` (`make up` / `preflight`)
├── serving/
│   ├── guardrails/            # NeMo Guardrails server Containerfile
│   └── llama-server/          # Dev-flag llama.cpp server (Containerfile + entrypoint)
├── corpus/                    # Bundled synthetic telecom runbooks (10 runbooks, 5 domains)
├── notebooks/                 # Interactive SDG and OSFT workbench notebooks
├── compose/                   # Local podman-compose OGX config (paired with compose.yml)
├── scripts/                   # CI helpers (Kind E2E, nightly evals) and refusal/Helm scripts
├── docs/                      # Architecture, deployment, fine-tuning, and local dev guides + diagrams
├── Makefile                   # Cluster deploy, image build, pipeline, eval, and local dev targets
└── .env.example               # Documented environment variable template
```

## References

- [Red Hat OpenShift AI Documentation](https://docs.redhat.com/en/openshift-ai)
- [OpenAI GPT-OSS models](https://github.com/openai/gpt-oss)
- [vLLM Documentation](https://docs.vllm.ai)
- [KServe Documentation](https://kserve.github.io)
- [pgvector](https://github.com/pgvector/pgvector)
- [Docling](https://github.com/docling-project/docling)
- [MLflow](https://mlflow.org)
- [Red Hat Training Hub](https://github.com/Red-Hat-AI-Innovation-Team/training_hub)
- [SDG Hub](https://github.com/Red-Hat-AI-Innovation-Team/sdg_hub)
- [Eval Hub](https://github.com/eval-hub/eval-hub)

## Tags

**Title:** Network Operations Knowledge Assistant
**Description:** Give telecom NOC engineers grounded, source-cited answers from their runbooks with an on-cluster RAG assistant on OpenShift AI.
**Industry:** Telecommunications
**Product:** OpenShift AI
**Use case:** knowledge management, network operations
**Partner:** N/A
**Contributor org:** Red Hat
