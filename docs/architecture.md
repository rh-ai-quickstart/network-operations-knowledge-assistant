# Architecture

The Network Operations Knowledge Assistant uses a 3-layer architecture on **Red Hat OpenShift AI** — a shared **Data Layer**, an optional **Fine-Tuning Layer**, and an **Inference Layer** — so documents are parsed once and consumed by both retrieval and model tuning.

For the Mermaid text diagram source, see [docs/images/architecture-diagram.mmd](images/architecture-diagram.mmd).

![Network Operations Knowledge Assistant — 3-Layer Architecture on OpenShift AI](images/noka-architecture-overview.jpg)

## 3-Layer Overview

### 1. Data Layer (Shared Ingestion & Storage)

Documents enter from three sources and land in S4 object storage (`noka-artifacts` bucket by default):

| Source | S4 Prefix | How it is ingested |
|--------|-----------|--------------------|
| Synthetic operator runbooks (10 built-in runbooks across 5 domains) | `corpus/<domain>/` | Uploaded by `python -m bootstrap upload-corpus` (baked into `noka-bootstrap`) |
| Optional GSMA telecom-standards subsets (3GPP, ETSI, O-RAN, ITU, Telco-Common-Corpus) | `corpus/<source>/` | Fetched when `corpus.gsma.enabled=true` via `python -m bootstrap fetch-gsma` |
| Proprietary operator documents (`.md`, `.pdf`, `.docx`, `.html`, `.pptx`) | `documents/<domain>/` | Uploaded via `python -m bootstrap upload-documents <dir>` or any S3 client |

The idempotent seed job (`python -m bootstrap seed-corpus`) runs a single **Docling** parse over all ingested objects and produces two outputs:

- **Structured dataset for fine-tuning** (`HierarchicalChunker` → `sdg/ft_dataset.jsonl` in S4): preserves section headings, outlines, and domain labels (`document`, `document_outline`, `domain`) for SDG Hub.
- **Embeddings for RAG retrieval** (`HybridChunker` → OGX vector store backed by **PostgreSQL + pgvector**): embedded with the configured GSMA OTel embedding model (`farbodtavakkoli/OTel-Embedding-109M`, 768-dim inline on CPU by default; optionally `embedding.provider=vllm` for GPU pooling).

See [corpus/README.md](../corpus/README.md) for the full runbook inventory and ingestion details.

### 2. Fine-Tuning Layer (Optional GPU Pipeline)

Orchestrated on **OpenShift AI Data Science Pipelines (KFP v2)** as two compiled, independently runnable pipelines (see [docs/fine-tuning-pipeline.md](fine-tuning-pipeline.md)):

1. **Synthetic Data Generation (`SDG Hub`):** Runs the four knowledge-tuning flows (Extractive Summary, Detailed Summary, Key Facts, Document Based) against a vLLM teacher (`openai/gpt-oss-120b` by default) or reuses a validated dataset (`DATASET_S3_KEY`).
2. **Orthogonal Subspace Fine-Tuning (`Red Hat Training Hub` + `Kubeflow Trainer v2`):** Fine-tunes `openai/gpt-oss-20b` via FSDP2 distributed `TrainJob` pods, injecting domain knowledge into attention projections while preserving general capabilities. Outputs a verified candidate checkpoint to S4 (`checkpoints/...`).
3. **Evaluation & Promotion Gate (`Eval Hub` + `MLflow`):** `noka-candidate-gate` submits the tenant-scoped `telecom-qa` benchmark through Eval Hub in either `report` (demo) or `enforce` (three-way comparison: pinned base vs. OSFT vs. OSFT + isolated RAG) mode. Passing candidates are staged to `models/openai/gpt-oss-20b/osft/<checkpoint>` in S4 and registered in the platform **MLflow Model Registry** with lineage tags.

### 3. Inference Layer (Runtime RAG Answer Path)

![Runtime RAG Answer Path — Grounded Incident Response](images/noka-rag-flow.jpg)

```text
User Browser
  → OpenShift Route (edge TLS)
  → Chat UI (noka-ui, React 19 + PatternFly + nginx proxy)
  → [Optional oauth-proxy sidecar when auth.enabled=true]
  → Chatbot BFF (noka-bff, FastAPI — /api/chat SSE, /api/sessions, /api/status, /ready)
  → [Optional NeMo Guardrails — fail-closed input safety & topic checks; BFF buffers output & citations for in-process PII redaction]
  → OGX (odh-ogx-core, /v1/responses with file_search)
      ├── PostgreSQL + pgvector (semantic retrieval)
      └── Served LLM (GPT-OSS 20B)
            ├── GPU path: vLLM + KServe InferenceService (RawDeployment, 32768 ctx)
            ├── CPU path (chart default): vLLM CPU ServingRuntime + KServe (8192 ctx)
            └── CPU dev flag: llama.cpp (noka-llama-server, GGUF)
```

No external AI API is called anywhere in the answer path; the served model and internal services use cluster-local Services with no external Routes.

## Knowledge Domains

The bundled synthetic runbooks and optional GSMA subsets cover five telecom NOC domains:

| Domain | Bundled Runbooks | GSMA / Standards Alignment |
|--------|------------------|----------------------------|
| Alarm Triage & Incident Response | `RB-ALM-001` (cell site outage triage), `RB-ALM-002` (transport link degradation) | 3GPP TS 32.111 Fault Management |
| IP/Transport Troubleshooting | `RB-IP-TRAN-001` (BGP flap recovery), `RB-IP-TRAN-002` (MPLS LSP congestion) | ETSI NFV MANO, Telco-Common-Corpus |
| RAN Operations | `RB-RAN-001` (gNB high PRB utilization), `RB-RAN-002` (O-RU firmware mismatch) | O-RAN specifications |
| Core Network (5GC/EPC) | `RB-CORE-001` (AMF registration storm), `RB-CORE-002` (MME SCTP flapping) | 3GPP TS 23.501 / TS 32.111-6, ITU |
| Escalation & Vendor Coordination | `RB-ESC-001` (BTS failure escalation criteria), `RB-ESC-002` (vendor TAC engagement) | Operator NOC escalation templates |

## Components

| Component | Image / Chart | Role |
|-----------|---------------|------|
| Chat UI | `noka-ui` (React 19 + TypeScript + Vite + PatternFly) | Chat interface, SSE streaming, inline `file_citation` cards, live **Services** status tab |
| Chatbot BFF | `noka-bff` (FastAPI) | `/api/chat` proxy, session storage (per-user when OAuth is enabled), input guardrails orchestration, in-process output/citation PII redaction, graceful degradation |
| Moderation (optional) | `noka-guardrails` (NeMo Guardrails) | Fail-closed input safety and topic checks (`guardrails.enabled`); chat output and citations are buffered and redacted in-process by `noka-bff` |
| RAG Orchestration | `odh-ogx-core` (`ogx-ai` subchart) | OpenAI Responses API (`/v1/responses`) with `file_search`, embedding provider, pgvector binding |
| Vector Store | `pgvector` subchart (PostgreSQL 17 + pgvector) | Stores chunk content, embeddings, and metadata |
| Object Storage | `aws-compatible-storage` subchart (S4) | S3-compatible store for corpus, SDG datasets, raw and promoted checkpoints |
| Model Serving (GPU & CPU) | `llm-service` subchart (vLLM + KServe) | Serves `openai/gpt-oss-20b` (GPU base on `vllm/vllm-openai:v0.11.1`, promoted GPU checkpoints on `vllm/vllm-openai:v0.35.0`, CPU base on `registry.redhat.io/rhaii/vllm-cpu-rhel9:3.4.0`) |
| Model Serving (CPU dev) | `noka-llama-server` (llama.cpp) | Self-serve GGUF server for `SERVING_DEVICE=cpu-dev` and local `podman-compose` |
| Bootstrap & Seed Jobs | `noka-bootstrap` | Idempotent Helm-hook / CLI jobs: artifact fetch, corpus upload, GSMA fetch, Docling seed, model sync, checkpoint promotion |
| Fine-Tuning Trainer | `noka-osft-trainer` | Distributed OSFT trainer using Red Hat Training Hub + Kubeflow Trainer v2 |
| Evaluation Suite | `noka-evals` | Eval Hub `telecom-qa` adapter, lm-eval MCQ, RAGAS, and LLM-as-judge suites |
| Pipeline Orchestration | Data Science Pipelines (DSPA) | Compiled KFP v2 pipelines (`noka-fine-tuning` + `noka-candidate-gate`) |

## Serving Paths & Model Resolution

All real serving paths use **vLLM + KServe** on OpenShift AI (`RawDeployment` mode is the chart default for `llm-service`; `make up` on GPU defaults `KSERVE_DEPLOYMENT_MODE` to `Standard` for promoted and pipeline evaluation predictors):

- **GPU path (`SERVING_DEVICE=gpu`, `chart/values-gpu.yaml`):** Full-fidelity serving of `openai/gpt-oss-20b` (MXFP4, ~13 GB weights) with a `32768`-token context window and greedy decoding pinned (`--override-generation-config '{"temperature": 0}'`). When a promoted checkpoint URI is pinned (`SERVING_CHECKPOINT_URI`), the chart's promoted `InferenceService` (`gpt-oss-20b-tuned`, running `vllm/vllm-openai:v0.35.0`) takes over the same `gpt-oss-20b-vllm` Service address.
- **CPU path (`SERVING_DEVICE=cpu`, chart default):** Operator-managed vLLM CPU ServingRuntime (`registry.redhat.io/rhaii/vllm-cpu-rhel9:3.4.0`) behind KServe (`8192`-token context) backed by the persistent `60Gi` `model-cache` PVC.
- **CPU dev flag (`SERVING_DEVICE=cpu-dev`, `chart/values-dev.yaml`):** Self-serve `llama-server` serving a GGUF checkpoint for clusters without OpenShift AI serving operators and for local `podman-compose` development. `make deploy SERVING_DEVICE=cpu-dev` serves `openai/gpt-oss-20b` (resolving `gpt-oss-20b-gguf` from MLflow when enabled, self-staging from `MODEL_URL` on first deploy); `make up` with `SERVING_DEVICE=cpu-dev` and no model override defaults to the lightweight `Qwen/Qwen2.5-0.5B-Instruct` demo GGUF.

## Architectural Decisions vs. Early Design Docs

The implementation reconciles earlier pipeline design proposals with OpenShift AI platform guidance:

- **Custom UI + BFF instead of Gen AI Studio Playground:** Provides a self-contained NOC chat experience with inline citation anchoring, Services health view, fail-closed NeMo Guardrails buffering, and optional per-user OAuth session isolation.
- **S4 (`aws-compatible-storage`) instead of MinIO:** Uses the standard `ai-architecture-charts` S4 subchart with `helm.sh/resource-policy: keep` on the `60Gi` `s4-data` PVC.
- **Platform MLflow Model Registry instead of standalone RHOAI Model Registry:** Avoids running a separate registry database while recording full checkpoint lineage (`CheckpointLineage.parent_checkpoint`) alongside Eval Hub metrics.
- **RawDeployment checkpoint pinning instead of KServe Serverless canary:** KServe `RawDeployment` mode is used across GPU and CPU paths; activating a new checkpoint updates `SERVING_CHECKPOINT_URI` and restarts the predictor (`packages/bootstrap/src/bootstrap/canary.py` remains an unwired prototype).
- **Inline CPU embeddings by default:** `farbodtavakkoli/OTel-Embedding-109M` runs inline inside OGX on CPU with zero GPU overhead, while `embedding.provider=vllm` remains available for larger GPU-served GSMA OTel embedding models.
