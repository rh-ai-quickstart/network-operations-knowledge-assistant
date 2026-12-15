# Local Development

You can run the full assistant locally with `podman-compose` (no OpenShift cluster required) or iterate on individual Python/TypeScript packages directly from your workstation.

## Prerequisites

- Python 3.12+ and [`uv`](https://docs.astral.sh/uv/)
- Node.js + [`pnpm`](https://pnpm.io/) (for `packages/ui`)
- `podman` + `podman-compose` (or `docker` + `docker-compose`, via `CONTAINER_TOOL=docker`). Note: `make dev-compose` invokes `$(CONTAINER_TOOL)-compose` (`podman-compose` / `docker-compose`), whereas `make up` / `make preflight` with `SERVING_DEVICE=compose` invokes `<tool> compose` (`podman compose` / `docker compose`).
- `make`

Install workspace dependencies:

```bash
make setup
cp .env.example .env
```

## Option 1: Full Local Stack (`podman-compose`)

[`compose.yml`](../compose.yml) mirrors the cluster CPU architecture locally: PostgreSQL + pgvector, S4 object storage, OGX (`compose/ogx-config.yaml`), NeMo Guardrails, `llama-server`, FastAPI BFF, and the React UI (served at `http://localhost:8080`).

### Via `make up`

Set `SERVING_DEVICE=compose` in `.env` and run:

```bash
make preflight
make up
```

### Manually with `podman-compose`

```bash
# 1. Start long-running services
make dev-compose
# (or: podman-compose up --build)

# 2. Upload the demo runbooks to local S4
podman-compose run --rm bootstrap

# 3. Parse, chunk, and embed the corpus into OGX / pgvector
podman-compose run --rm seed
```

Open `http://localhost:8080` in your browser.

> **Swapping the local GGUF model:** Set `NOKA_MODEL_ID` and `NOKA_MODEL_PATH` together in `.env` (and `EVAL_MODEL_NAME` if running local evals). Updating `NOKA_MODEL_ID` alone causes OGX to register the new ID while `llama-server` still serves the old GGUF file.

## Option 2: Direct BFF & UI Dev Servers

When an OGX instance is already reachable (default `http://localhost:8321`), run the API and UI with hot reload:

```bash
# Terminal 1: FastAPI BFF on http://localhost:8000
make dev-api

# Terminal 2: Vite UI dev server on http://localhost:5173
VITE_API_BASE_URL=http://localhost:8000 make dev-ui

# Or run both together:
VITE_API_BASE_URL=http://localhost:8000 make dev
```

`make dev-api` exports the BFF variables (`OGX_*`, `MODEL_TIMEOUT_SECONDS`, `CORS_ORIGINS`) from `.env` into the process environment. `make dev-ui` runs Vite inside `packages/ui/` without loading root `.env`, so pass `VITE_API_BASE_URL=http://localhost:8000` on the command line (or export `.env` via `set -a && source .env && set +a`, or place it in `packages/ui/.env.local`).

## Working with the Corpus Locally

With `S4_*` variables (and `OGX_BASE_URL` for `seed-corpus`) configured in `.env` and reachable from your host (for example via `oc port-forward`; note that `compose.yml` does not publish S4 port `7480` or OGX port `8321` to `localhost`, so for local compose use `podman-compose run --rm bootstrap` / `seed` instead), pass `--env-file .env` to `uv run`:

```bash
# Upload the 10 bundled synthetic runbooks to S4 (corpus/ prefix)
uv run --env-file .env --package noka-bootstrap python -m bootstrap upload-corpus

# Upload your own proprietary runbooks/manuals (.md, .pdf, .docx, .html, .pptx)
uv run --env-file .env --package noka-bootstrap python -m bootstrap upload-documents path/to/my-docs

# Optional: fetch GSMA telecom standards subsets from HuggingFace
uv run --env-file .env --package noka-bootstrap python -m bootstrap fetch-gsma

# Parse with Docling, embed into OGX/pgvector, and write sdg/ft_dataset.jsonl to S4
uv run --env-file .env --package noka-bootstrap python -m bootstrap seed-corpus
```

See [corpus/README.md](../corpus/README.md) for directory conventions and domain mapping.

## Running Tests & Quality Checks

```bash
# Full workspace lint, typecheck, and unit tests
make lint
make typecheck
make test

# Helm chart validation (lint, template across all overlays, guard checks)
make helm-lint
make helm-template
make helm-guard-render
make helm-env-wiring-guard
make bff-env-wiring-guard
```

Package-specific test commands:

- **UI:** `pnpm --filter noka-ui lint && pnpm --filter noka-ui typecheck && pnpm --filter noka-ui test` (see [`packages/ui/README.md`](../packages/ui/README.md))
- **Pipeline:** `cd packages/pipeline && uv run pytest`
- **OSFT Trainer:** `uv run --python 3.12 --package noka-osft-trainer pytest packages/osft-trainer/tests`
- **Evals:** `cd packages/evals && uv run --group evalhub pytest`
