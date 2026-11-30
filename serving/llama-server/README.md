# llama-server (model serving — development flag)

OpenAI-compatible model server for local development, built from
[llama.cpp](https://github.com/ggml-org/llama.cpp) with the `llama-server`
binary. This is the quickstart's dev-flag path (`SERVING_DEVICE=cpu-dev`,
`chart/values-dev.yaml`, and the local compose stack): every path used for
real serving is vLLM + KServe. The GGUF file (`gpt-oss-20b.gguf`) is
fetched by `python -m bootstrap fetch-artifacts` or downloaded at container
start when `MODEL_URL` is set.

## Build

From the repository root (the build context must include this directory):

```bash
make containers-build-llama-server
```

## Run

```bash
podman run --rm -p 8080:8080 \
  -v "$PWD/models:/models:Z" \
  -e MODEL_PATH=/models/gpt-oss-20b.gguf \
  -e CTX_SIZE=8192 \
  noka-llama-server:latest
```

Environment variables (see root `.env.example`):

| Variable | Default | Purpose |
|----------|---------|---------|
| `MODEL_PATH` | `/models/gpt-oss-20b.gguf` | GGUF file to serve |
| `MODEL_URL` | — | Download the model at startup if not present |
| `PORT` | `8080` | Listen port |
| `CTX_SIZE` | `8192` | Context window |
| `THREADS` | all cores | CPU thread count |

The server exposes `/v1/chat/completions` and `/v1/completions`, which the
BFF (via OGX) and the eval harness (`packages/evals/run_lm_eval.sh`) use.

## GPU path

This Containerfile builds CPU-only. For GPU serving, either point the
quickstart at a vLLM `llm-service` deployment (the cluster path) or rebuild
with the appropriate backend flags for your hardware (e.g.
`-DGGML_CUDA=ON` with the CUDA toolkit in the builder stage).
