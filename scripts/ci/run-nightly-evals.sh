#!/usr/bin/env bash
# Nightly LLM evals against a deployed NOKA release (CPU path).
#
# Run via `make evals-run` from the repo root. Prerequisites:
#   - oc logged in to the cluster holding the release
#   - NAMESPACE (required), HELM_RELEASE (default: noka)
#   - HF_TOKEN in the environment (read scope) for the GSMA/ot-lite
#     dataset pull done by lm-eval
# Consumed by the eval harness:
#   - EVAL_MODEL_NAME (default: gpt-oss-20b) — judge model id
#   - BASE_MODEL_URL / BASE_MODEL_NAME — base (pre-OSFT) model endpoint
#   - TUNED_MODEL_URL / TUNED_MODEL_NAME — tuned model endpoint
#     Both default to the port-forwarded llama-server: until a separate
#     tuned endpoint is deployed (see APPENG-7098) the two legs coincide
#     and the OSFT delta reports as 0. Point them at different endpoints
#     (e.g. a second port-forward on another local port) to measure the
#     actual fine-tuning impact.
#
# Results land under packages/evals/eval-results/ (lm-eval-base/,
# lm-eval-tuned/, ragas.json, gate.json, comparison.json); the nightly
# workflow uploads that directory as an artifact.
set -euo pipefail

NAMESPACE="${NAMESPACE:?NAMESPACE must be set}"
HELM_RELEASE="${HELM_RELEASE:-noka}"
EVAL_MODEL_NAME="${EVAL_MODEL_NAME:-gpt-oss-20b}"
BASE_MODEL_URL="${BASE_MODEL_URL:-http://localhost:8080}"
BASE_MODEL_NAME="${BASE_MODEL_NAME:-$EVAL_MODEL_NAME}"
TUNED_MODEL_URL="${TUNED_MODEL_URL:-http://localhost:8080}"
TUNED_MODEL_NAME="${TUNED_MODEL_NAME:-$EVAL_MODEL_NAME}"
RESULTS_DIR="${RESULTS_DIR:-eval-results}"

script_dir="$(cd "$(dirname "$0")" && pwd)"
evals_dir="$(cd "$script_dir/../../packages/evals" && pwd)"
cd "$evals_dir"

# RAGAS pairs come from the BFF, reached through the UI route's proxy.
UI_HOST="$(oc get route ui -n "$NAMESPACE" -o jsonpath='{.spec.host}')"
echo "BFF via UI route: https://${UI_HOST}"

# The llama-server Service is cluster-internal: port-forward it locally
# for the lm-eval runs and the RAGAS judge. Endpoints overridden via
# BASE_MODEL_URL / TUNED_MODEL_URL (e.g. a second port-forward) bypass
# this default.
oc port-forward -n "$NAMESPACE" svc/llama-server 8080:8080 >/dev/null 2>&1 &
PORT_FORWARD_PID=$!
trap 'kill $PORT_FORWARD_PID 2>/dev/null || true' EXIT

echo "Waiting for llama-server on localhost:8080 ..."
ready=0
for _ in $(seq 1 30); do
    if curl -sf http://localhost:8080/health >/dev/null; then ready=1; break; fi
    sleep 2
done
if [ "$ready" -ne 1 ]; then
    echo "ERROR: llama-server not reachable via port-forward" >&2
    exit 1
fi

# Heavy eval runners (lm-eval, ragas, langchain-openai) are a separate group.
uv sync --group runners

mkdir -p "$RESULTS_DIR"

echo "== lm-eval base (telecom MCQ) =="
BASE_URL="$BASE_MODEL_URL" MODEL_NAME="$BASE_MODEL_NAME" \
    OUTPUT_DIR="$RESULTS_DIR/lm-eval-base" ./run_lm_eval.sh

echo "== lm-eval tuned (telecom MCQ) =="
BASE_URL="$TUNED_MODEL_URL" MODEL_NAME="$TUNED_MODEL_NAME" \
    OUTPUT_DIR="$RESULTS_DIR/lm-eval-tuned" ./run_lm_eval.sh

echo "== RAGAS (RAG quality) =="
# The RAGAS judge wants an OpenAI /v1 base URL; run_lm_eval.sh wants the
# bare host. Normalize: append /v1 unless the tuned URL already ends in /v1.
EVAL_MODEL_API_URL="${EVAL_MODEL_API_URL:-${TUNED_MODEL_URL%/v1}/v1}" \
    EVAL_MODEL_NAME="$TUNED_MODEL_NAME" \
    uv run evals-ragas --bff-url "https://${UI_HOST}" --output "$RESULTS_DIR/ragas.json"

echo "== Promotion gate (deployed configuration) =="
uv run evals-gate \
    --lm-eval "$RESULTS_DIR/lm-eval-tuned/results.json" \
    --ragas "$RESULTS_DIR/ragas.json" \
    --output "$RESULTS_DIR/gate.json"

echo "== Comparison report (base vs tuned vs tuned+RAG) =="
uv run evals-compare \
    --lm-eval-base "$RESULTS_DIR/lm-eval-base/results.json" \
    --lm-eval-tuned "$RESULTS_DIR/lm-eval-tuned/results.json" \
    --ragas "$RESULTS_DIR/ragas.json" \
    --output "$RESULTS_DIR/comparison.json"
