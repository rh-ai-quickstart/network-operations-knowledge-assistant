#!/usr/bin/env bash
# Nightly LLM evals against a deployed NOKA release (vLLM serving paths;
# falls back to the cpu-dev llama-server when it is the deployed stack).
#
# Run via `make evals-run` from the repo root. Prerequisites:
#   - oc logged in to the cluster holding the release
#   - NAMESPACE (required), HELM_RELEASE (default: noka)
#   - HF_TOKEN in the environment (read scope) for the GSMA/ot-lite
#     dataset pull done by lm-eval
# Consumed by the eval harness:
#   - EVAL_MODEL_NAME (default: gpt-oss-20b) — served model id for both
#     lm-eval MCQ legs and the RAGAS judge (unless BASE_MODEL_NAME /
#     TUNED_MODEL_NAME override a leg)
#   - BASE_MODEL_URL / BASE_MODEL_NAME — base (pre-OSFT) model endpoint
#   - TUNED_MODEL_URL / TUNED_MODEL_NAME — tuned model endpoint
#     Both default to the port-forwarded llama-server: until a separate
#     tuned endpoint is deployed (see APPENG-7098) the two legs coincide
#     and the OSFT delta reports as 0. Point them at different endpoints
#     (e.g. a second port-forward on another local port) to measure the
#     actual fine-tuning impact.
#   - The *_MODEL_URL vars are bare hosts: a trailing "/" or "/v1" is
#     stripped (run_lm_eval.sh appends the request path itself; the RAGAS
#     judge gets /v1 appended), so OpenAI-style base URLs are accepted.
#
# Results land under packages/evals/eval-results/ (lm-eval-base/,
# lm-eval-tuned/, ragas.json, gate.json, comparison.json); the nightly
# workflow uploads that directory as an artifact.
set -euo pipefail

NAMESPACE="${NAMESPACE:?NAMESPACE must be set}"
HELM_RELEASE="${HELM_RELEASE:-noka}"
EVAL_MODEL_NAME="${EVAL_MODEL_NAME:-gpt-oss-20b}"
DEFAULT_MODEL_URL="http://localhost:8080"
BASE_MODEL_URL="${BASE_MODEL_URL:-$DEFAULT_MODEL_URL}"
BASE_MODEL_NAME="${BASE_MODEL_NAME:-$EVAL_MODEL_NAME}"
TUNED_MODEL_URL="${TUNED_MODEL_URL:-$DEFAULT_MODEL_URL}"
TUNED_MODEL_NAME="${TUNED_MODEL_NAME:-$EVAL_MODEL_NAME}"
RESULTS_DIR="${RESULTS_DIR:-eval-results}"

# Canonical form for the *_MODEL_URL vars: bare host, so a /v1-suffixed
# OpenAI base URL never reaches run_lm_eval.sh (which would request
# .../v1/v1/chat/completions).
strip_model_url_suffix() {
    local url="${1%/}"
    printf '%s' "${url%/v1}"
}
BASE_MODEL_URL="$(strip_model_url_suffix "$BASE_MODEL_URL")"
TUNED_MODEL_URL="$(strip_model_url_suffix "$TUNED_MODEL_URL")"

if [ "$BASE_MODEL_URL" = "$TUNED_MODEL_URL" ]; then
    echo "WARNING: BASE_MODEL_URL and TUNED_MODEL_URL coincide; the OSFT delta in comparison.json will report as 0" >&2
fi

script_dir="$(cd "$(dirname "$0")" && pwd)"
evals_dir="$(cd "$script_dir/../../packages/evals" && pwd)"
cd "$evals_dir"

# RAGAS pairs come from the BFF, reached through the UI route's proxy.
UI_HOST="$(oc get route ui -n "$NAMESPACE" -o jsonpath='{.spec.host}')"
echo "BFF via UI route: https://${UI_HOST}"

# The model-server Service is cluster-internal: port-forward it locally
# only when some consumer actually targets the default local endpoint
# (an MCQ leg, or the RAGAS judge default, which follows the tuned URL).
# Endpoints overridden via BASE_MODEL_URL / TUNED_MODEL_URL (e.g. a second
# port-forward on another local port) bypass the port-forward entirely.
# Real serving paths (cpu/gpu) expose the vLLM/KServe predictor; the
# cpu-dev flag keeps the self-serve llama-server.
needs_port_forward() {
    [ "$BASE_MODEL_URL" = "$DEFAULT_MODEL_URL" ] ||
        [ "$TUNED_MODEL_URL" = "$DEFAULT_MODEL_URL" ] ||
        [ "${EVAL_MODEL_API_URL:-}" = "$DEFAULT_MODEL_URL/v1" ]
}

if oc get svc -n "$NAMESPACE" gpt-oss-20b-vllm >/dev/null 2>&1; then
    MODEL_SVC=gpt-oss-20b-vllm
    MODEL_SVC_PORT=80
else
    MODEL_SVC=llama-server
    MODEL_SVC_PORT=8080
fi

if needs_port_forward; then
    oc port-forward -n "$NAMESPACE" "svc/${MODEL_SVC}" "8080:${MODEL_SVC_PORT}" >/dev/null 2>&1 &
    PORT_FORWARD_PID=$!
    trap 'kill $PORT_FORWARD_PID 2>/dev/null || true' EXIT

    echo "Waiting for ${MODEL_SVC} on ${DEFAULT_MODEL_URL} ..."
    ready=0
    for _ in $(seq 1 30); do
        if curl -sf "$DEFAULT_MODEL_URL/health" >/dev/null; then ready=1; break; fi
        sleep 2
    done
    if [ "$ready" -ne 1 ]; then
        echo "ERROR: ${MODEL_SVC} not reachable via port-forward" >&2
        exit 1
    fi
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
# The RAGAS judge wants an OpenAI /v1 base URL; TUNED_MODEL_URL is already
# normalized to the bare host above, so just append /v1.
EVAL_MODEL_API_URL="${EVAL_MODEL_API_URL:-${TUNED_MODEL_URL}/v1}" \
    EVAL_MODEL_NAME="$TUNED_MODEL_NAME" \
    uv run evals-ragas --bff-url "https://${UI_HOST}" --output "$RESULTS_DIR/ragas.json"

# The comparison runs before the gate on purpose: a failed gate is exactly
# when the base-vs-tuned diagnostic is needed, so the report must be
# produced first. The gate remains the last step, so its exit code is the
# run's exit code.
echo "== Comparison report (base vs tuned vs tuned+RAG) =="
uv run evals-compare \
    --lm-eval-base "$RESULTS_DIR/lm-eval-base/results.json" \
    --lm-eval-tuned "$RESULTS_DIR/lm-eval-tuned/results.json" \
    --ragas "$RESULTS_DIR/ragas.json" \
    --output "$RESULTS_DIR/comparison.json"

echo "== Promotion gate (deployed configuration) =="
uv run evals-gate \
    --lm-eval "$RESULTS_DIR/lm-eval-tuned/results.json" \
    --ragas "$RESULTS_DIR/ragas.json" \
    --output "$RESULTS_DIR/gate.json"
