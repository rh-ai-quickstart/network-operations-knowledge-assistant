#!/usr/bin/env bash
# Nightly LLM evals against a deployed NOKA release (vLLM serving paths;
# falls back to the cpu-dev llama-server when it is the deployed stack).
#
# Run via `make evals-run` from the repo root. Prerequisites:
#   - oc logged in to the cluster holding the release
#   - NAMESPACE (required), HELM_RELEASE (default: noka)
#   - helm logged in to the same cluster (reads the release's values to
#     detect the deployed serving stack)
#   - HF_TOKEN in the environment (read scope) for the GSMA/ot-lite
#     dataset pull done by lm-eval
# Consumed by the eval harness:
#   - EVAL_MODEL_NAME (default: the deployed stack's served model id —
#     openai/gpt-oss-20b on the vLLM paths, gpt-oss-20b on the cpu-dev
#     llama-server) for both lm-eval MCQ legs and the RAGAS judge (unless
#     BASE_MODEL_NAME / TUNED_MODEL_NAME override a leg)
#   - BASE_MODEL_URL / BASE_MODEL_NAME — base (pre-OSFT) model endpoint
#   - TUNED_MODEL_URL / TUNED_MODEL_NAME — tuned model endpoint
#     Both default to the port-forwarded model server: until a separate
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
#
# Checkpoint promotion (GAP-14), opt-in after the gate:
#   - PROMOTE_CHECKPOINT_DIR — OSFT checkpoint directory to promote on a
#     passing gate (staged to S4 + registered in the platform MLflow);
#     unset (default) skips promotion
#   - PROMOTE_BASE_MODEL / PROMOTE_TRAINING_DATA / PROMOTE_TRAINING_SAMPLES
#     — lineage metadata (base model defaults to the base MCQ leg's model)
#   - S4_* env (as model-sync) for staging; registration requires BOTH
#     MLFLOW_TRACKING_URI and MLFLOW_WORKSPACE (skipped at info level
#     without them), plus MLFLOW_TRACKING_TOKEN (or the in-cluster SA
#     token) and MLFLOW_CA_FILE for the in-cluster service CA;
#     MLFLOW_CHECKPOINT_MODEL_NAME overrides the registered name
set -euo pipefail

NAMESPACE="${NAMESPACE:?NAMESPACE must be set}"
HELM_RELEASE="${HELM_RELEASE:-noka}"

# Which model-server Service the release exposes, resolved from the
# release itself — NOT from a namespace-wide Service probe: a cpu/gpu
# release and a cpu-dev release render disjoint Service sets, so two
# releases can share a namespace and a probe would silently target the
# other release's stack. The real serving paths (cpu/gpu) serve the
# vLLM/KServe predictor as gpt-oss-20b-vllm (port 80); the cpu-dev flag
# keeps the self-serve llama-server (port 8080). vLLM validates the
# requested model name on every call (404 on mismatch), so the default
# eval model id must follow the deployed stack's --served-model-name
# (openai/gpt-oss-20b); llama.cpp ignores the model field, so its
# fallback keeps the bare gpt-oss-20b. helm is already a prerequisite of
# every deploy target that produced the release.
if ! RELEASE_VALUES="$(helm get values "$HELM_RELEASE" -n "$NAMESPACE" -a -o json)"; then
    echo "ERROR: cannot read Helm release ${HELM_RELEASE} in namespace ${NAMESPACE} — is the release deployed?" >&2
    exit 1
fi
SERVING_DEVICE="$(printf '%s' "$RELEASE_VALUES" | python3 -c \
    'import json,sys; print(json.load(sys.stdin).get("serving",{}).get("device","cpu"))')"
case "$SERVING_DEVICE" in
    cpu|gpu)
        MODEL_SVC=gpt-oss-20b-vllm
        MODEL_SVC_PORT=80
        DEFAULT_EVAL_MODEL_NAME=openai/gpt-oss-20b
        ;;
    cpu-dev)
        MODEL_SVC=llama-server
        MODEL_SVC_PORT=8080
        DEFAULT_EVAL_MODEL_NAME=gpt-oss-20b
        ;;
    *)
        echo "ERROR: release ${HELM_RELEASE} has unsupported serving.device '${SERVING_DEVICE}'" >&2
        exit 1
        ;;
esac
# Fail early and loudly (not at the first eval request) when the expected
# Service is missing; re-run oc with stderr shown so an auth failure is
# distinguishable from a plain NotFound.
if ! oc get svc -n "$NAMESPACE" "$MODEL_SVC" >/dev/null 2>&1; then
    echo "ERROR: expected Service ${MODEL_SVC} (serving.device=${SERVING_DEVICE}) not found in namespace ${NAMESPACE}:" >&2
    oc get svc -n "$NAMESPACE" "$MODEL_SVC" >&2 || true
    exit 1
fi

EVAL_MODEL_NAME="${EVAL_MODEL_NAME:-$DEFAULT_EVAL_MODEL_NAME}"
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

# Canonicalize PROMOTE_CHECKPOINT_DIR to an absolute path BEFORE the cd
# into packages/evals below: the documented invocation
# (`PROMOTE_CHECKPOINT_DIR=<dir> make evals-run`) runs from the repo
# root, and a root-relative path would otherwise break after the cd with
# a confusing "checkpoint directory is missing or empty".
if [ -n "${PROMOTE_CHECKPOINT_DIR:-}" ]; then
    promote_checkpoint_dir="$PROMOTE_CHECKPOINT_DIR"
    if ! PROMOTE_CHECKPOINT_DIR="$(cd "$promote_checkpoint_dir" 2>/dev/null && pwd)"; then
        echo "ERROR: PROMOTE_CHECKPOINT_DIR is not a directory: $promote_checkpoint_dir" >&2
        exit 1
    fi
fi

cd "$evals_dir"

# RAGAS pairs come from the BFF, reached through the UI route's proxy.
UI_HOST="$(oc get route ui -n "$NAMESPACE" -o jsonpath='{.spec.host}')"
echo "BFF via UI route: https://${UI_HOST}"

# The model-server Service ($MODEL_SVC, detected above) is
# cluster-internal: port-forward it locally only when some consumer
# actually targets the default local endpoint (an MCQ leg, or the RAGAS
# judge default, which follows the tuned URL). Endpoints overridden via
# BASE_MODEL_URL / TUNED_MODEL_URL (e.g. a second port-forward on another
# local port) bypass the port-forward entirely.
needs_port_forward() {
    [ "$BASE_MODEL_URL" = "$DEFAULT_MODEL_URL" ] ||
        [ "$TUNED_MODEL_URL" = "$DEFAULT_MODEL_URL" ] ||
        [ "${EVAL_MODEL_API_URL:-}" = "$DEFAULT_MODEL_URL/v1" ]
}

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
# produced first. The gate's status is captured (not left to set -e) so
# gate.json is written even on failure; a failed gate exits the script
# below, before the opt-in promotion block, so pass/fail of the gate
# still decides the run's outcome.
echo "== Comparison report (base vs tuned vs tuned+RAG) =="
uv run evals-compare \
    --lm-eval-base "$RESULTS_DIR/lm-eval-base/results.json" \
    --lm-eval-tuned "$RESULTS_DIR/lm-eval-tuned/results.json" \
    --ragas "$RESULTS_DIR/ragas.json" \
    --output "$RESULTS_DIR/comparison.json"

echo "== Promotion gate (deployed configuration) =="
# The gate must write gate.json even when it fails (the promotion step
# below and the artifact upload consume it), so capture the status
# instead of letting set -e abort the script here.
gate_status=0
uv run evals-gate \
    --lm-eval "$RESULTS_DIR/lm-eval-tuned/results.json" \
    --ragas "$RESULTS_DIR/ragas.json" \
    --output "$RESULTS_DIR/gate.json" || gate_status=$?

if [ "$gate_status" -ne 0 ]; then
    echo "ERROR: promotion gate failed — checkpoint promotion blocked (report: $RESULTS_DIR/gate.json)" >&2
    exit 1
fi

# Checkpoint promotion (GAP-14): the gate report this run just produced is
# consumed here, so a tuned checkpoint is only staged to S4 and registered
# in the platform MLflow on a passing gate — a failing gate exits above and
# whatever serving currently uses stays in place (wiring the checkpoint
# registry into serving resolution is deferred GAP work). Opt-in: set
# PROMOTE_CHECKPOINT_DIR to the OSFT checkpoint directory to promote
# (absolute or relative to the invocation cwd; the script canonicalizes
# it before switching into packages/evals). Needs the S4_* env
# model-sync uses; registration requires BOTH MLFLOW_TRACKING_URI and
# MLFLOW_WORKSPACE (skipped at info level without them), plus
# MLFLOW_TRACKING_TOKEN (or the in-cluster SA token) and MLFLOW_CA_FILE
# for the in-cluster service CA; MLFLOW_CHECKPOINT_MODEL_NAME overrides
# the registered name. Lineage defaults: base model = the base MCQ leg's
# model; override with PROMOTE_BASE_MODEL / PROMOTE_TRAINING_DATA /
# PROMOTE_TRAINING_SAMPLES.
if [ -n "${PROMOTE_CHECKPOINT_DIR:-}" ]; then
    echo "== Checkpoint promotion (gate passed) =="
    promote_flags=()
    if [ -n "${PROMOTE_TRAINING_DATA:-}" ]; then
        promote_flags+=(--training-data "$PROMOTE_TRAINING_DATA")
    fi
    if [ -n "${PROMOTE_TRAINING_SAMPLES:-}" ]; then
        promote_flags+=(--training-samples "$PROMOTE_TRAINING_SAMPLES")
    fi
    uv run --project ../bootstrap python -m bootstrap promote-checkpoint \
        "$PROMOTE_CHECKPOINT_DIR" \
        --gate-report "$RESULTS_DIR/gate.json" \
        --base-model "${PROMOTE_BASE_MODEL:-$BASE_MODEL_NAME}" \
        "${promote_flags[@]}"
fi
