#!/usr/bin/env bash
# Run the lm-eval telecom MCQ tasks against an OpenAI-compatible chat endpoint
# (e.g. the llama-server container from serving/llama-server).
#
# Usage:
#   ./run_lm_eval.sh [base_url] [model]
#   BASE_URL=http://llama-server:8080 MODEL_NAME=gpt-oss-20b ./run_lm_eval.sh
#
# BASE_URL is the bare host: a trailing "/" or "/v1" is stripped (the
# /v1/completions path is appended here for choice log-likelihoods).
#
# lm-eval writes its raw output as a timestamped, model-named file
# (<OUTPUT_DIR>/<model>/results_<date_id>.json); a normalized copy is placed
# at $OUTPUT_DIR/results.json, the stable path evals-gate
# read.
set -euo pipefail

BASE_URL="${1:-${BASE_URL:-http://localhost:8080}}"
MODEL="${2:-${MODEL_NAME:-gpt-oss-20b}}"
OUTPUT_DIR="${OUTPUT_DIR:-eval-results/lm-eval}"

# Canonical form: bare host, so an OpenAI-style /v1 base URL passed by a
# caller never becomes .../v1/v1/chat/completions.
BASE_URL="${BASE_URL%/}"
BASE_URL="${BASE_URL%/v1}"

cd "$(dirname "$0")"
mkdir -p "$OUTPUT_DIR"

# LM_EVAL_CMD: how to invoke lm_eval. Default is the repo workflow (uv
# resolves the heavy runner group); the baked eval-job image overrides it
# with the plain venv binary (no uv, dependencies pre-installed).
LM_EVAL_CMD="${LM_EVAL_CMD:-uv run --group runners lm_eval}"
QUESTIONS_PER_TASK=50

$LM_EVAL_CMD \
  --model local-completions \
  --model_args "base_url=${BASE_URL}/v1/completions,model=${MODEL}" \
  --tasks telecom_qa,oranbench_qa \
  --include_path tasks \
  --limit "$QUESTIONS_PER_TASK" \
  --output_path "$OUTPUT_DIR" \
  --log_samples

# lm-eval's evaluation tracker nests results under a sanitized model-name
# directory with a timestamped filename (see lm_eval/loggers/
# evaluation_tracker.py), so pick the newest one and expose it at the
# documented path. Newest (not only) matters when OUTPUT_DIR is reused.
results_file="$(ls -t "$OUTPUT_DIR"/*/results_*.json 2>/dev/null | head -n1 || true)"
if [ -z "$results_file" ]; then
    echo "ERROR: no lm-eval results_*.json found under $OUTPUT_DIR" >&2
    exit 1
fi
cp "$results_file" "$OUTPUT_DIR/results.json"
echo "lm-eval results written to $OUTPUT_DIR/results.json (raw: $results_file)"
