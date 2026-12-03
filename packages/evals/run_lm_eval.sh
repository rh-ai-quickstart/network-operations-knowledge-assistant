#!/usr/bin/env bash
# Run the lm-eval telecom MCQ tasks against an OpenAI-compatible chat endpoint
# (e.g. the llama-server container from serving/llama-server).
#
# Usage:
#   ./run_lm_eval.sh [base_url] [model]
#   BASE_URL=http://llama-server:8080 MODEL_NAME=gpt-oss-20b ./run_lm_eval.sh
#
# BASE_URL is the bare host: a trailing "/" or "/v1" is stripped (the
# /v1/completions path is appended here). lm-eval writes its raw output as a
# timestamped, model-named file; a normalized copy is placed at
# $OUTPUT_DIR/results.json, the stable path evals-gate reads.
set -euo pipefail

BASE_URL="${1:-${BASE_URL:-http://localhost:8080}}"
MODEL="${2:-${MODEL_NAME:-gpt-oss-20b}}"
OUTPUT_DIR="${OUTPUT_DIR:-eval-results/lm-eval}"

# Canonical form: bare host, so a caller's /v1 base URL never doubles up.
BASE_URL="${BASE_URL%/}"
BASE_URL="${BASE_URL%/v1}"

cd "$(dirname "$0")"
mkdir -p "$OUTPUT_DIR"

# The baked eval-job image overrides LM_EVAL_CMD with the plain venv
# binary (no uv, dependencies pre-installed).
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

# lm-eval nests results under a sanitized model-name directory with a
# timestamped filename; pick the newest (OUTPUT_DIR may be reused) and
# expose it at the documented path.
results_file="$(ls -t "$OUTPUT_DIR"/*/results_*.json 2>/dev/null | head -n1 || true)"
if [ -z "$results_file" ]; then
    echo "ERROR: no lm-eval results_*.json found under $OUTPUT_DIR" >&2
    exit 1
fi
cp "$results_file" "$OUTPUT_DIR/results.json"
echo "lm-eval results written to $OUTPUT_DIR/results.json (raw: $results_file)"
