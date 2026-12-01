# noka-evals

Evaluation harness for the Network Operations Knowledge Assistant. Two eval
legs feed one composite promotion gate (≥ 0.70) for MLflow model-registry promotion:

1. **Telecom MCQ accuracy** — lm-eval custom tasks over the
   [GSMA/ot-lite](https://huggingface.co/datasets/GSMA/ot-lite) dataset
   (`teleqna` + `oranbench` configs, 50 questions each → ~100-question MCQ
   subset).
2. **RAG quality** — RAGAS (faithfulness, answer_relevancy,
   context_precision, context_recall) over 20 hand-written NOC questions in
   `ragas/noc_questions.jsonl` (17 grounded in the corpus runbooks, 3
   deliberately unanswerable to probe hallucination).

Composite = 0.5 × MCQ accuracy + 0.5 × RAGAS mean.

The MCQ leg runs against **both** model endpoints (base and OSFT-tuned);
combined with the RAGAS leg over the BFF this yields the POC step-4 4.2
three-configuration comparison (base / tuned / tuned+RAG) — see
`evals-compare` below.

## Layout

- `tasks/` — lm-eval custom task YAMLs
- `ragas/noc_questions.jsonl` — RAGAS fixture questions
- `run_lm_eval.sh` — MCQ leg runner (needs a running OpenAI-compatible endpoint)
- `src/evals/pairs.py` — builds (question, answer, contexts, ground_truth)
  pairs from a running BFF
- `src/evals/ragas_runner.py` — RAGAS leg runner
- `src/evals/composite.py` + `gate.py` — composite score + promotion gate CLI
- `src/evals/comparison.py` + `compare.py` — base / tuned / tuned+RAG
  comparison report + CLI

## Running

The heavy runners are an opt-in dependency group:

```bash
uv sync --group runners
```

MCQ leg (against e.g. the llama-server container):

```bash
./run_lm_eval.sh http://localhost:8080 gpt-oss-20b
```

The base URL is the bare host (a trailing `/` or `/v1` is stripped). lm-eval's
raw output is timestamped and model-named; the script also places a normalized
copy at `<OUTPUT_DIR>/results.json`, the path `evals-gate` / `evals-compare`
read.

RAGAS leg (against a running BFF + a judge LLM endpoint):

```bash
evals-ragas \
  --bff-url http://localhost:8000 \
  --model-api-url http://llama-server:8080/v1 \
  --model-name gpt-oss-20b \
  --output eval-results/ragas.json
```

`EVAL_MODEL_API_URL` / `EVAL_MODEL_NAME` (see root `.env.example`) are used
when the flags are omitted.

Promotion gate:

```bash
evals-gate \
  --lm-eval eval-results/lm-eval/results.json \
  --ragas eval-results/ragas.json \
  --output eval-results/gate-report.json
```

Exits 0 when the composite passes, 1 otherwise.

Comparison report (base vs tuned vs tuned+RAG; `run_lm_eval.sh` twice with
different `BASE_URL`/`OUTPUT_DIR` to produce the two lm-eval results):

```bash
evals-compare \
  --lm-eval-base eval-results/lm-eval-base/results.json \
  --lm-eval-tuned eval-results/lm-eval-tuned/results.json \
  --ragas eval-results/ragas.json \
  --output eval-results/comparison.json
```

Always exits 0 when the report is produced — pass/fail stays with
`evals-gate`. The nightly runner (`scripts/ci/run-nightly-evals.sh`, via
`make evals-run`) produces the whole set: it points the two MCQ legs at
`BASE_MODEL_URL` / `TUNED_MODEL_URL` (both default to the port-forwarded
llama-server until a separate tuned endpoint is deployed) and writes
`comparison.json` next to `gate.json`.

### Checkpoint promotion (gate-consuming workflow)

The gate report is consumed, not just reported: the nightly runner ends in
an opt-in promotion step that stages the tuned OSFT checkpoint to S4 and
registers it in the platform MLflow registry (with lineage tags: base
model, training algorithm, training data, training samples, evaluation
score) — **only when the gate passed**. A failed, missing, or malformed
gate report is a refused promotion (exit 1, nothing staged or registered),
so whatever serving currently uses stays in place — wiring this checkpoint
registry into serving resolution is deferred GAP work (only the cpu-dev
GGUF path resolves its served model through MLflow today).

```bash
PROMOTE_CHECKPOINT_DIR=<osft-checkpoint-dir> make evals-run
```

The checkpoint directory may be absolute or relative to the repo root
(the runner canonicalizes it before switching into `packages/evals`).
Lineage and registration knobs (`PROMOTE_BASE_MODEL`,
`PROMOTE_TRAINING_DATA`, `PROMOTE_TRAINING_SAMPLES`,
`MLFLOW_TRACKING_URI` + `MLFLOW_WORKSPACE` — both required for
registration, with `MLFLOW_TRACKING_TOKEN` / `MLFLOW_CA_FILE` outside the
cluster — and `MLFLOW_CHECKPOINT_MODEL_NAME`) and the S4 env are
documented in the
script header. The underlying CLI is also directly usable:

```bash
python -m bootstrap promote-checkpoint <checkpoint-dir> \
  --gate-report eval-results/gate.json --base-model openai/gpt-oss-20b
```

### MLflow mode (EvalHub results)

`evals-gate` can also build the composite from the platform MLflow instead
of local JSON artifacts — the input mode the RHOAI Evaluation Hub migration
(APPENG-7103) converges on, where the eval legs run in-cluster and log
their scores as MLflow runs:

```bash
MLFLOW_TRACKING_URI=https://mlflow.redhat-ods-applications.svc:8443 \
MLFLOW_WORKSPACE=<namespace> \
evals-gate --experiment noka-evals --output eval-results/gate-report.json
```

`--experiment` reads the metrics of the latest `FINISHED` run (a crashed
latest attempt does not shadow the last good result); `--run-name` pins
the read to the run tagged with that name instead — the in-cluster eval
Job passes the runId it just logged, so a concurrent run in the
experiment is never scored. Metric names may
carry a task/provider prefix (`telecom_qa/acc`, `ragas/faithfulness`); the
bare name after the last `/` is matched against the lm-eval accuracy keys
(`acc,none`, `acc` — averaged across tasks) and the RAGAS metric names.
Auth is the platform-MLflow kubernetes-auth protocol (SA JWT bearer +
`X-MLFLOW-WORKSPACE`, optional `MLFLOW_CA_FILE`), mirroring the bootstrap
registry client. See `src/evals/mlflow_results.py`.

### In-cluster mode (APPENG-7099)

The eval legs can also run **inside the cluster** as a Job against
in-cluster endpoints (the model-server Service and the BFF Service — no
CI port-forward). The Job first waits for the model server's `/health`
(bounded, so a cold `make deploy` → `make evals-in-cluster` flow does not
fail the legs against a still-loading server), then runs the tuned MCQ
leg + the RAGAS leg, logs
the gating metrics as one finished MLflow run via `evals-mlflow-log`
(the write side of the seam above; same file inputs as the gate's file
mode — lm-eval's `,none` aggregation suffix is stripped from the logged
metric names, since MLflow rejects commas in metric names), and then runs
`evals-gate --experiment --run-name evals-<runId>` itself — gating on
exactly the run it just logged — so the Job's exit
status is the gate verdict:

```bash
make evals-in-cluster            # triggers the Job and waits for it
```

The Job is rendered by `chart/templates/eval-job.yaml` (values
`evals.job.*`, disabled by default) and runs the `noka-evals` image
(`packages/evals/Containerfile`, heavy runners baked in). What stays on
the CI runner: the base-vs-tuned comparison report and the base MCQ leg —
both need a separate base endpoint to be meaningful (see APPENG-7098),
and `make evals-run` continues to cover them.

## Tests

```bash
uv run pytest
```

Covers the composite math, the comparison report, lm-eval/RAGAS result
loading, fixture validation, and BFF SSE pair-building — all without the
heavy runner dependencies.
