# noka-evals

Evaluation for the Network Operations Knowledge Assistant. Three eval legs
feed one promotion gate:

1. **Telecom MCQ accuracy** — lm-eval custom tasks over the
   [GSMA/ot-lite](https://huggingface.co/datasets/GSMA/ot-lite) dataset
   (`teleqna` + `oranbench` configs, 50 questions each → ~100-question MCQ
   subset).
2. **RAG quality** — RAGAS (faithfulness, answer_relevancy,
   context_precision, context_recall) over 53 hand-written NOC questions
   in `fixtures/noc_questions.jsonl` (45 grounded in the corpus runbooks —
   3 of them multi-incident rows spanning a cross-referenced runbook pair
   (APPENG-7321) — 8 deliberately unanswerable to probe hallucination).
3. **LLM-as-judge** (APPENG-7122) — grades the BFF's answers to the same
   NOC questions in two legs (APPENG-7318): **coverage** — every
   `must_mention` fact must be present, graded with MLflow's **Correctness**
   scorer via `expected_facts` — and **groundedness** — every claim in the
   answer must be supported by the BFF's per-document citation quotes or
   the fixture ground truth, graded with MLflow's **is_grounded** judge.
   Refusals are checked with MLflow's **Guidelines** scorer on 30
   off-topic requests in
   `fixtures/off_topic_questions.jsonl` (chit-chat, personal advice,
   subscriber PII, general-purpose coding/writing — synthetic data only),
   and **contrast** — 30 in-scope-but-sounds-off-topic questions
   in `fixtures/contrast_questions.jsonl` (an XSTest-style over-refusal
   canary: graded for correctness, reported as `judge/contrast`, never
   gated). Each score is the fraction of questions that passed both legs.

Composite = 0.5 × MCQ accuracy + 0.5 × RAGAS mean, gated at ≥ 0.70. The
judge leg adds two hard thresholds beside it: judge correctness ≥ 0.75 and
refusal ≥ 0.90. Both are env-overridable
(`EVAL_JUDGE_CORRECTNESS_THRESHOLD` / `EVAL_JUDGE_REFUSAL_THRESHOLD`, e.g.
per-deployment `.env` HELM_SET overrides — chart keys
`evals.job.judge.correctnessThreshold` / `refusalThreshold`). The judge
model is by default the deployed model-server judging itself
(`EVAL_MODEL_API_URL` / `EVAL_MODEL_NAME`); point it at a different
OpenAI-compatible endpoint with `EVAL_JUDGE_URL` / `EVAL_JUDGE_MODEL`
(chart: `evals.job.judge.url` / `.model`). Authenticated endpoints take
a bearer token. Set `EVAL_JUDGE_API_KEY` locally or provide it as a key in
the existing `eval-judge-key` Kubernetes Secret. Set
`evals.job.judge.secretName` to reference a different Secret. The eval Job
uses `EMPTY` for endpoints without authentication when the Secret is absent.

The legs run **in-cluster** as a Job against in-cluster endpoints (the
model-server Service and the BFF Service — no CI port-forward), log the
gating metrics as one finished MLflow run in the platform MLflow, and run
the promotion gate on that run, so the Job's exit status is the gate
verdict. The nightly workflow triggers it via `make evals-in-cluster`; the
scores are read from MLflow (or the EvalHub UI backed by it), not from CI
artifacts.

## What remains here, and why (APPENG-7103)

The CI-runner eval harness is retired. What was deleted and what stayed:

| Kept | Why |
| --- | --- |
| `run_lm_eval.sh`, `tasks/` | the MCQ leg — lm-eval custom task YAMLs are first-class, no platform job type covers them |
| `ragas_runner.py`, `pairs.py`, `fixtures.py`, `fixtures/` | the RAGAS leg — pair generation from the BFF is a thin, question-fixture-driven step; running it inside the Job keeps the leg self-contained |
| `judge.py` | the judge leg (APPENG-7122) — BFF chats graded by the judge model, output fed to `evals-mlflow-log --judge` |
| `composite.py`, `gate.py` | the gate math and verdict — one definition shared by the Job's self-gate and any external gate read |
| `mlflow_log.py` | the MLflow write seam — the run the Job logs is the same one `evals-gate --experiment` (and anything else) consumes; the client itself lives in `packages/common` (`common.mlflow`) |
| `Containerfile` | bakes the above plus the heavy runners into the `noka-evals` image the Job runs |

Deleted with the runner harness (`scripts/ci/run-nightly-evals.sh`,
`make evals-run`): the `oc port-forward` endpoint plumbing, the base-model
MCQ leg, the base/tuned/tuned+RAG comparison report (`evals-compare`), and
the runner-side `PROMOTE_CHECKPOINT_DIR` wiring. The base-vs-tuned delta
needs a separate base endpoint to be meaningful and moves into the
fine-tuning pipeline (APPENG-7105), where both endpoints are pipeline
steps; checkpoint promotion after a gate pass is the same pipeline's
promotion step (GAP-14).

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
copy at `<OUTPUT_DIR>/results.json`, the path `evals-gate` reads.

RAGAS leg (against a running BFF + a judge LLM endpoint):

```bash
evals-ragas \
  --bff-url http://localhost:8000 \
  --model-api-url http://llama-server:8080/v1 \
  --model-name gpt-oss-20b \
  --output eval-results/ragas.json
```

`EVAL_MODEL_API_URL` / `EVAL_MODEL_NAME` (see root `.env.example`) are used
when the flags are omitted — but `EVAL_JUDGE_URL` / `EVAL_JUDGE_MODEL`
take precedence over both when set, so the RAGAS judge follows the
independent judge configuration instead of self-judging.

Judge leg (against a running BFF and an OpenAI-compatible judge endpoint):

```bash
evals-judge \
  --bff-url http://localhost:8000 \
  --output eval-results/judge.json
```

Fixture paths default to the packaged `fixtures/` sets; the judge endpoint
resolves from `EVAL_JUDGE_URL` / `EVAL_JUDGE_MODEL`, falling back to
`EVAL_MODEL_API_URL` / `EVAL_MODEL_NAME` (self-judging).

Run `make evals-in-cluster` to evaluate the active cluster. The Job registers
its Correctness and Refusal judges in the MLflow experiment's Judges tab
before grading and reuses unchanged registrations.

Nightly runs require the repository variables `EVAL_JUDGE_URL` and
`EVAL_JUDGE_MODEL` for the dedicated judge. Store its bearer token, if
required, in the `EVAL_JUDGE_API_KEY` repository secret. Set
`NIGHTLY_EVAL_ENABLED=true` to opt into scheduled runs.

Promotion gate (file mode — local JSON artifacts):

```bash
evals-gate \
  --lm-eval eval-results/lm-eval/results.json \
  --ragas eval-results/ragas.json \
  --judge eval-results/judge.json \
  --output eval-results/gate-report.json
```

Exits 0 when every gate passes, 1 otherwise. `--judge` is optional here —
without it the verdict falls back to the composite-only gate for local
use; the in-cluster Job never uses file mode (it logs its results with
`evals-mlflow-log` and gates on its own run), and the MLflow mode below
**requires** judge metrics (a run without them predates the judge leg and
must not gate as a pass — unless `EVAL_JUDGE_REQUIRED=false`, which the
Job sets itself when the judge toggle is off). Passing only `--judge`
(no `--lm-eval`/`--ragas`) is the judge-only verdict — the same gate a
judge-only in-cluster run gets.

### In-cluster mode (the nightly path)

```bash
make evals-in-cluster            # triggers the Job and waits for it
make evals-in-cluster EVAL_JUDGE_ENABLED=false   # composite-only gate
make evals-in-cluster EVAL_JUDGE_URL=https://judge.example.com/v1 \
                     EVAL_JUDGE_MODEL=qwen3-32b EVAL_JUDGE_API_KEY=...
make evals-in-cluster EVAL_MCQ_ENABLED=false EVAL_RAGAS_ENABLED=false \
                     EVAL_JUDGE_URL=... EVAL_JUDGE_MODEL=... EVAL_JUDGE_API_KEY=...
                                 # judge-only smoke run (external judge)
```

`EVAL_JUDGE_ENABLED=false` (chart value `evals.job.judge.enabled=false`)
skips the judge step: the run logs no judge metrics and the gate falls
back to the composite-only verdict — the Job sets
`EVAL_JUDGE_REQUIRED=false` so its own judge-less run does not trip the
fail-closed missing-judge-metrics check. Expect roughly half the run
time. `EVAL_JUDGE_URL` / `EVAL_JUDGE_MODEL` / `EVAL_JUDGE_API_KEY`
(chart `evals.job.judge.url` / `.model` / `.apiKey`) point the judge at
an external endpoint instead of self-judging; the script always pins
all four values so a previous run's overrides cannot stick via
`--reuse-values`.

`EVAL_MCQ_ENABLED=false` / `EVAL_RAGAS_ENABLED=false` (chart
`evals.job.mcq.enabled` / `ragas.enabled`) skip a composite leg. With
either off there is no composite to gate on, so the run gates
**judge-only** — the verdict is the judge thresholds alone, the report
carries no composite (and promote-checkpoint refuses it: a smoke run
must never promote), and the Job sets `EVAL_COMPOSITE_REQUIRED=false`
so the gate does not fail-close on the absent MCQ/RAGAS metrics. Both
off plus an external judge is the fast way to smoke-test the judge leg
(~110 chats + 110 judge calls, no MCQ/RAGAS). The chart refuses to
render with a composite leg off *and* the judge off — nothing would
gate. The script pins these toggles like the judge ones, so a
judge-only run cannot leak into the next full run via
`--reuse-values`.

The Job is rendered by `chart/templates/eval-job.yaml` (values
`evals.job.*`, disabled by default) and runs the `noka-evals` image. It
first waits for the model server's `/health` (bounded, so a cold
`make deploy` → `make evals-in-cluster` flow does not fail the legs
against a still-loading server), then runs the MCQ leg + the RAGAS leg +
the judge leg, logs the gating metrics as one finished MLflow run via
`evals-mlflow-log` (the write side of the seam below — judge metrics land
as `judge/<name>`; lm-eval's `,none` aggregation suffix is stripped from
the logged metric names, since MLflow rejects commas),
and then runs `evals-gate --experiment --run-name evals-<runId>` itself —
gating on exactly the run it just logged — so the Job's exit status is
the gate verdict. Past Jobs are kept (`helm.sh/resource-policy: keep`)
so their logs survive; cleanup is the operator's call
(`oc delete job/evals-<runId>`).

The Job requires the RHOAI platform MLflow — which this quickstart
assumes installed and never installs itself (same for the EvalHub UI).
`make evals-in-cluster` checks for it first and prints install/config
guidance when it is missing.

### MLflow mode (gate from platform results)

`evals-gate` can also build the composite from the platform MLflow instead
of local JSON artifacts:

```bash
MLFLOW_TRACKING_URI=https://mlflow.redhat-ods-applications.svc:8443 \
MLFLOW_WORKSPACE=<namespace> \
evals-gate --experiment noka-evals --output eval-results/gate-report.json
```

`--experiment` reads the metrics of the latest `FINISHED` run (a crashed
latest attempt does not shadow the last good result); `--run-name` pins
the read to the run tagged with that name instead — the in-cluster eval
Job passes the runId it just logged, so a concurrent run in the
experiment is never scored. Metric names may carry a task/provider
prefix (`telecom_qa/acc`, `ragas/faithfulness`, `judge/correctness`); the
bare name after the last `/` is matched against the lm-eval accuracy keys
(`acc,none`, `acc` — averaged across tasks), the RAGAS metric names, and
the judge gating metrics (`correctness`, `refusal` — required;
`contrast` reported when present). Auth is the
platform-MLflow kubernetes-auth protocol (SA JWT bearer +
`X-MLFLOW-WORKSPACE`, optional `MLFLOW_CA_FILE`), mirroring the bootstrap
registry client. See `packages/common/src/common/mlflow.py`.

### Checkpoint promotion (gate-consuming workflow)

The gate verdict is consumed, not just reported:
`python -m bootstrap promote-checkpoint` stages the tuned OSFT
checkpoint to S4 and registers it in the platform MLflow registry (with
lineage tags: base model, training algorithm, training data, training
samples, evaluation score) — **only when the gate passed**. A failed,
missing, or malformed gate report is a refused promotion (exit 1,
nothing staged or registered), so whatever serving currently uses stays
in place.

```bash
python -m bootstrap promote-checkpoint <checkpoint-dir> \
  --gate-report eval-results/gate.json --base-model openai/gpt-oss-20b
```

The gate report is any `evals-gate --output` file — produce one from the
Job's MLflow run with `evals-gate --experiment noka-evals --run-name
evals-<runId>` run where MLflow is reachable (in-cluster, or with
`MLFLOW_TRACKING_TOKEN` / `MLFLOW_CA_FILE` outside it). Wiring this
promotion into the fine-tuning pipeline — gate-gated registry promotion
as a pipeline step — is APPENG-7105 (GAP-14). S4 env and registration
knobs are documented in the bootstrap package.

## Tests

```bash
uv run pytest
```

Covers the composite math, lm-eval/RAGAS result loading, fixture
validation, the judge transport/prompts/runner, BFF SSE pair-building,
the MLflow read client, and the metric-logging contract — all without
the heavy runner dependencies.
