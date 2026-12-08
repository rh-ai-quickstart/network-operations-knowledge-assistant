# Fine-tuning pipeline (Data Science Pipelines)

The fine-tuning chain — SDG → OSFT TrainJob → three-way candidate
evaluation → promotion gate → MLflow registry — as a single versioned KFP
pipeline (APPENG-7105). The chain's steps are the same bootstrap/evals/
trainer entry points the manual Jobs use; what this package adds is the
orchestration: step ordering, artifact handoff, wall-clock deadlines, the
always-runs teardown, and the promotion gate INSIDE the pipeline
(closes GAP-14 — a green run means a promoted checkpoint, a red one
means nothing was staged or registered).

## The chain

| Step | Image | What it does |
|------|-------|--------------|
| `eval-preflight` | `noka-evals` | Resolves the pinned evaluation inputs (base revision, dataset key, MCQ revisions, corpus manifest) and decides whether this run evaluates at all — development runs against a reused dataset produce the raw checkpoint and skip the evaluation tail |
| `sdg` | `noka-bootstrap` | Regenerates the SDG training data against the shared in-cluster teacher |
| `osft-train` | `noka-bootstrap` | Applies a per-run TrainJob (`osft-train-<runId>`) running the OSFT trainer and waits for it; resumes from the previous promoted checkpoint when one is configured |
| `verify-candidate` | `noka-bootstrap` | Verifies the staged checkpoint artifact (manifest and SHA-256) before any GPU serving leg starts |
| `serve-base` → `collect base` | `noka-bootstrap` / `noka-evals` | Stands up the run's private base-model predictor (vLLM) and collects the base leg's responses |
| `serve OSFT` → `collect osft` | `noka-bootstrap` / `noka-evals` | Same for the OSFT candidate, after the base leg's stack is torn down |
| `serve and seed OSFT+RAG` → `collect osft-rag` | `noka-bootstrap` / `noka-evals` | Reuses the still-running OSFT candidate predictor and adds a private RAG stack (OGX + pgvector + BFF, seeded from the frozen corpus), then collects the RAG leg |
| `eval-score` | `noka-evals` | Scores all three legs: LLM-judge correctness/refusal/contrast, telecom MCQ benchmarks (base vs OSFT), RAGAS on the OSFT+RAG leg |
| `eval-gate` | `noka-evals` | Applies the comparison gate (`evals.gate_publish`) and publishes the run-scoped `gate.json` receipt; the verdict routes the run |
| `promote` | `noka-bootstrap` | Only on a passed gate: stages the checkpoint from the raw S4 prefix to the gated `models/` prefix and registers it in the platform MLflow registry (with parent-checkpoint lineage) |
| `reject-candidate` | `noka-evals` | Only on a failed gate: fails the run so nothing is staged or registered |
| `eval-endpoints-down` | `noka-bootstrap` | Exit handler: deletes the per-run endpoints (trainer, predictors, RAG stack) whether the run succeeds, fails, or is killed — a leaked eval InferenceService would hold GPU capacity |

The three evaluation legs run sequentially against private per-run
serving stacks, not the deployed chatbot: the base predictor is torn
down before the candidate starts, and the RAG leg reuses the candidate's
predictor (adding only the private RAG stack) — two predictors per run,
one GPU's worth of serving capacity at a time. The scorer asserts the
base and candidate legs really hit different predictors. Caching is
disabled on every step: a cache-hit teardown
would skip the delete, and a cache-hit eval would score a stale
checkpoint.

## Configuration split

What model and stack the pipeline targets is baked from chart values at
**compile time** (the chart is the single source of truth): step images,
the base model and its serving shape (vLLM args, resources,
tolerations), the SDG teacher, the judge/embedding endpoints, the
MLflow endpoints, and the evaluation quality profile. The **target
namespace is not baked**: the compiled manifest carries a `NAMESPACE`
placeholder that `chart/templates/pipeline.yaml` substitutes with the
Helm release namespace at render time, so one manifest deploys into any
namespace. How hard one run trains is a **per-run pipeline parameter**:
`epochs`, `effective_batch_size`, `learning_rate`,
`unfreeze_rank_ratio` (defaults from the chart's `osft` block), plus
`dataset_s3_key` (reuse an existing SDG JSONL instead of regenerating),
`evaluate_reused_dataset`, `wait_for_teacher_release`, and the frozen
corpus manifest pair (`corpus_manifest_uri` / `corpus_manifest_sha256`).

`make up` (the `noka_cli` entry point) resolves the same knobs from
`.env` — see `.env.example` for the full list (`EVAL_*`, `SDG_*`,
`OSFT_*`, `TEACHER_*`). Pipeline runs **require** an independent judge
endpoint: `EVAL_JUDGE_URL`, `EVAL_JUDGE_MODEL`, and `EVAL_JUDGE_REVISION`
must all be set, and the judge model must differ from the student. (The
self-judging fallback — the model under evaluation grading its own
answers — exists only in the standalone evals CLI/Job path, not in the
pipeline.)

**Evaluation quality profile.** `EVAL_QUALITY_PROFILE` selects the
gate's rubric version: `strict` (default, `noka-three-way-v1`) applies
hard improvement checks and full thresholds; `demo`
(`noka-three-way-demo-v2`) makes the improvement checks advisory and
lowers the absolute floors, for small-model smoke tests only. See the
main README's fine-tuning section for the exact thresholds.

## Make targets

```sh
# Regenerate chart/files/pipeline-manifest.yaml (Pipeline +
# PipelineVersion CRs) from the chart values. Re-run when images, the
# base model, the serving shape, or MLflow endpoints change — the
# manifest is a compiled artifact, never hand-edited.
make pipelines-compile [SERVING_DEVICE=gpu]

# Submit a run against the deployed DSPA (kfp.Client via the
# operator-created ds-pipeline Route, token from `oc whoami -t`).
make pipeline-run [PIPELINE_PARAMS="--param epochs=5 --param learning_rate=5e-5"]
```

Deploying the pipeline itself is the chart's job: `pipelines.enabled`
deploys the DSPA, renders the compiled CRs, and the run-pod RBAC. The
run pods use the DSPO-created `pipeline-runner-<pipelines.name>`
ServiceAccount; the chart's `pipeline-runner-<pipelines.name>-noka-steps`
Role/RoleBinding grants that ServiceAccount the extra permissions the
steps need. The
CRs land in whatever namespace the release targets (`make deploy
NAMESPACE=<ns>`, default `noka`) — the manifest is namespace-agnostic
and needs no per-namespace recompile (see
`chart/templates/pipeline.yaml`).

## Development

```sh
uv sync
uv run pytest
```

Tests compile the pipeline in-process and assert on the compiled IR:
the step chain inside the exit handler, placeholders in args only
(kfp-launcher constraint), the artifact handoff, per-leg endpoint
targeting and teardown ordering, secret/configmap wiring, deadlines,
and the serving args following the configured base model.
`test_compile.py` runs against both a synthetic minimal values file and
the real `chart/values.yaml`.
