# Fine-tuning pipeline (Data Science Pipelines)

The fine-tuning chain — SDG → OSFT TrainJob → eval endpoints → evals +
promotion gate → MLflow registry promotion — as a single versioned KFP
pipeline (APPENG-7105). The chain's steps are the same bootstrap/evals/
trainer entry points the manual Jobs use; what this package adds is the
orchestration: step ordering, artifact handoff, wall-clock deadlines,
the always-runs teardown, and the promotion gate INSIDE the pipeline
(closes GAP-14 — a green run means a promoted checkpoint, a red one
means nothing was staged or registered).

## The chain

| Step | Image | What it does |
|------|-------|--------------|
| `sdg` | `noka-bootstrap` | Regenerates the SDG training data against the shared in-cluster teacher |
| `osft-train` | `noka-bootstrap` | Applies a per-run TrainJob (`osft-train-<runId>`) running the OSFT trainer and waits for it |
| `eval-endpoints-up` | `noka-bootstrap` | Stands up the per-run serving path for the TUNED checkpoint: KServe InferenceService + fixed-name bridge Service (`noka-tuned-llm`) + per-run BFF, so the gate scores the checkpoint, not the deployed base model |
| `evals` | `noka-evals` | Both eval legs (lm-eval telecom MCQ + RAGAS) against those endpoints, one MLflow run, then `evals-gate`; a failed gate fails the step, so promotion is skipped |
| `promote` | `noka-bootstrap` | Only on a passed gate: stages the checkpoint from the raw S4 prefix to the gated `models/` prefix and registers it in the platform MLflow registry |
| `eval-endpoints-down` | `noka-bootstrap` | Exit handler: deletes the per-run endpoints whether the run succeeds, fails, or is killed — a leaked eval InferenceService would hold GPU capacity |

Caching is disabled on every step: a cache-hit teardown would skip the
delete, and a cache-hit eval would score a stale checkpoint.

## Configuration split

What model and stack the pipeline targets is baked from chart values at
**compile time** (the chart is the single source of truth): images, the
base model and its serving shape (vLLM args, resources, tolerations —
taken from the `llm-service.models` entry whose `id` matches
`osft.baseModel`, so switching the served model switches the eval
serving too), the SDG teacher, and the MLflow endpoints. The **target
namespace is not baked**: the compiled manifest carries a `NAMESPACE`
placeholder that `chart/templates/pipeline.yaml` substitutes with the
Helm release namespace at render time, so one manifest deploys into any
namespace. How hard one run trains is a **per-run pipeline parameter**:
`epochs`, `effective_batch_size`, `learning_rate`,
`unfreeze_rank_ratio` (defaults from the chart's `osft` block).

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
deploys the DSPA, renders the compiled CRs, the run-pod RBAC
(`pipeline-runner-<dspa>` service account), and the inert
`noka-llm-tuned` OGX provider the per-run eval BFF routes through. The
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
(kfp-launcher constraint), the artifact handoff, per-run endpoint
targeting, secret/configmap wiring, deadlines, and the serving args
following the configured base model. `test_compile.py` runs against both
a synthetic minimal values file and the real `chart/values.yaml`.
