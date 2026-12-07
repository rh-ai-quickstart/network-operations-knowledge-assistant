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

## Knob audit (APPENG-7127)

Every knob of the fine-tuning chain, and where it lives. "Helm value"
means honored end to end: values → `config_from_values` → compiled
manifest → chart render (a change needs `make pipelines-compile` and a
redeploy, per the compile-time split above). Rows marked **render-time**
are read by the chart/DSPA at deploy instead — no recompile, just a
redeploy. "Per-run parameter" means settable on
`make pipeline-run PIPELINE_PARAMS=...` with no recompile.

| Knob | Where | Status |
|------|-------|--------|
| Step images (bootstrap/evals/bff/trainer/vllm) | `global.imageRegistry`, `global.imageTag`, `*.image`, `sdg.teacher.image` | Helm value |
| Base model + serving shape (vLLM args/resources/tolerations) | `osft.baseModel` → `serving.modelId` + `llm-service.models` | Helm value |
| Training hyperparameters (epochs, batch size, LR, unfreeze ratio) | pipeline parameters, defaults from `osft.*` | Per-run parameter |
| S3 bucket / train-data key / raw checkpoint prefix | `bootstrap.bucket`, `osft.trainDataS3Key`, `osft.checkpointS3Prefix` | Helm value |
| Pipeline artifact S3 prefix | `pipelines.artifactBasePath` (consumed by the DSPA, not baked) | Helm value (render-time — the DSPA reads it, the manifest never carries it) |
| SDG teacher URL/model, teacher wait | `sdg.teacherUrl`, `sdg.teacherModel`, `sdg.waitSeconds` | Helm value |
| MLflow tracking URL / experiment | `mlflow.trackingUrl`, `evals.job.experimentName` | Helm value |
| MLflow workspace (namespace) | release namespace, substituted at render time | Deploy-time (the placeholder pattern) |
| HF token Secret | `pipelines.evalHfTokenSecret` or `serving.hfTokenSecret` | Existing Secret with an `HF_TOKEN` key |
| Vector store name | `bff.ogxVectorStoreName` | Helm value |
| Eval-endpoints readiness wait | `pipelines.evalEndpointsWaitSeconds` | Helm value (promoted by APPENG-7127; compile-baked only — no chart template reads it, so a deploy-time `--set` override is inert until `make pipelines-compile`) |
| Step wall-clock caps (sdg/train/evals/endpoints/promote) | `pipelines.timeouts.*Seconds` | Helm value (promoted by APPENG-7127; compile-baked only — no chart template reads them, so a deploy-time `--set` override is inert until `make pipelines-compile`) |
| Pipeline's own name | `pipelines.pipelineName` (compile bakes it; `make pipeline-run` resolves the same value) | Helm value (promoted by APPENG-7127; a deploy-time override that diverges from the compiled manifest fails the render — `chart/templates/pipeline.yaml` name guard) |
| Judge gate thresholds | `evals.job.judge.correctnessThreshold` / `.refusalThreshold` | Helm value (wired into the pipeline evals step by APPENG-7127; compile-validated 0.0–1.0 at `make pipelines-compile`). Split consumption: the pipeline bakes them at compile time while `chart/templates/eval-job.yaml` reads them at RENDER time — a deploy-time `--set` override reaches the eval Job immediately but not the pipeline's baked gate env until recompiled, so the two legs would gate on different thresholds. Change them in `chart/values.yaml` + `make pipelines-compile`, not via `--set` |
| `noka-tuned-llm` bridge Service URL | constant in `definition.py` + `bootstrap.eval_endpoints` | Intentionally constant: an internal contract between two chart-owned components; both sides rename together or not at all |
| `s4-credentials` / `hf-token` / `openshift-service-ca.crt` object names | constants in `definition.py` | Intentionally constant: chart-rendered object names (internal contract) |
| S4 endpoint/transport (`http://s4:7480`, insecure) | constants in `definition.py` + `noka.s4Env` helper | Intentionally constant chart-wide literal (the S4 subchart's `fullnameOverride`); promoting it is a whole-chart change, not fine-tuning-specific |
| Run-scoped names (per-run BFF, checkpoint `pipeline-<runId>`) | Downward API: run pods expose the `pipeline/runid` label as `$(NOKA_PIPELINE_RUN_ID)`, expanded by the kubelet in command and args | Run-time by construction |
| `PIPELINES_NAME` / `NAMESPACE` / `HELM_RELEASE` (Makefile) | `?=` defaults in the Makefile | Make-level: `PIPELINES_NAME` mirrors `pipelines.name` and is pinned to it by `test_compile.py` (deriving it in make would need a YAML read on every invocation); `NAMESPACE`/`HELM_RELEASE` are deploy inputs with no chart counterpart |

Known remaining gap: the judge leg (APPENG-7122) runs in the eval Job
but not in this pipeline — the evals step runs MCQ + RAGAS and sets
`EVAL_JUDGE_REQUIRED=false` so its runs gate composite-only. The judge
threshold values above are wired but inert until that leg lands here —
inert for *valid* values only: a malformed one (non-numeric, or outside
0.0–1.0) is rejected at compile time by `make pipelines-compile`, and
`evals-gate` still fails closed on one at runtime.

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
