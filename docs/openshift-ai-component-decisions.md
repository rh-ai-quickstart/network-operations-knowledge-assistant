# OpenShift AI component decisions

Record of the 2026-11-30 OpenShift AI advisor walkthrough (tracked in
APPENG-7102). The advisor evaluated every OpenShift AI component that
overlaps with something this repo hand-builds today.

**Standing criterion:** when (re)evaluating platform components, reducing the
amount of code we maintain is the key consideration. Prefer an option that
lets us delete DIY code over one that adds parallel platform wiring alongside
it.

This file exists so the next advisor scan does not re-litigate decisions
already made — start from the dispositions below instead of re-running the
analysis, and state code deleted vs wiring added for any new proposal.

## Decisions

| Component | Decision | Ticket | Reasoning (code deleted vs wiring added) |
| --- | --- | --- | --- |
| NeMo Guardrails | **Adopted** | APPENG-7101 | Live chat had zero input/output safety filtering (OGX `moderation_endpoint` empty). Fills a gap; added adapter glue, deleted nothing. Chart wiring merged in the APPENG-7101 pull request ( `guardrails.enabled` defaults to false pending a TrustyAI operator release that ships the NemoGuardrails CR — see `chart/values.yaml`). |
| EvalHub (MLflow-backed) | **Adopt** | APPENG-7103 | Retires the custom `packages/evals` harness where possible; results land in the platform MLflow we already run. |
| vLLM CPU (ServingRuntime) | **Adopt** | APPENG-7104 | CPU path joins the GPU path on KServe + vLLM; the DIY llama.cpp serving stack is demoted to a development flag or deleted. |
| Data Science Pipelines (KFP) | **Adopt (chart wiring landed)** | APPENG-7105 | Vehicle for the fine-tuning chain (GAP-08/11/12/14): platform scheduling/retries/lineage instead of more hand-wired hook Jobs. The DSPA ships in the chart gated on `pipelines.enabled` (default false — needs the DS Pipelines operator), reusing S4 for artifact storage; CI renders the path via `helm template --set pipelines.enabled=true`. The chain pipeline itself lands with the GAP tickets; existing verified-green hook Jobs stay as-is (the earlier blanket decision against a DSPA, recorded in the seed Job, is retired for the fine-tuning chain). |
| Model Registry | **Keep MLflow** | — (GAP-09) | Repo already registers the served model in the RHOAI operator-managed MLflow on the GPU path (`chart/templates/model-sync.yaml` is gated on `llm-service.enabled`, so the default CPU deployment renders no model-sync Job; `chart/templates/mlflow-rbac.yaml` is gated on `mlflow.enabled`, which defaults to true, so RBAC for the platform MLflow is rendered on every deployment). The standalone component would add an external PostgreSQL, a new v1 API, and S3-to-OCI ModelCar conversion while nothing consumes registry versions programmatically — wiring added, no code deleted. Lineage-metadata follow-up: APPENG-7093 (GAP-03, closed). |
| LMEval (LMEvalJob CRD) | **Parked** | — | Superseded by the EvalHub decision (APPENG-7103); a separate LMEvalJob migration would duplicate it. |
| RAGAS provider | **Parked** | — | Superseded by the EvalHub decision (APPENG-7103); the scoring integration is ~10 working lines. |
| Hardware Profiles | **Parked (final)** | — | Admin-side profiles are consumed by the dashboard UI when humans launch pods; chart-rendered InferenceServices (GPU path, llm-service subchart) cannot consume them, and the chart's only TrainJob (OSFT, `osft.enabled` — disabled by default pending a GPU cluster with the Training Operator, APPENG-7098/GAP-12) requests its GPU directly. Replaces nothing, deletes nothing. Revisit only if humans self-serve Workbenches in the namespace. |
| AutoRAG | **Parked (revisit)** | — | Sweep is only meaningful once the knobs it tunes are controllable — blocked on GAP-15 (embedding model not configurable in values). Interesting after GAP-15 and if RAGAS scores plateau; would require reworking OGX-managed ingestion. |
| ModelCar | **Parked (final)** | — | Not a quality win on any observed flow (surfaced inside the Model Registry evaluation as OCI ModelCar storage). |

## Production-serving rule

Target (APPENG-7104, in progress): models will be served with OpenShift AI
tools (KServe InferenceService + vLLM ServingRuntime) on every deployment
path used for real serving, and llama.cpp will be demoted to a development
flag. Current state: only the GPU overlay (`chart/values-gpu.yaml`) uses
KServe + vLLM; the chart's default CPU path (`serving.device: cpu` in
`chart/values.yaml`) still serves via the llama.cpp llama-server Deployment
(`chart/templates/llama-server.yaml`). Local iteration without a cluster is
compose.yml's `llama-server` service.
