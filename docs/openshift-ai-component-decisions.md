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
| NeMo Guardrails | **Adopted** | APPENG-7101 | Live chat had zero input/output safety filtering (OGX `moderation_endpoint` empty). Platform component replaces absent DIY code. Implemented in PR #6. |
| EvalHub (MLflow-backed) | **Adopt** | APPENG-7103 | Retires the custom `packages/evals` harness where possible; results land in the platform MLflow we already run. |
| vLLM CPU (ServingRuntime) | **Adopt** | APPENG-7104 | CPU path joins the GPU path on KServe + vLLM; the DIY llama.cpp serving stack is demoted to a development flag or deleted. |
| Data Science Pipelines (KFP) | **Adopt eventually** | APPENG-7105 | Vehicle for the fine-tuning chain (GAP-08/11/12/14): platform scheduling/retries/lineage instead of more hand-wired hook Jobs. Not urgent — existing verified-green hook Jobs stay as-is. |
| Model Registry | **Keep MLflow** | — (GAP-09) | Repo already registers the served model in the RHOAI operator-managed MLflow (`chart/templates/model-sync.yaml`, `chart/templates/mlflow-rbac.yaml`). The standalone component would add an external PostgreSQL, a new v1 API, and S3-to-OCI ModelCar conversion while nothing consumes registry versions programmatically — wiring added, no code deleted. Lineage-metadata follow-up: APPENG-7093 (GAP-03). |
| LMEval (LMEvalJob CRD) | **Parked** | — | Superseded by the EvalHub decision (APPENG-7103); a separate LMEvalJob migration would duplicate it. |
| RAGAS provider | **Parked** | — | Superseded by the EvalHub decision (APPENG-7103); the scoring integration is ~10 working lines. |
| Hardware Profiles | **Parked (final)** | — | Admin-side profiles are consumed by the dashboard UI when humans launch pods; chart-rendered InferenceServices/TrainJobs cannot consume them. Replaces nothing, deletes nothing. Revisit only if humans self-serve Workbenches in the namespace. |
| AutoRAG | **Parked (revisit)** | — | Sweep is only meaningful once the knobs it tunes are controllable — blocked on GAP-15 (embedding model not configurable in values). Interesting after GAP-15 and if RAGAS scores plateau; would require reworking OGX-managed ingestion. |
| ModelCar | **Parked (final)** | — | Not a quality win on any observed flow (surfaced inside the Model Registry evaluation as OCI ModelCar storage). |

## Production-serving rule

Models are served with OpenShift AI tools (KServe InferenceService + vLLM
ServingRuntime) on every deployment path used for real serving. Self-serve
CPU (llama.cpp) survives only behind a development flag for local iteration
without a cluster — see APPENG-7104.
