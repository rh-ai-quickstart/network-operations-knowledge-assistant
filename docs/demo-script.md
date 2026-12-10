# Demo script — Network Operations Knowledge Assistant

A ~10-minute walkthrough for presenting this quickstart. It assumes the
quickstart is already deployed and validated (`make verify-deploy` green);
the setup section covers the pre-demo checks, not a from-scratch install.

## Setup (~2 min)

1. Confirm the deployment is healthy:

   ```bash
   make verify-deploy NAMESPACE=<your-namespace>
   ```

   All checks (UI route, BFF `/health` + `/ready`, OGX `/v1/health`, chat
   smoke, Helm test) must pass before demoing.

2. Open the UI route (`https://<ui-route-host>/`) in a browser and keep the
   terminal with the `verify-deploy` output visible — it is good evidence
   that the stack is live.

   If the demo deployment was installed with `auth.enabled=true`, opening the
   route sends every viewer to the cluster login page first, and each viewer
   gets their own chat history in the sidebar (no cross-viewer conversations).
   Without auth — the default — the UI is anonymous and all viewers share one
   history. Confirm which mode you are demoing before the session: in auth
   mode every presenter needs a cluster account on the demo cluster.

3. Have this repository's README open at the architecture diagram for the
   architecture callout later.

## Primary user journey — NOC engineer under incident (~5 min)

1. **Set the scene:** "It's 3 a.m., a RAN alarm just fired, and the on-call
   engineer needs the first-response procedure *now* — from our runbooks,
   not from a general-knowledge chatbot."

2. **Ask the grounding question** (this is the verified smoke-test query):

   > What is the first step when the RAN alarm R-2003 fires?

   Point out, as the answer streams:
   - the answer is **specific to the seeded runbook corpus** — a generic LLM
     cannot know this alarm code;
   - the **source citations** shown inline below the reply — click one to
     show the retrieved passage it came from.

3. **Ask a second question from a different domain**, for example:

   > What are the escalation criteria for a BTS failure?

   This shows coverage across the corpus domains (alarm triage, RAN
   operations, escalation/vendor coordination).

4. **Show the plumbing behind the answer** (optional, 30 s): in the
   terminal, re-run the chat smoke from `verify-deploy` to show the same
   answer arriving over the API (`POST /api/chat`, SSE stream), with the
   served model `noka-llm/openai/gpt-oss-20b` named in the stream.

## Architecture callout (~2 min)

Walk the README's architecture diagram left to right:

1. **Answer path:** Route → React UI → FastAPI BFF → OGX (RAG orchestration)
   → pgvector retrieval → generation backend. Emphasize that the model runs
   **on-cluster** (vLLM + KServe on the GPU path) — no external AI API in
   the answer path.
2. **Ingestion:** the S4 object store holds the demo corpus; a seed job
   parses (Docling), chunks, embeds, and registers it into the vector store
   at install time — idempotent Helm hooks.
3. **Build-time pipeline (right side):** synthetic data generation → OSFT
   fine-tuning of GPT-OSS 20B → MLflow registry → evaluation quality gate.
   The deployment consumes the pre-built artifacts from S4, so the demo
   needs none of it to re-run.

## Cleanup (~1 min)

1. Tear down:

   ```bash
   make undeploy NAMESPACE=<your-namespace>
   ```

2. Mention that persistent volumes (model cache, corpus) are retained for
   fast re-deploys; deleting the project removes everything.
