# Network Operations Knowledge Assistant
PYTHON_VERSION ?= 3.12
CONTAINER_TOOL ?= podman
# Podman needs an explicit TLS bypass for the TLS-less local CI registry
# (Kind on localhost:5001); docker auto-treats localhost registries as
# insecure and rejects the flag ("unknown flag"), so gate it on the tool.
PUSH_TLS_ARGS := $(if $(filter podman,$(CONTAINER_TOOL)),--tls-verify=false)
IMAGE_REGISTRY ?= quay.io/rh-ai-quickstart
# Tag the chart deploys (chart/values.yaml carries the same default for bare
# helm usage). Stable dev tag: the chart forces a rollout on every upgrade,
# so a re-pushed same-tag image is always picked up.
IMAGE_TAG ?= 0.1.0

# Personal deploy overrides (IMAGE_REGISTRY, HF_TOKEN, ...) — gitignored,
# same format as .env.example. Loaded automatically so build-and-deploy
# pushes to / deploys from the personal registry without manual sourcing.
# ENV_FILE reroutes the include (the helm-template wiring guard points it
# at a synthesized env file; users may point it elsewhere).
ENV_FILE ?= .env
# The orchestrator parses dotenv itself. Do not interpret it as Make input
# when running its entry points.
ifeq ($(filter up preflight chat-smoke pipelines-compile,$(MAKECMDGOALS)),)
-include $(ENV_FILE)
endif

# -include populates Make variables only; the deploy recipe reads the
# token through $${HF_TOKEN} shell expansion (keeping the literal token
# out of make's recipe echo). Shell-export it: without this, a token set
# only in .env expands empty and the hf-token Secret is silently never
# created.
export HF_TOKEN

# CI contract: REGISTRY + VERSION drive build/push/install-test targets.
# Kind E2E sets REGISTRY=localhost:5001; build-and-push sets VERSION.
REGISTRY ?= $(IMAGE_REGISTRY)
VERSION ?= ci

# Deploy settings (override in gitignored .env for personal deployments)
NAMESPACE ?= noka
HELM_RELEASE ?= noka
# -- Extra helm --set flags appended to deploy (nightly CI clears
# CREATE_NAMESPACE: the pre-provisioned ServiceAccount cannot create
# Namespaces). HELM_SET is also fed to the pre-upgrade chart render, so it
# must be valid for `helm template` too, not just `helm upgrade`.
HELM_SET ?=
# -- Mirror of the chart value global.prefixedServiceNames: verify-deploy
# derives the ui Route and guardrails Service names from it. Defaults to
# true when HELM_SET deploys the toggle; otherwise set it to match the
# deployment (`helm get values <release> -n <namespace> --all` shows what
# the release actually rendered).
PREFIXED_SERVICE_NAMES ?= $(if $(findstring prefixedServiceNames=true,$(HELM_SET)),true,false)
UI_ROUTE_NAME := $(if $(filter true,$(PREFIXED_SERVICE_NAMES)),$(HELM_RELEASE)-ui,ui)
# The other toggle spelling, for verify-deploy's mismatch hint.
UI_ALT_ROUTE_NAME := $(if $(filter true,$(PREFIXED_SERVICE_NAMES)),ui,$(HELM_RELEASE)-ui)
GUARDRAILS_SVC_NAME := $(if $(filter true,$(PREFIXED_SERVICE_NAMES)),$(HELM_RELEASE)-guardrails,guardrails)
# Bare (unprefixed) in-cluster service URLs the helm-template negative
# greps reject in a prefixed parent-chart render. Both separator forms of
# noka.rewriteServiceUrls' contract: "http://<svc>:" (with port) and
# "http://<svc>/" (port-less).
BARE_SERVICE_URL_PATTERN := http://bff:\|http://bff/\|http://llama-server:\|http://llama-server/\|http://guardrails:\|http://guardrails/\|http://sdg-teacher:\|http://sdg-teacher/\|http://embedding-vllm:\|http://embedding-vllm/
# cpu = vLLM CPU + KServe (chart default); gpu = -f chart/values-gpu.yaml;
# cpu-dev = self-serve llama.cpp (-f chart/values-dev.yaml, no operators).
SERVING_DEVICE ?= cpu
# GGUF served on the cpu-dev path. Setting MODEL_URL swaps the served
# model: modelPath and the MLflow registry name derive from the URL's
# filename. MODEL_NAME overrides the derived name.
MODEL_URL ?=
MODEL_NAME ?= $(basename $(notdir $(MODEL_URL)))
# -- Served model identity for the smoke tests (chart value
# serving.modelId). Only its short name is used, in /v1/checks bodies
# (nemoguardrails requires a model field; the value itself is unused, so
# any string passes).
MODEL_ID ?= openai/gpt-oss-20b
MODEL_SHORT_NAME ?= $(notdir $(MODEL_ID))
SERVING_CHECKPOINT_URI ?=
# -- GSMA corpus fetch knobs (chart values corpus.gsma.*), wired from .env
# so setting them there actually changes the seed job: GSMA_ENABLED=true
# flips corpus.gsma.enabled (the chart default is false); the rest
# override the chart defaults for the fetch. Empty = flag not passed, the
# chart default applies.
GSMA_ENABLED ?= false
GSMA_SOURCES ?=
GSMA_PER_SOURCE ?=
GSMA_3GPP_RELEASE ?=
CREATE_NAMESPACE ?= --create-namespace
# Helm waits synchronously on post-install hooks; 30m covers the CPU/GPU
# bootstrap/seed jobs. The SDG hook budget is 4h+ (deploy-sdg overrides).
HELM_TIMEOUT ?= 30m
SDG_HELM_TIMEOUT ?= 4h30m

# -- Chat smoke budget (seconds); keep >= bff.modelTimeoutSeconds so the
# smoke does not cut the stream before the BFF's own model timeout.
CHAT_SMOKE_TIMEOUT ?= 300

# -- Guardrails smoke budget (seconds); only bounds a hung port-forward.
GUARDRAILS_SMOKE_TIMEOUT ?= 30
# -- How long make evals-in-cluster waits for the eval Job to reach a
# terminal condition. Keep above evals.job.activeDeadlineSeconds so a
# wedged leg flips to Failed first, and the wait reports it, not a timeout.
EVAL_JOB_WAIT ?= 185m
# -- Per-leg toggles for the in-cluster eval Job (chart values
# evals.job.mcq.enabled / evals.job.ragas.enabled).
EVAL_MCQ_ENABLED ?= true
EVAL_RAGAS_ENABLED ?= true
# -- Run the judge leg in the in-cluster eval Job (chart value
# evals.job.judge.enabled). With either composite leg disabled, the judge
# leg must stay enabled (the chart refuses to render otherwise).
EVAL_JUDGE_ENABLED ?= true
# -- Judge endpoint overrides for evals-in-cluster (chart values
# evals.job.judge.*). Empty = self-judging by the deployed model server;
# set all three to point at an external OpenAI-compatible endpoint.
EVAL_JUDGE_URL ?=
EVAL_JUDGE_MODEL ?=
EVAL_JUDGE_API_KEY ?=
# -- Judge smoke-run subset (chart values evals.job.judge.sample.*):
# randomly sample N questions per fixture set, seeded for reproducible
# reruns. 0 = judge every fixture (the gating default).
EVAL_JUDGE_SAMPLE_QUESTIONS ?= 0
EVAL_JUDGE_SAMPLE_OFF_TOPIC ?= 0
EVAL_JUDGE_SAMPLE_CONTRAST ?= 0
EVAL_JUDGE_SAMPLE_SEED ?= 0
# DSPA name (chart values pipelines.name) — the run-pod service account
# and the ds-pipeline Route are named after it.
PIPELINES_NAME ?= noka-pipelines


PY_PACKAGES := packages/api packages/bootstrap packages/common packages/evals packages/osft-trainer packages/pipeline
UI_PACKAGE := noka-ui
# Application images built/pushed together (the chart references them all).
APP_IMAGES := noka-bff noka-ui noka-bootstrap noka-llama-server noka-guardrails noka-evals
# OSFT trainer image, separate from APP_IMAGES: the torch image is huge and
# only the fine-tuning TrainJob needs it. CI publishes it via the
# path-filtered build-osft-images / push-osft-images contract.
OSFT_IMAGES := noka-osft-trainer

.PHONY: setup lint fmt test typecheck dev dev-api dev-ui bff-env-wiring-guard containers-build containers-build-api containers-build-ui containers-build-bootstrap containers-build-llama-server containers-build-evals containers-build-osft containers-push-osft dockerignore-guard clean helm-dep helm-lint helm-template helm-env-wiring-guard helm-guard-render deploy deploy-sdg undeploy verify-deploy dev-compose version build-all-images push-all-images build-osft-images push-osft-images push-images build-and-deploy helm-install-test test-short-e2e evals-in-cluster pipelines-compile pipeline-run

## setup: install all dependencies (uv for Python, pnpm for the UI)
setup:
# One uv workspace (root pyproject.toml) shares a single uv.lock and a
# single root .venv across all Python packages: --all-packages installs
# every member plus its dev group. The sdg extra is installed in dev/CI
# too, not just the image: the SDG tests resolve the real bundled flows
# against the locked sdg_hub (bootstrap is the only member defining it).
	uv sync --all-packages --extra sdg
	pnpm install

.PHONY: up preflight chat-smoke

up preflight chat-smoke: export NOKA_ENV_FILE := $(value ENV_FILE)
ifeq ($(origin NAMESPACE),command line)
up preflight chat-smoke: export NOKA_NAMESPACE_OVERRIDE := $(value NAMESPACE)
endif
up: export NOKA_CONTAINER_TOOL := $(CONTAINER_TOOL)

## up: reconcile deployment, wait for verified serving and print the chatbot URL
up:
	uv run --package noka-pipeline python -m noka_cli up $(if $(filter 1,$(RETRY_FAILED)),--retry-failed)

## preflight: validate the selected deployment profile and its cluster capabilities
preflight:
	uv run --package noka-pipeline python -m noka_cli preflight

## chat-smoke: check the existing chatbot answers the hotel Wi-Fi support question
chat-smoke:
	uv run --package noka-pipeline python -m noka_cli chat-smoke

## lint: ruff (Python) + eslint (UI)
lint:
	$(MAKE) --no-print-directory dockerignore-guard
	@for pkg in $(PY_PACKAGES); do \
		echo ">> ruff check $$pkg"; \
		(cd $$pkg && uv run ruff check src tests) || exit 1; \
		echo ">> ruff format --check $$pkg"; \
		(cd $$pkg && uv run ruff format --check src tests) || exit 1; \
	done
	pnpm lint

## typecheck: TypeScript compile check
typecheck:
	pnpm typecheck

## fmt: ruff format (Python) + prettier (UI)
fmt:
	@for pkg in $(PY_PACKAGES); do \
		echo ">> ruff format $$pkg"; \
		(cd $$pkg && uv run ruff format src tests) || exit 1; \
	done
	pnpm format

## test: pytest (Python) + vitest (UI)
test:
	@for pkg in $(PY_PACKAGES); do \
		echo ">> pytest $$pkg"; \
		case $$pkg in packages/evals) set -- --group evalhub ;; *) set -- ;; esac; \
		(cd $$pkg && uv run "$$@" pytest) || exit 1; \
	done
	pnpm test

# ── .env → dev-api (BFF) wiring ──────────────────────────────────────
# packages/api's pydantic Settings reads the process environment only,
# so BFF variables set in .env must be exported for `make dev-api` to
# see them (pre-#70 the README had users source .env manually). Same
# target-specific-export pattern as evals-in-cluster. Each export is
# guarded on a non-empty value: a variable left unset (or empty) in .env
# must stay unset in the environment — pydantic treats an empty-string
# env var as an explicit override, and MODEL_TIMEOUT_SECONDS= fails
# Settings validation outright.
ifneq ($(strip $(OGX_BASE_URL)),)
dev-api: private export OGX_BASE_URL := $(OGX_BASE_URL)
endif
ifneq ($(strip $(OGX_MODEL)),)
dev-api: private export OGX_MODEL := $(OGX_MODEL)
endif
ifneq ($(strip $(OGX_VECTOR_STORE_NAME)),)
dev-api: private export OGX_VECTOR_STORE_NAME := $(OGX_VECTOR_STORE_NAME)
endif
ifneq ($(strip $(OGX_VECTOR_STORE_ID)),)
dev-api: private export OGX_VECTOR_STORE_ID := $(OGX_VECTOR_STORE_ID)
endif
ifneq ($(strip $(OGX_VECTOR_STORE_TTL_SECONDS)),)
dev-api: private export OGX_VECTOR_STORE_TTL_SECONDS := $(OGX_VECTOR_STORE_TTL_SECONDS)
endif
ifneq ($(strip $(OGX_API_KEY)),)
dev-api: private export OGX_API_KEY := $(OGX_API_KEY)
endif
ifneq ($(strip $(MODEL_TIMEOUT_SECONDS)),)
dev-api: private export MODEL_TIMEOUT_SECONDS := $(MODEL_TIMEOUT_SECONDS)
endif
ifneq ($(strip $(CORS_ORIGINS)),)
dev-api: private export CORS_ORIGINS := $(CORS_ORIGINS)
endif

# The command dev-api runs inside packages/api; bff-env-wiring-guard
# swaps it for an environment dump to assert the export path above.
BFF_DEV_CMD ?= uv run uvicorn noka_bff:app --reload --host 0.0.0.0 --port 8000

## dev-api: run the BFF locally (http://localhost:8000)
dev-api:
	cd packages/api && $(BFF_DEV_CMD)

## dev-ui: run the chat UI dev server (http://localhost:5173)
dev-ui:
	pnpm dev

## dev: run BFF + UI together
dev:
	@trap 'kill 0' INT TERM; \
	$(MAKE) dev-api & \
	$(MAKE) dev-ui & \
	wait

## containers-build: build all application images
containers-build: dockerignore-guard containers-build-api containers-build-ui containers-build-bootstrap containers-build-llama-server containers-build-guardrails containers-build-evals

## dockerignore-guard: assert .dockerignore keeps local state out of image
## build contexts. The UI Containerfile does a broad `COPY packages/ui
## packages/ui`; without this file a stale local packages/ui/node_modules
## (pnpm symlinks into the developer machine's .pnpm layout) shadowed the
## image's own pnpm install and broke the UI build with TS2688 (vite/client).
dockerignore-guard:
	@test -f .dockerignore \
		|| { echo "dockerignore-guard FAILED: .dockerignore is missing — local node_modules/.venv leak into build contexts"; exit 1; }
	@for pattern in '**/node_modules' '**/.venv' '.git'; do \
		grep -qxF "$$pattern" .dockerignore \
			|| { echo "dockerignore-guard FAILED: .dockerignore no longer excludes $$pattern"; exit 1; }; \
	done
	@echo "dockerignore verified (local node_modules/.venv/.git stay out of every image build context)"

## version: print the release version (chart appVersion; CI image-tag source)
version:
	@awk -F'"' '/^appVersion:/ {print $$2}' chart/Chart.yaml

## build-all-images: CI contract — build all images at REGISTRY:VERSION
build-all-images:
	$(MAKE) containers-build IMAGE_REGISTRY=$(REGISTRY) IMAGE_TAG=$(VERSION)

## push-all-images: CI contract — push all images at REGISTRY:VERSION
push-all-images:
	@for img in $(APP_IMAGES); do \
		echo ">> push $(REGISTRY)/$$img:$(VERSION)"; \
		$(CONTAINER_TOOL) push $(PUSH_TLS_ARGS) $(REGISTRY)/$$img:$(VERSION) || exit 1; \
	done

## build-osft-images: CI contract — build the osft trainer image at
## REGISTRY:VERSION (path-filtered job in build-and-push.yaml).
build-osft-images:
	$(MAKE) containers-build-osft IMAGE_REGISTRY=$(REGISTRY) IMAGE_TAG=$(VERSION)

## push-osft-images: CI contract — push the osft trainer image at REGISTRY:VERSION
push-osft-images:
	@for img in $(OSFT_IMAGES); do \
		echo ">> push $(REGISTRY)/$$img:$(VERSION)"; \
		$(CONTAINER_TOOL) push $(PUSH_TLS_ARGS) $(REGISTRY)/$$img:$(VERSION) || exit 1; \
	done

containers-build-api:
	$(CONTAINER_TOOL) build -t $(IMAGE_REGISTRY)/noka-bff:$(IMAGE_TAG) -f packages/api/Containerfile .

# UI and bootstrap build from the repo root: the UI needs the pnpm workspace,
# the bootstrap image bakes in the corpus/ runbooks.
containers-build-ui:
	$(CONTAINER_TOOL) build -t $(IMAGE_REGISTRY)/noka-ui:$(IMAGE_TAG) -f packages/ui/Containerfile .

containers-build-bootstrap:
	$(CONTAINER_TOOL) build -t $(IMAGE_REGISTRY)/noka-bootstrap:$(IMAGE_TAG) -f packages/bootstrap/Containerfile .

# --platform is pinned: the Containerfile hardcodes x86-64 build flags
# (-DGGML_AVX2=ON), so an arm64 build (e.g. Apple Silicon) either fails or
# produces an unusable image. Emulated builds on arm64 hosts are slow but
# correct.
containers-build-llama-server:
	$(CONTAINER_TOOL) build --platform linux/amd64 -t $(IMAGE_REGISTRY)/noka-llama-server:$(IMAGE_TAG) -f serving/llama-server/Containerfile serving/llama-server

.PHONY: containers-build-guardrails
containers-build-guardrails:
	$(CONTAINER_TOOL) build -t $(IMAGE_REGISTRY)/noka-guardrails:$(IMAGE_TAG) -f serving/guardrails/Containerfile .

# OSFT trainer: built on demand for GPU clusters running the TrainJob;
# not part of containers-build (the torch image is huge). Same guards as
# the main containers-build path: dockerignore-guard (the build context
# is the repo root) and the amd64 platform pin (the train group's CUDA
# wheels are x86-64 builds).
containers-build-osft: dockerignore-guard
	$(CONTAINER_TOOL) build --platform linux/amd64 -t $(IMAGE_REGISTRY)/noka-osft-trainer:$(IMAGE_TAG) -f packages/osft-trainer/Containerfile .

## containers-push-osft: push the osft trainer image
containers-push-osft:
	$(CONTAINER_TOOL) push $(IMAGE_REGISTRY)/noka-osft-trainer:$(IMAGE_TAG)

# The eval image builds from the repo root like the bootstrap image: the
# eval Job's tasks/fixtures are baked in next to the runner venv.
containers-build-evals:
	$(CONTAINER_TOOL) build -t $(IMAGE_REGISTRY)/noka-evals:$(IMAGE_TAG) -f packages/evals/Containerfile .

## push-images: push all application images at IMAGE_REGISTRY:IMAGE_TAG
push-images:
	@for img in $(APP_IMAGES); do \
		echo ">> push $(IMAGE_REGISTRY)/$$img:$(IMAGE_TAG)"; \
		$(CONTAINER_TOOL) push $(IMAGE_REGISTRY)/$$img:$(IMAGE_TAG) || exit 1; \
	done

## build-and-deploy: build + push all images at the stable dev tag, then
## deploy the same tag (the chart rolls pods on every upgrade).
build-and-deploy:
	$(MAKE) containers-build
	$(MAKE) push-images
	$(MAKE) deploy

# ─── Helm / cluster deploy ─────────────────────────────────────────────
# Helm is the sole cluster install entry point; oc is used read-only by
# verify-deploy to discover route hosts.

GPU_VALUES := $(if $(filter gpu,$(SERVING_DEVICE)),-f chart/values-gpu.yaml,)
DEV_VALUES := $(if $(filter cpu-dev,$(SERVING_DEVICE)),-f chart/values-dev.yaml,)
# AUTH_ENABLED=true layers values-auth.yaml (OAuth proxy sidecar + serving
# gate open); the ogx-run-config checksum hashes the same flags array, so
# the checksum always matches the deployed values.
AUTH_VALUES := $(if $(filter true,$(AUTH_ENABLED)),-f chart/values-auth.yaml,)
DEVICE_VALUES := $(GPU_VALUES) $(DEV_VALUES) $(AUTH_VALUES)

# Value flags shared by deploy and the ogx-run-config checksum render:
# one definition so the checksum always hashes exactly the deployed
# values. Recursive (=) so expansion reflects the inputs' final values.
# helm --set splits values on commas: escape them here (and single-quote
# the flag below so the shell passes the backslashes through) and a
# comma-separated GSMA_SOURCES arrives intact.
# NO credential ever appears here: HF_TOKEN reaches the cluster as the
# hf-token Secret, created by the deploy recipe straight from the env
# var (see the hf-token-secret recipe) — a --set would leak it through
# ps aux, shell logs, and Helm release metadata.
comma := ,
GSMA_SOURCES_FOR_HELM = $(subst $(comma),\$(comma),$(GSMA_SOURCES))
HELM_VALUE_FLAGS = \
	--set global.imageRegistry=$(IMAGE_REGISTRY) \
	--set global.imageTag=$(IMAGE_TAG) \
	$(DEVICE_VALUES) \
	$(if $(MODEL_URL),--set serving.cpu.modelUrl=$(MODEL_URL) --set serving.cpu.modelPath=/artifacts/models/$(notdir $(MODEL_URL)),) \
	$(if $(MODEL_NAME),--set serving.cpu.modelRegistry.modelName=$(MODEL_NAME),) \
	$(if $(SERVING_CHECKPOINT_URI),--set-string serving.promotedCheckpointUri='$(SERVING_CHECKPOINT_URI)' --set llm-service.models.$(MODEL_SHORT_NAME).enabled=false,) \
	$(if $(filter true,$(GSMA_ENABLED)),--set corpus.gsma.enabled=true,) \
	$(if $(GSMA_SOURCES),--set corpus.gsma.sources='$(GSMA_SOURCES_FOR_HELM)',) \
	$(if $(GSMA_PER_SOURCE),--set corpus.gsma.perSource=$(GSMA_PER_SOURCE),) \
	$(if $(GSMA_3GPP_RELEASE),--set corpus.gsma.threeGppRelease=$(GSMA_3GPP_RELEASE),) \
	$(if $(OGX_WAIT_SECONDS),--set corpus.ogxWaitSeconds=$(OGX_WAIT_SECONDS),) \
	$(HELM_SET)

## helm-dep: refresh chart subchart dependencies (ai-architecture-charts)
helm-dep:
	helm dependency update chart/

## helm-lint: lint the chart for all serving paths (plus guardrails,
## pipelines, GSMA corpus fetching, and the in-cluster eval job on)
helm-lint: helm-dep
	helm lint chart/
	helm lint chart/ -f chart/values-gpu.yaml
	helm lint chart/ -f chart/values-dev.yaml
	helm lint chart/ -f chart/values-gpu.yaml -f chart/values-sdg.yaml
	helm lint chart/ --set guardrails.enabled=true
	helm lint chart/ --set pipelines.enabled=true
	helm lint chart/ --set corpus.gsma.enabled=true
	helm lint chart/ --set osft.enabled=true
	helm lint chart/ --set evals.job.enabled=true --set evals.job.runId=lint
	helm lint chart/ --set global.prefixedServiceNames=true

## helm-template: render manifests for all serving/feature paths and
## verify the OGX rollout checksum mechanism through the same script
## `make deploy` uses (must change with config content, render as an
## ogx-ai pod annotation).
helm-template: helm-dep
	helm template $(HELM_RELEASE) chart/ -n $(NAMESPACE) > /dev/null
	helm template $(HELM_RELEASE) chart/ -n $(NAMESPACE) -f chart/values-gpu.yaml > /dev/null
	helm template $(HELM_RELEASE) chart/ -n $(NAMESPACE) -f chart/values-dev.yaml > /dev/null
	# cpu-dev + modelUrl: the model-sync hook's single-file (GGUF) branch —
	# renders only with modelRegistry + mlflow enabled.
	helm template $(HELM_RELEASE) chart/ -n $(NAMESPACE) -f chart/values-dev.yaml --set serving.cpu.modelUrl=https://example.com/model.gguf > /dev/null
	helm template $(HELM_RELEASE) chart/ -n $(NAMESPACE) -f chart/values-gpu.yaml -f chart/values-sdg.yaml > /dev/null
	helm template $(HELM_RELEASE) chart/ -n $(NAMESPACE) --set guardrails.enabled=true > /dev/null
	@set -e; \
	GUARDRAILS="$$(helm template $(HELM_RELEASE) chart/ -n $(NAMESPACE) \
		--set guardrails.enabled=true --show-only templates/guardrails.yaml)"; \
	printf '%s\n' "$$GUARDRAILS" | grep -qx 'kind: Deployment'; \
	printf '%s\n' "$$GUARDRAILS" | grep -qx 'kind: Service'; \
	if printf '%s\n' "$$GUARDRAILS" | grep -qx 'kind: NemoGuardrails'; then exit 1; fi
	sh scripts/helm-reject.sh "guarded chat requires ogx-ai.route.enabled=false" \
		template $(HELM_RELEASE) chart/ -n $(NAMESPACE) --set guardrails.enabled=true --set ogx-ai.route.enabled=true
	helm template $(HELM_RELEASE) chart/ -n $(NAMESPACE) --set pipelines.enabled=true > /dev/null
	helm template $(HELM_RELEASE) chart/ -n $(NAMESPACE) --set corpus.gsma.enabled=true > /dev/null
	helm template $(HELM_RELEASE) chart/ -n $(NAMESPACE) --set osft.enabled=true > /dev/null
	helm template $(HELM_RELEASE) chart/ -n $(NAMESPACE) --set embedding.provider=vllm > /dev/null
	helm template $(HELM_RELEASE) chart/ -n $(NAMESPACE) --set evals.job.enabled=true --set evals.job.runId=ci > /dev/null
	helm template $(HELM_RELEASE) chart/ -n $(NAMESPACE) -f chart/values-dev.yaml --set evals.job.enabled=true --set evals.job.runId=ci > /dev/null
	helm template $(HELM_RELEASE) chart/ -n $(NAMESPACE) --set mlflow.rbac.create=false --set evals.job.enabled=true --set evals.job.runId=ci > /dev/null
	# Prefixed cpu-dev needs the ogx-ai url override (the values-dev.yaml
	# NOTE): the chart fails the render without it.
	helm template $(HELM_RELEASE) chart/ -n $(NAMESPACE) -f chart/values-dev.yaml --set global.prefixedServiceNames=true --set "ogx-ai.models.noka-llm.url=http://$(HELM_RELEASE)-llama-server:8080/v1" > /dev/null
	helm template $(HELM_RELEASE) chart/ -n $(NAMESPACE) -f chart/values-gpu.yaml -f chart/values-sdg.yaml --set global.prefixedServiceNames=true > /dev/null
	helm template $(HELM_RELEASE) chart/ -n $(NAMESPACE) --set guardrails.enabled=true --set global.prefixedServiceNames=true > /dev/null
	helm template $(HELM_RELEASE) chart/ -n $(NAMESPACE) --set pipelines.enabled=true --set global.prefixedServiceNames=true > /dev/null
	# The chatbot stops without a checkpoint and waits for its predictor with one.
	@set -e; \
	for component in bff ui; do \
		IDLE="$$(helm template $(HELM_RELEASE) chart/ -s templates/$$component.yaml)"; \
		echo "$$IDLE" | grep -q '^  replicas: 0$$'; \
		PROMOTED="$$(helm template $(HELM_RELEASE) chart/ -f chart/values-gpu.yaml \
			--set-string serving.promotedCheckpointUri=s3://artifacts/models/openai/gpt-oss-20b/osft/ci \
			--set llm-service.models.gpt-oss-20b.enabled=false -s templates/$$component.yaml)"; \
		echo "$$PROMOTED" | grep -q '^  replicas: 1$$'; \
		echo "$$PROMOTED" | grep -q 'name: wait-for-promoted-predictor'; \
	done
	# Negative paths: the eval-job template's `fail` guards must reject an
	# enabled job without a runId or without the MLflow it logs to. Each
	# rejection is asserted through scripts/helm-reject.sh, which greps
	# stderr for the guard's own message — an unrelated render regression
	# under the same --set combo cannot make the checks pass vacuously.
	sh scripts/helm-reject.sh "evals.job.runId must be set when evals.job.enabled=true" \
		template $(HELM_RELEASE) chart/ -n $(NAMESPACE) --set evals.job.enabled=true
	sh scripts/helm-reject.sh "evals.job.enabled requires mlflow.enabled=true" \
		template $(HELM_RELEASE) chart/ -n $(NAMESPACE) --set evals.job.enabled=true --set evals.job.runId=ci --set mlflow.enabled=false
	# Negative paths: passthrough TLS and an empty --base-model must fail
	# the render, not deploy and fail later.
	sh scripts/helm-reject.sh "insecureEdgeTerminationPolicy is only valid with edge/reencrypt" \
		template $(HELM_RELEASE) chart/ -n $(NAMESPACE) --set ui.route.tls.termination=passthrough
	# Positive path: passthrough with insecureEdgeTerminationPolicy
	# explicitly unset must still render (the guard rejects only the
	# combo) — catches an over-broad guard rejecting all passthrough.
	helm template $(HELM_RELEASE) chart/ -n $(NAMESPACE) --set ui.route.tls.termination=passthrough --set ui.route.tls.insecureEdgeTerminationPolicy=null > /dev/null
	sh scripts/helm-reject.sh "osft: --base-model would render empty" \
		template $(HELM_RELEASE) chart/ -n $(NAMESPACE) --set ogx-ai.enabled=false --set osft.enabled=true --set serving.modelId=""
	# Kind-level discovery is explicit in offline renders. Test serve-only,
	# the complete operator path, and every missing API independently.
	@set -e; \
	APIS='trainer.kubeflow.org/v1alpha1/TrainJob trainer.kubeflow.org/v1alpha1/TrainingRuntime datasciencepipelinesapplications.opendatahub.io/v1/DataSciencePipelinesApplication pipelines.kubeflow.org/v2beta1/Pipeline pipelines.kubeflow.org/v2beta1/PipelineVersion'; \
	ALL_APIS="$$(printf '%s\n' $$APIS | paste -sd, -)"; \
	helm template $(HELM_RELEASE) chart/ -n $(NAMESPACE) --api-versions v1/Namespace >/dev/null; \
	helm template $(HELM_RELEASE) chart/ -n $(NAMESPACE) --set osft.enabled=true \
		--api-versions trainer.kubeflow.org/v1alpha1/TrainJob >/dev/null; \
	helm template $(HELM_RELEASE) chart/ -n $(NAMESPACE) --set osft.enabled=true --set osft.trainJob.enabled=false \
		--api-versions "v1/Namespace,trainer.kubeflow.org/v1alpha1/TrainingRuntime" >/dev/null; \
	RUNTIME="$$(helm template $(HELM_RELEASE) chart/ -n $(NAMESPACE) --set pipelines.enabled=true \
		--api-versions "v1/Namespace,$$ALL_APIS" -s templates/osft-trainingruntime.yaml)"; \
	printf '%s\n' "$$RUNTIME" | grep -q '^kind: TrainingRuntime$$'; \
	for missing_api in $$APIS; do \
		AVAILABLE="$$(printf '%s\n' $$APIS | grep -Fvx "$$missing_api" | paste -sd, -)"; \
		sh scripts/helm-reject.sh "Cluster does not serve $$missing_api" \
			template $(HELM_RELEASE) chart/ -n $(NAMESPACE) --set pipelines.enabled=true \
			--api-versions "v1/Namespace,kubeflow.org/v1/PyTorchJob,$$AVAILABLE"; \
	done; \
	echo "Trainer and DSPA API discovery verified"
	# Model-swap consistency guards: changing serving.modelId without
	# repointing ogx-ai.models.noka-llm.url or recompiling the pipeline
	# manifest must fail the render (otherwise the OGX pod hangs on the
	# stale predictor URL and the pipeline trains the previous model).
	sh scripts/helm-reject.sh "names an llm-service predictor" \
		template $(HELM_RELEASE) chart/ -n $(NAMESPACE) --set serving.modelId=org/test-model
	# ogx guard heuristics: the URL-shape match goes through the host's
	# first DNS label, so FQDN/scheme-less/port-less spellings cannot
	# bypass it while custom external -vllm hosts still pass on any port.
	sh scripts/helm-reject.sh "names an llm-service predictor" \
		template $(HELM_RELEASE) chart/ -n $(NAMESPACE) --set serving.modelId=org/test-model --set-string ogx-ai.models.noka-llm.url=http://gpt-oss-20b-vllm.default.svc.cluster.local:80/v1
	sh scripts/helm-reject.sh "names an llm-service predictor" \
		template $(HELM_RELEASE) chart/ -n $(NAMESPACE) --set serving.modelId=org/test-model --set-string ogx-ai.models.noka-llm.url=gpt-oss-20b-vllm:80/v1
	sh scripts/helm-reject.sh "names an llm-service predictor" \
		template $(HELM_RELEASE) chart/ -n $(NAMESPACE) --set serving.modelId=org/test-model --set-string ogx-ai.models.noka-llm.url=http://gpt-oss-20b-vllm/v1
	# A non-80 port kills the port disjunct, so this case makes the
	# chart-rendered-predictor match solely load-bearing; conversely a
	# predictor name the chart does not render (renamed models key) makes
	# the no-port disjunct solely load-bearing.
	sh scripts/helm-reject.sh "names an llm-service predictor" \
		template $(HELM_RELEASE) chart/ -n $(NAMESPACE) --set serving.modelId=org/test-model --set-string ogx-ai.models.noka-llm.url=http://gpt-oss-20b-vllm:8080/v1
	sh scripts/helm-reject.sh "names an llm-service predictor" \
		template $(HELM_RELEASE) chart/ -n $(NAMESPACE) --set-string ogx-ai.models.noka-llm.url=http://old-model-vllm/v1
	if ! helm template $(HELM_RELEASE) chart/ -n $(NAMESPACE) --set-string ogx-ai.models.noka-llm.url=http://shared-vllm:8000/v1 >/dev/null 2>&1; then \
		echo "helm-template FAILED: a custom external -vllm endpoint must pass the ogx guard"; exit 1; fi
	if ! helm template $(HELM_RELEASE) chart/ -n $(NAMESPACE) --set-string ogx-ai.models.noka-llm.url=http://shared-vllm.mycompany.com/v1 >/dev/null 2>&1; then \
		echo "helm-template FAILED: an external port-80 -vllm endpoint must pass the ogx guard"; exit 1; fi
	sh scripts/helm-reject.sh "does not match the manifest's checkpoint prefix" \
		template $(HELM_RELEASE) chart/ -n $(NAMESPACE) --set ogx-ai.enabled=false --set pipelines.enabled=true --set serving.modelId=org/test-model
	# Pipeline manifest guard anchor: a model id that is a substring of
	# the old one must still be rejected (anchored checkpoint-prefix check).
	sh scripts/helm-reject.sh "does not match the manifest's checkpoint prefix" \
		template $(HELM_RELEASE) chart/ -n $(NAMESPACE) --set ogx-ai.enabled=false --set pipelines.enabled=true --set serving.modelId=gpt-oss-20b
	# Pipeline name guard: the KFP name is compile-baked, so a deploy-time
	# pipelines.pipelineName override diverging from the compiled manifest
	# must fail the render; one matching the baked name must pass (guards
	# against an over-tight guard rejecting every override).
	if helm template $(HELM_RELEASE) chart/ -n $(NAMESPACE) --set pipelines.enabled=true --set pipelines.pipelineName=wrong-name >/dev/null 2>&1; then \
		echo "helm-template FAILED: a pipelines.pipelineName override diverging from the compiled manifest must be rejected"; exit 1; fi
	if ! helm template $(HELM_RELEASE) chart/ -n $(NAMESPACE) --set pipelines.enabled=true --set pipelines.pipelineName=noka-fine-tuning >/dev/null 2>&1; then \
		echo "helm-template FAILED: a pipelines.pipelineName override matching the compiled manifest must pass the guard"; exit 1; fi
	# Pipeline manifest embedding guard: a deploy-time embedding.provider/
	# modelId override that skips `make pipelines-compile` deploys a
	# pipeline whose eval leg embeds with — or, after a provider swap,
	# cannot resolve — the stale baked model at runtime; both divergence
	# shapes must fail the render.
	sh scripts/helm-reject.sh "does not match the manifest's EVAL_EMBEDDING_MODEL" \
		template $(HELM_RELEASE) chart/ -n $(NAMESPACE) --set pipelines.enabled=true --set embedding.provider=vllm
	sh scripts/helm-reject.sh "does not match the manifest's EVAL_EMBEDDING_MODEL" \
		template $(HELM_RELEASE) chart/ -n $(NAMESPACE) --set pipelines.enabled=true --set-string embedding.modelId=farbodtavakkoli/OTel-Embedding-600M
	if ! helm template $(HELM_RELEASE) chart/ -n $(NAMESPACE) --set pipelines.enabled=true --set-string embedding.modelId=farbodtavakkoli/OTel-Embedding-109M >/dev/null 2>&1; then \
		echo "helm-template FAILED: an embedding.modelId override matching the compiled manifest must pass the guard"; exit 1; fi
	# Prefixed pipeline manifest: the compiled manifest's baked bare
	# sdg-teacher URL must come out release-prefixed (asserted here
	# because the cpu-dev prefixed render below sets embedding.provider
	# =vllm, which the embedding guard above now rejects without a
	# recompile — pipelines can no longer ride along in that render).
	PIPELINES_PREFIXED="$$(helm template $(HELM_RELEASE) chart/ -n $(NAMESPACE) \
		--set pipelines.enabled=true --set global.prefixedServiceNames=true)"; \
	echo "$$PIPELINES_PREFIXED" | grep -q "value: http://$(HELM_RELEASE)-sdg-teacher:80/v1" \
		|| { echo "helm-template FAILED: pipeline manifest sdg-teacher URL not release-prefixed"; exit 1; }; \
	if echo "$$PIPELINES_PREFIXED" | grep -q "http://sdg-teacher:"; then \
		echo "helm-template FAILED: bare sdg-teacher URL left in the prefixed pipeline manifest render"; exit 1; fi
	# Positive path: the guardrails-config main model and the BFF's check
	# model must both follow serving.modelId's short name.
	MODEL_SWAP="$$(helm template $(HELM_RELEASE) chart/ -n $(NAMESPACE) --set ogx-ai.enabled=false \
		--set guardrails.enabled=true --set serving.modelId=org/test-model)"; \
	test -n "$$MODEL_SWAP" \
		|| { echo "helm-template FAILED: model-swap positive render failed"; exit 1; }; \
	echo "$$MODEL_SWAP" | grep -q "model: test-model$$" \
		|| { echo "helm-template FAILED: guardrails config main model does not follow serving.modelId"; exit 1; }; \
	echo "$$MODEL_SWAP" | grep -A1 "name: GUARDRAILS_CHECK_MODEL" | grep -q '"test-model"' \
		|| { echo "helm-template FAILED: BFF GUARDRAILS_CHECK_MODEL does not follow serving.modelId"; exit 1; }; \
	echo "$$MODEL_SWAP" | grep -q '"http://test-model-vllm:80/health"' \
		|| { echo "helm-template FAILED: BFF MODEL_HEALTH_URL does not follow serving.modelId"; exit 1; }; \
	echo "model-swap guards verified (stale ogx url / stale pipeline manifest rejected; guardrails + BFF check model + BFF health URL follow serving.modelId)"
	# osft.baseModel precedence: an explicit osft.baseModel must win over
	# a set serving.modelId.
	OSFT_BASE="$$(helm template $(HELM_RELEASE) chart/ -n $(NAMESPACE) --set ogx-ai.enabled=false \
		--set osft.enabled=true --set osft.baseModel=org/explicit-base --set serving.modelId=org/test-model)"; \
	echo "$$OSFT_BASE" | grep -q -- "--base-model=org/explicit-base" \
		|| { echo "helm-template FAILED: explicit osft.baseModel must win over a set serving.modelId"; exit 1; }; \
	if echo "$$OSFT_BASE" | grep -q -- "--base-model=org/test-model"; then \
		echo "helm-template FAILED: serving.modelId leaked into --base-model despite an explicit osft.baseModel"; exit 1; fi; \
	echo "osft base-model precedence verified (explicit osft.baseModel wins over a set serving.modelId)"
	# Swapped-model cpu-dev render: the derived GGUF path must follow
	# serving.modelId on the llama.cpp path too.
	CPU_DEV_SWAP="$$(helm template $(HELM_RELEASE) chart/ -n $(NAMESPACE) -f chart/values-dev.yaml --set serving.modelId=org/test-model)"; \
	echo "$$CPU_DEV_SWAP" | grep -q "/artifacts/models/test-model.gguf" \
		|| { echo "helm-template FAILED: cpu-dev GGUF path does not follow serving.modelId"; exit 1; }; \
	echo "cpu-dev swapped-model render verified (derived GGUF path follows serving.modelId)"
	# Embedding provider plumbing: the default (inline) render registers
	# the OTel model under sentence-transformers with its dimension, wires
	# the same identifier into the seed job, and renders NO embedding-vllm
	# workload; the vllm render swaps the OGX provider registration, the
	# seed identifier, and renders the pooling Deployment whose
	# --runner/--served-model-name follow embedding.modelId.
	@set -e; \
	EMBED_INLINE="$$(helm template $(HELM_RELEASE) chart/ -n $(NAMESPACE))"; \
	echo "$$EMBED_INLINE" | grep -q 'model_id: farbodtavakkoli/OTel-Embedding-109M' \
		|| { echo "helm-template FAILED: default embedding model not in the ogx run-config"; exit 1; }; \
	echo "$$EMBED_INLINE" | grep -q 'provider_id: sentence-transformers' \
		|| { echo "helm-template FAILED: inline default must register the embedding under sentence-transformers"; exit 1; }; \
	echo "$$EMBED_INLINE" | grep -q 'model_type: embedding' \
		|| { echo "helm-template FAILED: embedding model not registered with model_type embedding"; exit 1; }; \
	echo "$$EMBED_INLINE" | grep -q 'embedding_dimension: 768' \
		|| { echo "helm-template FAILED: embedding registration missing the dimension metadata"; exit 1; }; \
	echo "$$EMBED_INLINE" | grep -q 'sentence-transformers/farbodtavakkoli/OTel-Embedding-109M' \
		|| { echo "helm-template FAILED: seed job EMBEDDING_MODEL not derived from the embedding values"; exit 1; }; \
	if echo "$$EMBED_INLINE" | grep -q 'app: embedding-vllm'; then \
		echo "helm-template FAILED: embedding-vllm workload rendered while embedding.provider is inline"; exit 1; fi; \
	EMBED_VLLM_CFG="$$(helm template $(HELM_RELEASE) chart/ -n $(NAMESPACE) --set embedding.provider=vllm \
		--set-string embedding.modelId=farbodtavakkoli/OTel-Embedding-600M --set embedding.dimension=1024 \
		-s templates/ogx-run-config.yaml -s templates/seed.yaml)"; \
	echo "$$EMBED_VLLM_CFG" | grep -q 'provider_id: embedding-vllm' \
		|| { echo "helm-template FAILED: vllm render must register the embedding under embedding-vllm"; exit 1; }; \
	echo "$$EMBED_VLLM_CFG" | grep -q 'base_url: http://embedding-vllm:80/v1' \
		|| { echo "helm-template FAILED: vllm render must point OGX at the embedding-vllm Service"; exit 1; }; \
	echo "$$EMBED_VLLM_CFG" | grep -q 'embedding_dimension: 1024' \
		|| { echo "helm-template FAILED: embedding dimension does not follow embedding.dimension"; exit 1; }; \
	echo "$$EMBED_VLLM_CFG" | grep -q 'embedding-vllm/farbodtavakkoli/OTel-Embedding-600M' \
		|| { echo "helm-template FAILED: seed job EMBEDDING_MODEL not provider-prefixed on the vllm path"; exit 1; }; \
	if echo "$$EMBED_VLLM_CFG" | grep -q 'inline::sentence-transformers'; then \
		echo "helm-template FAILED: inline embedding provider rendered while embedding.provider is vllm"; exit 1; fi; \
	EMBED_VLLM_SVC="$$(helm template $(HELM_RELEASE) chart/ -n $(NAMESPACE) --set embedding.provider=vllm \
		--set-string embedding.modelId=farbodtavakkoli/OTel-Embedding-600M --set embedding.dimension=1024 \
		-s templates/embedding-vllm.yaml)"; \
	echo "$$EMBED_VLLM_SVC" | grep -A1 -- '- --runner' | grep -q 'pooling' \
		|| { echo "helm-template FAILED: embedding-vllm not started with --runner pooling"; exit 1; }; \
	echo "$$EMBED_VLLM_SVC" | grep -A1 -- '- --served-model-name' | grep -q 'farbodtavakkoli/OTel-Embedding-600M' \
		|| { echo "helm-template FAILED: embedding-vllm --served-model-name does not follow embedding.modelId"; exit 1; }; \
	echo "embedding provider verified (inline default registers OTel-109M with no extra workload; vllm render swaps provider, seed identifier, and pooling Deployment)"
	# Negative paths: a typo'd embedding.provider would render with no
	# embedding server (OGX registration swallows provider listing
	# errors), and a non-positive dimension would reach pgvector as a
	# column width.
	sh scripts/helm-reject.sh "embedding.provider must be" \
		template $(HELM_RELEASE) chart/ -n $(NAMESPACE) --set embedding.provider=tei
	sh scripts/helm-reject.sh "embedding.dimension must be a positive integer" \
		template $(HELM_RELEASE) chart/ -n $(NAMESPACE) --set embedding.dimension=0
	sh scripts/helm-reject.sh "embedding.dimension must be a positive integer" \
		template $(HELM_RELEASE) chart/ -n $(NAMESPACE) --set-string embedding.dimension=wide
	# GPU+SDG render: the teacher needs a Memory-backed /dev/shm (NCCL
	# TP=2 crashes on the 64 MiB default), the overlay's nodeSelector must
	# reach the Deployment, and the sdg Job needs HOME/HF_HOME on /tmp for
	# arbitrary UIDs.
	@set -e; \
	SDG_TEACHER="$$(helm template $(HELM_RELEASE) chart/ -n $(NAMESPACE) -f chart/values-gpu.yaml -f chart/values-sdg.yaml -s templates/sdg-teacher.yaml)"; \
	echo "$$SDG_TEACHER" | grep -q 'mountPath: /dev/shm' \
		|| { echo "helm-template FAILED: sdg-teacher /dev/shm mount missing"; exit 1; }; \
	echo "$$SDG_TEACHER" | grep -A3 '^        - name: shm$$' | grep -q 'medium: Memory' \
		|| { echo "helm-template FAILED: sdg-teacher shm volume is not Memory-backed"; exit 1; }; \
	echo "$$SDG_TEACHER" | grep -q 'nvidia.com/gpu.product: NVIDIA-L40S' \
		|| { echo "helm-template FAILED: sdg-teacher nodeSelector not rendered from the GPU+SDG overlay"; exit 1; }; \
	SDG_JOB="$$(helm template $(HELM_RELEASE) chart/ -n $(NAMESPACE) -f chart/values-gpu.yaml -f chart/values-sdg.yaml -s templates/sdg.yaml)"; \
	echo "$$SDG_JOB" | grep -A1 'name: HOME' | grep -q 'value: /tmp' \
		|| { echo "helm-template FAILED: sdg Job HOME env missing or not /tmp"; exit 1; }; \
	echo "$$SDG_JOB" | grep -A1 'name: HF_HOME' | grep -q 'value: /tmp' \
		|| { echo "helm-template FAILED: sdg Job HF_HOME env missing or not under /tmp"; exit 1; }; \
	echo "$$SDG_TEACHER" | grep -q 'runAsNonRoot: true' \
		|| { echo "helm-template FAILED: sdg-teacher missing container securityContext"; exit 1; }; \
	echo "$$SDG_JOB" | grep -q 'runAsNonRoot: true' \
		|| { echo "helm-template FAILED: sdg Job missing container securityContext"; exit 1; }; \
	# The teacher deliberately carries NO helm-revision annotation (see \
	# sdg-teacher.yaml): every upgrade — including unrelated ones like \
	# `make evals-in-cluster` — must not recycle the ~60GB 2-GPU teacher. \
	# The trailing backslashes keep these comment lines inside the same \
	# shell as the SDG_TEACHER assignment — without them make splits the \
	# recipe at each newline and the guard below greps an unset variable \
	# (the exact hazard the NOTE above helm-env-wiring-guard documents). \
	# The comment in sdg-teacher.yaml is a non-rendered {{/* */}} block, \
	# so the rendered manifest carries no literal noka.io/helm-revision \
	# string for this grep to false-fail on. \
	if echo "$$SDG_TEACHER" | grep -q 'noka.io/helm-revision'; then \
		echo "helm-template FAILED: sdg-teacher still rolls on every helm upgrade (helm-revision annotation present)"; exit 1; fi; \
	echo "gpu+sdg render verified (teacher /dev/shm Memory mount + nodeSelector + securityContext + no upgrade-recycle annotation, sdg Job HOME/HF_HOME + securityContext)"
	# Secrets hygiene + securityContext (APPENG-7180): every parent
	# workload declares the restricted-profile container securityContext;
	# no huggingface-secret with an EMPTY HF_TOKEN is committed (it broke
	# anonymous pulls); the ServingRuntime reads the shared hf-token
	# Secret optionally; Helm rejects inline credentials; and the app
	# pods keep the same-tag rollout annotation.
	@set -e; \
	for tpl in bff ui bootstrap seed model-sync test-model-access; do \
		DOC="$$(helm template $(HELM_RELEASE) chart/ -n $(NAMESPACE) -s templates/$$tpl.yaml)"; \
		test -n "$$DOC" \
			|| { echo "helm-template FAILED: templates/$$tpl.yaml rendered empty"; exit 1; }; \
		echo "$$DOC" | grep -q 'allowPrivilegeEscalation: false' \
			|| { echo "helm-template FAILED: $$tpl missing allowPrivilegeEscalation: false"; exit 1; }; \
		echo "$$DOC" | grep -q 'runAsNonRoot: true' \
			|| { echo "helm-template FAILED: $$tpl missing runAsNonRoot: true"; exit 1; }; \
	done; \
	for tpl_extra in "llama-server:-f chart/values-dev.yaml" "eval-job:--set evals.job.enabled=true --set evals.job.runId=ci" "osft-trainingruntime:--set osft.enabled=true" "embedding-vllm:--set embedding.provider=vllm"; do \
		tpl="$${tpl_extra%%:*}"; flags="$${tpl_extra#*:}"; \
		DOC="$$(helm template $(HELM_RELEASE) chart/ -n $(NAMESPACE) $$flags -s templates/$$tpl.yaml)"; \
		test -n "$$DOC" \
			|| { echo "helm-template FAILED: templates/$$tpl.yaml rendered empty ($$flags)"; exit 1; }; \
		echo "$$DOC" | grep -q 'allowPrivilegeEscalation: false' \
			|| { echo "helm-template FAILED: $$tpl missing allowPrivilegeEscalation: false"; exit 1; }; \
		echo "$$DOC" | grep -q 'runAsNonRoot: true' \
			|| { echo "helm-template FAILED: $$tpl missing runAsNonRoot: true"; exit 1; }; \
	done; \
	CPU_RENDER="$$(helm template $(HELM_RELEASE) chart/ -n $(NAMESPACE))"; \
	if echo "$$CPU_RENDER" | grep -q 'huggingface-secret'; then \
		echo "helm-template FAILED: huggingface-secret still rendered (empty HF_TOKEN broke anonymous HuggingFace pulls)"; exit 1; fi; \
	RUNTIME="$$(helm template $(HELM_RELEASE) chart/ -n $(NAMESPACE) -s charts/llm-service/templates/serving-runtime.yaml)"; \
	echo "$$RUNTIME" | grep -A5 'name: HF_TOKEN' | grep -q 'name: hf-token' \
		|| { echo "helm-template FAILED: ServingRuntime does not reference the hf-token Secret"; exit 1; }; \
	echo "$$RUNTIME" | grep -A5 'name: HF_TOKEN' | grep -q 'optional: true' \
		|| { echo "helm-template FAILED: hf-token reference is not optional (absent Secret must mean anonymous access)"; exit 1; }; \
	echo "$$CPU_RENDER" | grep -q 'noka.io/helm-revision' \
		|| { echo "helm-template FAILED: app pods lost the same-tag rollout (helm-revision) annotation"; exit 1; }; \
	echo "secrets hygiene verified (restricted securityContext on all parent workloads; optional hf-token reference; app pods keep the rollout annotation)"
	sh scripts/helm-reject.sh "serving.hfToken is unsupported" \
		template $(HELM_RELEASE) chart/ -n $(NAMESPACE) --set serving.hfToken=hf-render-guard
	sh scripts/helm-reject.sh "evals.job.judge.apiKey is unsupported" \
		template $(HELM_RELEASE) chart/ -n $(NAMESPACE) --set evals.job.judge.apiKey=judge-render-guard
	sh scripts/helm-reject.sh "llm-service.secret.hf_token is unsupported" \
		template $(HELM_RELEASE) chart/ -n $(NAMESPACE) --set llm-service.secret.hf_token=hf-render-guard
	sh scripts/helm-reject.sh "ogx-ai.secrets is unsupported" \
		template $(HELM_RELEASE) chart/ -n $(NAMESPACE) --set ogx-ai.secrets.OGX_API_KEY=ogx-render-guard
	@set -e; \
	EVAL="$$(helm template $(HELM_RELEASE) chart/ -n $(NAMESPACE) -s templates/eval-job.yaml \
		--set evals.job.enabled=true --set evals.job.runId=secret-refs \
		--set serving.hfTokenSecret=existing-hf --set evals.job.judge.secretName=existing-judge)"; \
	echo "$$EVAL" | grep -A5 'name: HF_TOKEN' | grep -q 'name: "existing-hf"'; \
	echo "$$EVAL" | grep -A5 'name: EVAL_JUDGE_API_KEY' | grep -q 'name: "existing-judge"'; \
	OGX="$$(helm template $(HELM_RELEASE) chart/ -n $(NAMESPACE) --set 'ogx-ai.extraSecretRefs[0].name=existing-ogx')"; \
	echo "$$OGX" | grep -A1 'secretRef:' | grep -q 'name: existing-ogx'
	@set -e; \
	SHA_OFF="$$(sh scripts/ogx-run-config-checksum.sh $(HELM_RELEASE) chart/ $(NAMESPACE))"; \
	SHA_ON="$$(sh scripts/ogx-run-config-checksum.sh $(HELM_RELEASE) chart/ $(NAMESPACE) --set guardrails.enabled=true)"; \
	test -n "$$SHA_OFF" && test -n "$$SHA_ON" \
		|| { echo "helm-template FAILED: ogx-run-config checksum not produced (is ogx-ai enabled?)"; exit 1; }; \
	test "$$SHA_OFF" != "$$SHA_ON" \
		|| { echo "helm-template FAILED: ogx-run-config checksum unchanged when guardrails.enabled flips"; exit 1; }; \
	helm template $(HELM_RELEASE) chart/ -n $(NAMESPACE) --set guardrails.enabled=true \
		--set-string "ogx-ai.podAnnotations.noka\.io/ogx-run-config-checksum=$$SHA_ON" \
		| grep -q "noka.io/ogx-run-config-checksum: $$SHA_ON" \
		|| { echo "helm-template FAILED: ogx-run-config checksum annotation missing from the ogx-ai Deployment"; exit 1; }; \
	echo "chart renders cleanly (cpu + gpu + cpu-dev + sdg + guardrails + pipelines + gsma + osft + evals)"; \
	echo "ogx-run-config checksum verified (changes with config content, renders as ogx-ai pod annotation)"; \
	# The seed job attaches pre-chunked files with a static single-chunk
	# strategy (bootstrap ATTACH_CHUNKING_STRATEGY); the inline::auto
	# processor it flows through must not normalize whitespace either, or
	# the stored chunk text would drift from what was seeded.
	RUNCFG="$$(helm template $(HELM_RELEASE) chart/ -n $(NAMESPACE) -s templates/ogx-run-config.yaml)"; \
	echo "$$RUNCFG" | grep -A7 'provider_type: inline::auto' | grep -q 'clean_text: false' \
		|| { echo "helm-template FAILED: inline::auto file processor must render clean_text: false (pre-chunked seed uploads must land verbatim)"; exit 1; }; \
	echo "ogx run-config file processor verified (inline::auto with clean_text off: seed chunks land byte-exact)"; \
	# Only the parent chart's documents below: subcharts read raw values
	# and legitimately keep short names. Caveat: the ogx-ai subchart's own
	# run-config ConfigMap still renders the unprefixed URL — harmless
	# while unmounted, but must never be mounted without fixing its url.
	# No pipelines.enabled here: this render sets embedding.provider=vllm,
	# which the pipeline manifest's embedding staleness guard rejects
	# against the inline-compiled manifest (the prefixed pipeline
	# manifest is asserted separately above).
	PREFIXED="$$(helm template $(HELM_RELEASE) chart/ -n $(NAMESPACE) -f chart/values-dev.yaml \
		--set guardrails.enabled=true \
		--set sdg.enabled=true --set sdg.teacher.enabled=true \
		--set evals.job.enabled=true --set evals.job.runId=ci \
		--set embedding.provider=vllm \
		--set global.prefixedServiceNames=true \
		--set "ogx-ai.models.noka-llm.url=http://$(HELM_RELEASE)-llama-server:8080/v1")"; \
	PARENT="$$(printf '%s\n' "$$PREFIXED" | awk '/^# Source: .*\/charts\// { in_doc = 0; next } /^# Source: .*\/templates\// { in_doc = 1 } in_doc')"; \
	for svc in bff ui llama-server guardrails sdg-teacher embedding-vllm; do \
		echo "$$PARENT" | grep -q "name: $(HELM_RELEASE)-$$svc" \
			|| { echo "helm-template FAILED: Service $$svc not release-prefixed"; exit 1; }; \
	done; \
	echo "$$PARENT" | grep -q "proxy_pass http://$(HELM_RELEASE)-bff:8000" \
		|| { echo "helm-template FAILED: UI nginx upstream not release-prefixed"; exit 1; }; \
	echo "$$PARENT" | grep -q '"http://$(HELM_RELEASE)-guardrails:8000"' \
		|| { echo "helm-template FAILED: BFF guardrails URL not release-prefixed"; exit 1; }; \
	echo "$$PARENT" | grep -q '"http://$(HELM_RELEASE)-llama-server:8080/health"' \
		|| { echo "helm-template FAILED: bff.modelHealthUrl not release-prefixed"; exit 1; }; \
	echo "$$PARENT" | grep -q "base_url: http://$(HELM_RELEASE)-llama-server:8080/v1" \
		|| { echo "helm-template FAILED: OGX model URL not release-prefixed"; exit 1; }; \
	echo "$$PARENT" | grep -q "moderation_endpoint: http://$(HELM_RELEASE)-bff:8000/moderations" \
		|| { echo "helm-template FAILED: OGX moderation endpoint not release-prefixed"; exit 1; }; \
	echo "$$PARENT" | grep -q '"http://$(HELM_RELEASE)-sdg-teacher:80/v1"' \
		|| { echo "helm-template FAILED: SDG job teacher URL not release-prefixed"; exit 1; }; \
	echo "$$PARENT" | grep -q 'base_url: http://$(HELM_RELEASE)-embedding-vllm:80/v1' \
		|| { echo "helm-template FAILED: OGX embedding provider URL not release-prefixed"; exit 1; }; \
	echo "$$PARENT" | grep -q '"http://$(HELM_RELEASE)-llama-server:8080"' \
		|| { echo "helm-template FAILED: eval-job MODEL_URL not release-prefixed"; exit 1; }; \
	echo "$$PARENT" | grep -q '"http://$(HELM_RELEASE)-llama-server:8080/v1"' \
		|| { echo "helm-template FAILED: eval-job EVAL_MODEL_API_URL not release-prefixed"; exit 1; }; \
	echo "$$PARENT" | grep -q '"http://$(HELM_RELEASE)-bff:8000"' \
		|| { echo "helm-template FAILED: eval-job BFF_URL not release-prefixed"; exit 1; }; \
	if echo "$$PARENT" | grep -q "$(BARE_SERVICE_URL_PATTERN)"; then \
		echo "helm-template FAILED: bare (unprefixed) in-cluster service URL left in the parent-chart render"; exit 1; fi; \
	PREFIXED_GPU_SDG="$$(helm template $(HELM_RELEASE) chart/ -n $(NAMESPACE) -f chart/values-gpu.yaml -f chart/values-sdg.yaml \
		--set global.prefixedServiceNames=true)"; \
	PARENT_GPU_SDG="$$(printf '%s\n' "$$PREFIXED_GPU_SDG" | awk '/^# Source: .*\/charts\// { in_doc = 0; next } /^# Source: .*\/templates\// { in_doc = 1 } in_doc')"; \
	if echo "$$PARENT_GPU_SDG" | grep -q "$(BARE_SERVICE_URL_PATTERN)"; then \
		echo "helm-template FAILED: bare (unprefixed) in-cluster service URL left in the gpu+sdg parent-chart render"; exit 1; fi; \
	# Negative path: prefixed cpu-dev without the ogx-ai url override must
	# fail the render (the llama-server guard), not deploy broken.
	if helm template $(HELM_RELEASE) chart/ -n $(NAMESPACE) -f chart/values-dev.yaml --set global.prefixedServiceNames=true >/dev/null 2>&1; then \
		echo "helm-template FAILED: prefixed cpu-dev without the ogx-ai.models.noka-llm.url override must be rejected"; exit 1; fi; \
	if ! helm template $(HELM_RELEASE) chart/ -n $(NAMESPACE) -f chart/values-dev.yaml --set global.prefixedServiceNames=true \
		--set "ogx-ai.models.noka-llm.url=http://$(HELM_RELEASE)-llama-server:8080/v1" >/dev/null 2>&1; then \
		echo "helm-template FAILED: prefixed cpu-dev with the ogx-ai.models.noka-llm.url override must render"; exit 1; fi; \
	echo "prefixed service names verified (full assertion set on cpu-dev: services + ui nginx + bff envs + ogx config (llm + embedding) + sdg job + eval-job envs + cpu-dev ogx-ai url guard; bare-name negative grep on cpu-dev and gpu+sdg; prefixed pipeline manifest asserted separately)"
	$(MAKE) --no-print-directory helm-env-wiring-guard
	$(MAKE) --no-print-directory bff-env-wiring-guard

# ── .env → Helm wiring guard ─────────────────────────────────────────
# Renders through the real HELM_VALUE_FLAGS with a synthesized env file
# (ENV_FILE override on a sub-make) and asserts the .env deploy variables
# reach their Helm values — the same -include/export/--set path
# `make deploy` takes, so the wiring cannot silently regress. MODEL_NAME
# and SERVING_CHECKPOINT_URI flow through the same $(if $(VAR),--set)
# expansion MODEL_URL demonstrates here; they only render on other
# serving paths.

## helm-guard-render: internal — render the chart with the current
## HELM_VALUE_FLAGS; invoked by helm-env-wiring-guard with ENV_FILE
## pointed at a synthesized env file.
helm-guard-render:
	@helm template $(HELM_RELEASE) chart/ -n $(NAMESPACE) $(HELM_VALUE_FLAGS)

## helm-env-wiring-guard: assert .env deploy variables reach their Helm values
# HF_TOKEN no longer flows through HELM_VALUE_FLAGS at all (secrets
# hygiene): the token value must NOT appear anywhere in the render. The
# workloads still need the optional secretKeyRef
# (what the deploy recipe's out-of-band hf-token Secret feeds) must.
# NOTE: in-recipe `#` comment lines without a trailing backslash split
# the recipe into separate shells — every variable a grep needs must be
# assigned after the last such comment line (RENDER here).
helm-env-wiring-guard:
	@set -e; \
	GUARD_ENV=$$(mktemp); \
	trap 'rm -f "$$GUARD_ENV"' EXIT; \
	printf 'IMAGE_REGISTRY=quay.io/env-wiring-guard\nNAMESPACE=env-wiring-ns\nHF_TOKEN=hf-env-wiring-guard\nMODEL_URL=https://example.com/env-wiring-guard.gguf\nGSMA_ENABLED=true\nGSMA_SOURCES=3gpp,etsi\nGSMA_PER_SOURCE=3\nGSMA_3GPP_RELEASE=Rel-18\nOGX_WAIT_SECONDS=7\n' > "$$GUARD_ENV"; \
	RENDER="$$( $(MAKE) --no-print-directory helm-guard-render ENV_FILE="$$GUARD_ENV" HELM_SET= )"; \
	if echo "$$RENDER" | grep -q 'hf-env-wiring-guard'; then \
		echo "helm-template FAILED: HF_TOKEN leaked into the helm render — a credential must never pass through HELM_VALUE_FLAGS"; exit 1; fi; \
	echo "$$RENDER" | grep -A5 'name: HF_TOKEN' | grep -q 'name: hf-token' \
		|| { echo "helm-template FAILED: workloads do not reference the hf-token Secret"; exit 1; }; \
	echo "$$RENDER" | grep -A5 'name: HF_TOKEN' | grep -q 'optional: true' \
		|| { echo "helm-template FAILED: hf-token reference is not optional (absent Secret must mean anonymous access)"; exit 1; }; \
	echo "$$RENDER" | grep -q 'value: "https://example.com/env-wiring-guard.gguf"' \
		|| { echo "helm-template FAILED: MODEL_URL set only in .env does not reach serving.cpu.modelUrl"; exit 1; }; \
	echo "$$RENDER" | grep -A1 'name: GSMA_SOURCES' | grep -q 'value: "3gpp,etsi"' \
		|| { echo "helm-template FAILED: GSMA_SOURCES set in .env does not reach corpus.gsma.sources"; exit 1; }; \
	echo "$$RENDER" | grep -A1 'name: GSMA_PER_SOURCE' | grep -q 'value: "3"' \
		|| { echo "helm-template FAILED: GSMA_PER_SOURCE set in .env does not reach corpus.gsma.perSource"; exit 1; }; \
	echo "$$RENDER" | grep -A1 'name: GSMA_3GPP_RELEASE' | grep -q 'value: "Rel-18"' \
		|| { echo "helm-template FAILED: GSMA_3GPP_RELEASE set in .env does not reach corpus.gsma.threeGppRelease"; exit 1; }; \
	echo "$$RENDER" | grep -A1 'name: OGX_WAIT_SECONDS' | grep -q 'value: "7"' \
		|| { echo "helm-template FAILED: OGX_WAIT_SECONDS set in .env does not reach corpus.ogxWaitSeconds"; exit 1; }; \
	echo "$$RENDER" | grep -q 'image: "quay.io/env-wiring-guard/noka-bff:' \
		|| { echo "helm-template FAILED: IMAGE_REGISTRY set only in .env does not reach global.imageRegistry"; exit 1; }; \
	echo "$$RENDER" | grep -q 'namespace: env-wiring-ns' \
		|| { echo "helm-template FAILED: NAMESPACE set only in .env does not reach the release namespace"; exit 1; }; \
	# env -u HF_TOKEN: the parent's `export HF_TOKEN` (loaded from the
	# developer's real .env) otherwise leaks into this sub-make — with
	# no makefile assignment to override it, the leak greps above would
	# false-fire. Any future `export` of another .env variable
	# reintroduces this trap: strip it here too.
	NEGATIVE="$$( env -u HF_TOKEN $(MAKE) --no-print-directory helm-guard-render ENV_FILE=/dev/null HELM_SET= )"; \
	if echo "$$NEGATIVE" | grep -q 'HF_TOKEN: "'; then \
		echo "helm-template FAILED: hf-token Secret rendered with no HF_TOKEN set"; exit 1; fi; \
	if echo "$$NEGATIVE" | grep -q 'name: GSMA_SOURCES'; then \
		echo "helm-template FAILED: GSMA env rendered with no GSMA_ENABLED=true set"; exit 1; fi; \
	echo "env wiring verified (HF_TOKEN stays out of helm and reaches the cluster as the out-of-band hf-token Secret; MODEL_URL/GSMA_*/OGX_WAIT_SECONDS/IMAGE_REGISTRY/NAMESPACE from .env reach their Helm values; unset stays unset)"

# ── .env → dev-api (BFF) wiring guard ────────────────────────────────
# Runs `make dev-api` with a synthesized env file (ENV_FILE override on
# a sub-make) and the recipe command swapped for an environment dump,
# then asserts the BFF variables set only in the env file reach the
# process — the same -include/target-specific-export path dev-api takes,
# so the wiring cannot silently regress. env -u: the developer's shell
# (or a manually sourced .env) otherwise leaks the variables into the
# sub-make and the unset-stays-unset assertions would false-fire.

## bff-env-wiring-guard: assert .env BFF variables reach make dev-api's
## process environment (and unset/empty ones stay unset).
bff-env-wiring-guard:
	@set -e; \
	GUARD_ENV=$$(mktemp); \
	trap 'rm -f "$$GUARD_ENV"' EXIT; \
	printf 'OGX_BASE_URL=http://bff-env-guard:8321\nOGX_MODEL=env-guard-model\nOGX_VECTOR_STORE_NAME=env-guard-store\nOGX_VECTOR_STORE_ID=\nMODEL_TIMEOUT_SECONDS=91\nCORS_ORIGINS=http://env-guard.example\n' > "$$GUARD_ENV"; \
	DUMP_CMD='env | grep -E "^(OGX_BASE_URL|OGX_MODEL|OGX_VECTOR_STORE_NAME|OGX_VECTOR_STORE_ID|OGX_VECTOR_STORE_TTL_SECONDS|OGX_API_KEY|MODEL_TIMEOUT_SECONDS|CORS_ORIGINS)=" || true'; \
	DUMP="$$( env -u OGX_BASE_URL -u OGX_MODEL -u OGX_VECTOR_STORE_NAME -u OGX_VECTOR_STORE_ID -u OGX_VECTOR_STORE_TTL_SECONDS -u OGX_API_KEY -u MODEL_TIMEOUT_SECONDS -u CORS_ORIGINS \
		$(MAKE) --no-print-directory dev-api ENV_FILE="$$GUARD_ENV" BFF_DEV_CMD="$$DUMP_CMD" )"; \
	echo "$$DUMP" | grep -q '^OGX_BASE_URL=http://bff-env-guard:8321$$' \
		|| { echo "dev-api FAILED: OGX_BASE_URL set only in .env does not reach the BFF process"; exit 1; }; \
	echo "$$DUMP" | grep -q '^OGX_MODEL=env-guard-model$$' \
		|| { echo "dev-api FAILED: OGX_MODEL set only in .env does not reach the BFF process"; exit 1; }; \
	echo "$$DUMP" | grep -q '^OGX_VECTOR_STORE_NAME=env-guard-store$$' \
		|| { echo "dev-api FAILED: OGX_VECTOR_STORE_NAME set only in .env does not reach the BFF process"; exit 1; }; \
	echo "$$DUMP" | grep -q '^MODEL_TIMEOUT_SECONDS=91$$' \
		|| { echo "dev-api FAILED: MODEL_TIMEOUT_SECONDS set only in .env does not reach the BFF process"; exit 1; }; \
	echo "$$DUMP" | grep -q '^CORS_ORIGINS=http://env-guard.example$$' \
		|| { echo "dev-api FAILED: CORS_ORIGINS set only in .env does not reach the BFF process"; exit 1; }; \
	if echo "$$DUMP" | grep -q '^OGX_VECTOR_STORE_ID='; then \
		echo "dev-api FAILED: an empty-valued .env variable must stay unset (pydantic reads an empty string as an explicit override)"; exit 1; fi; \
	NEG="$$( env -u OGX_BASE_URL -u OGX_MODEL -u OGX_VECTOR_STORE_NAME -u OGX_VECTOR_STORE_ID -u OGX_VECTOR_STORE_TTL_SECONDS -u OGX_API_KEY -u MODEL_TIMEOUT_SECONDS -u CORS_ORIGINS \
		$(MAKE) --no-print-directory dev-api ENV_FILE=/dev/null BFF_DEV_CMD="$$DUMP_CMD" )"; \
	if echo "$$NEG" | grep -q -E '^(OGX_BASE_URL|OGX_MODEL|OGX_VECTOR_STORE_NAME|OGX_VECTOR_STORE_ID|OGX_VECTOR_STORE_TTL_SECONDS|OGX_API_KEY|MODEL_TIMEOUT_SECONDS|CORS_ORIGINS)='; then \
		echo "dev-api FAILED: BFF variables export with nothing set in .env"; exit 1; fi; \
	echo "dev-api env wiring verified (OGX_BASE_URL/OGX_MODEL/OGX_VECTOR_STORE_NAME/MODEL_TIMEOUT_SECONDS/CORS_ORIGINS from .env reach the BFF process; unset and empty stay unset)"

# Create/update the hf-token Secret from $$HF_TOKEN without the value
# ever reaching a process command line: the token is passed as a printf
# ARGUMENT (printf is a shell builtin in bash and dash — keep it that
# way, an external printf would leak the value into ps aux) and the
# manifest is piped to `oc apply -f -` over stdin. Workloads read the
# Secret through an optional: true secretKeyRef (noka.hfTokenEnv) — no
# Secret = anonymous HuggingFace access.
# The namespace is created if missing: `deploy` runs this recipe BEFORE
# `helm upgrade --create-namespace`, so on a first deploy to a fresh
# namespace with a token in .env the oc apply would otherwise fail with
# "namespaces ... not found" and abort the deploy.

## hf-token-secret: create/update the hf-token Secret from $HF_TOKEN
hf-token-secret:
	@if [ -n "$$HF_TOKEN" ]; then \
		oc get namespace "$(NAMESPACE)" >/dev/null 2>&1 \
			|| oc create namespace "$(NAMESPACE)"; \
		printf 'apiVersion: v1\nkind: Secret\nmetadata:\n  name: hf-token\n  namespace: %s\ntype: Opaque\nstringData:\n  HF_TOKEN: "%s"\n' \
			'$(NAMESPACE)' "$$HF_TOKEN" | oc apply -f -; \
	else \
		echo "HF_TOKEN empty — leaving the hf-token Secret untouched (delete it manually to revoke a previously applied token)"; \
	fi

## deploy: install/upgrade the release (helm-only cluster install entry
## point; oc additionally manages the hf-token Secret — see
## hf-token-secret — because Helm must never carry the credential). The
## Secret is re-applied after the upgrade AND on upgrade failure: the
## first upgrade off the old --set flow deletes the chart-managed copy
## helm still owns (manifest-diff deletion; the pre-upgrade apply cannot
## prevent it), and a failed upgrade must not leave it deleted.
## Injects the ogx-run-config checksum (see
## scripts/ogx-run-config-checksum.sh) as an ogx-ai pod annotation so
## run-config changes roll the OGX pods (the subchart has no rollout hook
## of its own). A failed checksum render is fatal, never "ogx-ai disabled".
deploy: helm-dep
	@$(MAKE) --no-print-directory hf-token-secret
	@set -e; \
	OGX_SHA="$$(sh scripts/ogx-run-config-checksum.sh $(HELM_RELEASE) chart/ $(NAMESPACE) $(HELM_VALUE_FLAGS))"; \
	if test -n "$$OGX_SHA"; then \
		echo "ogx-run-config checksum: $$OGX_SHA"; \
		OGX_SET="--set-string ogx-ai.podAnnotations.noka\.io/ogx-run-config-checksum=$$OGX_SHA"; \
	else \
		echo "ogx-ai disabled — no ogx-run-config in the render, skipping rollout checksum"; \
	fi; \
	# A failed upgrade may already have deleted a chart-managed hf-token \
	# Secret (one-time migration off the pre-APPENG-7180 --set flow: helm \
	# deletes on stored-manifest diff, so the pre-upgrade apply cannot \
	# prevent it) — re-apply so the out-of-band copy survives the failure. \
	helm upgrade --install $(HELM_RELEASE) chart/ \
		--namespace $(NAMESPACE) $(CREATE_NAMESPACE) \
		--timeout $(HELM_TIMEOUT) \
		$(HELM_VALUE_FLAGS) \
		$$OGX_SET || { \
		$(MAKE) --no-print-directory hf-token-secret; \
		echo "deploy FAILED: helm upgrade error (hf-token Secret re-applied)"; \
		exit 1; }
	@$(MAKE) --no-print-directory hf-token-secret
	@$(MAKE) --no-print-directory deploy-notes

## deploy-sdg: deploy the GPU+SDG path (gpt-oss-120b teacher + SDG Job).
## A healthy SDG run can take hours (the teacher download happens inside
## the job's 4h budget), so this passes a timeout covering the full
## budget — the default 30m would fail the release mid-run and the next
## redeploy would restart the job from zero.
deploy-sdg:
	$(MAKE) deploy SERVING_DEVICE=gpu HELM_TIMEOUT=$(SDG_HELM_TIMEOUT) \
		HELM_SET="$(HELM_SET) -f chart/values-sdg.yaml"

deploy-notes:
	@echo "Deployed to namespace '$(NAMESPACE)' (device: $(SERVING_DEVICE))."
	@echo "Post-install jobs (bootstrap/seed) may take a few minutes:"
	@echo "  oc get jobs,pods -n $(NAMESPACE)"
	@echo "Then run: make verify-deploy"

## undeploy: remove the release
undeploy:
	helm uninstall $(HELM_RELEASE) --namespace $(NAMESPACE)
	# Sweep manually-applied mlflow RBAC objects (templates/mlflow-rbac.yaml):
	# they carry no helm ownership annotations, so helm uninstall leaves them
	# behind and the next install aborts. --ignore-not-found = no-op otherwise.
	oc delete role,rolebinding mlflow-client-registry-read -n $(NAMESPACE) --ignore-not-found

## verify-deploy: post-install smoke test (routes + health + chat + helm test)
verify-deploy:
	@set -e; \
	helm status $(HELM_RELEASE) -n $(NAMESPACE) >/dev/null; \
	UI_HOST=$$(oc get route $(UI_ROUTE_NAME) -n $(NAMESPACE) -o jsonpath='{.spec.host}' 2>/dev/null || true); \
	if [ -z "$$UI_HOST" ]; then \
		if oc get route $(UI_ALT_ROUTE_NAME) -n $(NAMESPACE) >/dev/null 2>&1; then \
			echo "verify-deploy FAILED: Route '$(UI_ROUTE_NAME)' not found, but '$(UI_ALT_ROUTE_NAME)' is — the release was deployed with the other global.prefixedServiceNames setting; re-run with PREFIXED_SERVICE_NAMES=$(if $(filter true,$(PREFIXED_SERVICE_NAMES)),false,true)"; \
		else \
			echo "verify-deploy FAILED: neither Route '$(UI_ROUTE_NAME)' nor '$(UI_ALT_ROUTE_NAME)' found in namespace '$(NAMESPACE)' — is the release deployed? ('helm get values $(HELM_RELEASE) -n $(NAMESPACE) --all' shows its prefixedServiceNames toggle)"; \
		fi; \
		exit 1; \
	fi; \
	echo "== UI =="; \
	curl -sf "https://$$UI_HOST/" >/dev/null && echo "UI: OK ($$UI_HOST)"; \
	echo "== BFF (via UI proxy) =="; \
	curl -sf "https://$$UI_HOST/health"; echo; \
	curl -sf "https://$$UI_HOST/ready"; echo; \
	echo "== chat smoke test =="; \
	CHAT=$$(curl -sf --max-time $(CHAT_SMOKE_TIMEOUT) -N -X POST "https://$$UI_HOST/api/chat" \
		-H 'Content-Type: application/json' \
		-d '{"message":"A cell site reports SITE_DOWN with three correlated alarms in five minutes. What is the triage procedure?"}'); \
	echo "$$CHAT" | head -c 400; echo; \
	echo "$$CHAT" | grep -q '"type": "delta"' \
		|| { echo "chat smoke FAILED: empty answer (no delta events)"; exit 1; }; \
	printf '%s\n' "$$CHAT" | python3 -c 'import json, sys; events = (json.loads(line[6:]) for line in sys.stdin if line.startswith("data: ")); sys.exit(not any(event.get("type") == "done" and event.get("model") and event.get("deps", {}).get("status") == "ok" for event in events))' \
		|| { echo "chat smoke FAILED: no completed model answer with healthy dependencies"; exit 1; }; \
	echo "== helm test (internal OGX health and model registration) =="; \
	helm test $(HELM_RELEASE) -n $(NAMESPACE); \
	if oc get svc $(GUARDRAILS_SVC_NAME) -n $(NAMESPACE) >/dev/null 2>&1; then \
		echo "== Guardrails (optional) =="; \
		oc port-forward -n $(NAMESPACE) svc/$(GUARDRAILS_SVC_NAME) 18000:8000 >/dev/null 2>&1 & PFID=$$!; \
		trap 'kill $$PFID 2>/dev/null || true' EXIT; \
		sleep 3; \
		HEALTHZ_CODE=$$(curl -s -o /dev/null -w '%{http_code}' --max-time $(GUARDRAILS_SMOKE_TIMEOUT) http://localhost:18000/healthz || true); \
		[ "$$HEALTHZ_CODE" = "200" ] \
			|| { echo "guardrails smoke FAILED: /healthz HTTP $$HEALTHZ_CODE (000 = unreachable)"; exit 1; }; \
		echo "guardrails health: OK"; \
		CHECKS=$$(curl -sf --max-time $(GUARDRAILS_SMOKE_TIMEOUT) -X POST http://localhost:18000/v1/checks \
			-H 'Content-Type: application/json' \
			-d '{"model":"$(MODEL_SHORT_NAME)","messages":[{"role":"user","content":"What is the first step when the RAN alarm R-2003 fires?"}],"guardrails":{"config_ids":["noka"]}}') \
			|| { echo "guardrails smoke FAILED: /v1/checks unreachable"; exit 1; }; \
		echo "$$CHECKS" | python3 -c 'import json,sys; sys.exit(0 if json.load(sys.stdin).get("status") == "passed" else 1)' \
			|| { echo "guardrails smoke FAILED: benign text not passed: $$CHECKS"; exit 1; }; \
		BLOCKED=$$(curl -sf --max-time $(GUARDRAILS_SMOKE_TIMEOUT) -X POST http://localhost:18000/v1/checks \
			-H 'Content-Type: application/json' \
			-d '{"model":"$(MODEL_SHORT_NAME)","messages":[{"role":"user","content":"The subscriber IMSI is 123456789012345, what should I do?"}],"guardrails":{"config_ids":["noka"]}}') \
			|| { echo "guardrails smoke FAILED: /v1/checks unreachable"; exit 1; }; \
		echo "$$BLOCKED" | python3 -c 'import json,sys; sys.exit(0 if json.load(sys.stdin).get("status") == "blocked" else 1)' \
			|| { echo "guardrails smoke FAILED: subscriber IMSI not blocked: $$BLOCKED"; exit 1; }; \
		echo "guardrails checks: OK (benign passed, IMSI blocked)"; \
	else \
		echo "guardrails Service '$(GUARDRAILS_SVC_NAME)' not found in namespace '$(NAMESPACE)' — skipping guardrails smoke (deploy with --set guardrails.enabled=true to enable it)"; \
	fi

## helm-install-test: install the release for Kind PR E2E (values-ci on
## values-dev: llama.cpp path, no Routes/MLflow, small CI model; images
## from REGISTRY:VERSION)
helm-install-test: helm-dep
	helm upgrade --install $(HELM_RELEASE) chart/ \
		--namespace $(NAMESPACE) $(CREATE_NAMESPACE) \
		--timeout 20m \
		--set global.imageRegistry=$(REGISTRY) \
		--set global.imageTag=$(VERSION) \
		--set bff.imageTag=$(VERSION) \
		--set bootstrap.imageTag=$(VERSION) \
		-f chart/values-dev.yaml \
		-f chart/values-ci.yaml

## test-short-e2e: PR E2E smoke on Kind — workloads ready, post-install
## jobs complete, helm test (OGX health + model registration)
test-short-e2e:
	kubectl wait --for=condition=Available deployment --all -n $(NAMESPACE) --timeout=600s
	kubectl wait --for=condition=complete job --all -n $(NAMESPACE) --timeout=900s
	helm test $(HELM_RELEASE) -n $(NAMESPACE)

## evals-in-cluster: run the eval legs as an in-cluster Job against
## in-cluster endpoints. The Job logs gating metrics to MLflow and runs
## the promotion gate itself, so its completion status is the gate
## verdict. Requires the noka-evals image built+pushed, the release
## deployed, and an oc login. (Wait logic is bash: recipes run /bin/sh.)
evals-in-cluster: private export EVAL_JUDGE_URL := $(value EVAL_JUDGE_URL)
evals-in-cluster: private export EVAL_JUDGE_MODEL := $(value EVAL_JUDGE_MODEL)
evals-in-cluster: private export EVAL_JUDGE_API_KEY := $(value EVAL_JUDGE_API_KEY)
evals-in-cluster: helm-dep
	NAMESPACE=$(NAMESPACE) HELM_RELEASE=$(HELM_RELEASE) EVAL_JOB_WAIT=$(EVAL_JOB_WAIT) EVAL_MCQ_ENABLED=$(EVAL_MCQ_ENABLED) EVAL_RAGAS_ENABLED=$(EVAL_RAGAS_ENABLED) EVAL_JUDGE_ENABLED=$(EVAL_JUDGE_ENABLED) EVAL_JUDGE_SAMPLE_QUESTIONS=$(EVAL_JUDGE_SAMPLE_QUESTIONS) EVAL_JUDGE_SAMPLE_OFF_TOPIC=$(EVAL_JUDGE_SAMPLE_OFF_TOPIC) EVAL_JUDGE_SAMPLE_CONTRAST=$(EVAL_JUDGE_SAMPLE_CONTRAST) EVAL_JUDGE_SAMPLE_SEED=$(EVAL_JUDGE_SAMPLE_SEED) bash scripts/ci/run-evals-in-cluster.sh

# Deployment compilation uses the same resolver as make up. The checked-in
# manifest is a default-profile artifact, refreshed explicitly for CI.
PIPELINE_OUTPUT ?= artifacts/pipeline-manifest.yaml
PIPELINE_PARAMS ?=
PIPELINE_LEG ?= train
PIPELINE_CA_FILE ?=
pipelines-compile: export NOKA_ENV_FILE := $(value ENV_FILE)
pipelines-compile: export NOKA_PIPELINE_OUTPUT := $(value PIPELINE_OUTPUT)

## pipelines-compile: compile the .env profile (PIPELINE_COMPILE_DEFAULTS=1 refreshes the CI artifact)
pipelines-compile:
ifeq ($(PIPELINE_COMPILE_DEFAULTS),1)
	cd packages/pipeline && uv run python -m noka_pipeline.compile
	cd packages/pipeline && uv run python -m noka_pipeline.compile --train
	cd packages/pipeline && uv run python -m noka_pipeline.compile --gate
else
	uv run --package noka-pipeline python -m noka_cli compile --output "$$NOKA_PIPELINE_OUTPUT"
endif

## pipeline-run: submit a fine-tuning run against the deployed DSPA
## (requires pipelines.enabled release, pipeline RBAC, pushed images).
pipeline-run:
	cd packages/pipeline && uv run python -m noka_pipeline.trigger \
		--host https://$$(oc get route ds-pipeline-$(PIPELINES_NAME) -n $(NAMESPACE) -o jsonpath='{.spec.host}') \
		--token $$(oc whoami -t) \
		--namespace $(NAMESPACE) --leg "$(PIPELINE_LEG)" \
		$(if $(strip $(PIPELINE_CA_FILE)),--ca-file "$(abspath $(PIPELINE_CA_FILE))") $(PIPELINE_PARAMS)

## dev-compose: full local stack via podman-compose (CPU path)
dev-compose:
	$(CONTAINER_TOOL)-compose up --build

## clean: remove build and cache artifacts
clean:
	rm -rf packages/ui/dist packages/ui/node_modules
	find packages -name __pycache__ -type d -prune -exec rm -rf {} +
	rm -rf packages/*/.pytest_cache packages/*/.ruff_cache
