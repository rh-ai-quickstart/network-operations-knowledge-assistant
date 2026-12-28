# Network Operations Knowledge Assistant — see docs/deployment-and-configuration.md
CONTAINER_TOOL ?= podman
PUSH_TLS_ARGS := $(if $(filter podman,$(CONTAINER_TOOL)),--tls-verify=false)
IMAGE_REGISTRY ?= quay.io/rh-ai-quickstart
IMAGE_TAG ?= 0.1.0
ENV_FILE ?= .env

# `up`, `deploy`, `preflight`, `chat-smoke`, and `pipelines-compile` parse .env via Python dotenv.
ifeq ($(filter up deploy preflight chat-smoke pipelines-compile,$(MAKECMDGOALS)),)
-include $(ENV_FILE)
endif

# CI contract (Kind E2E sets REGISTRY=localhost:5001; build-and-push sets VERSION)
REGISTRY ?= $(IMAGE_REGISTRY)
VERSION ?= ci

# Core deploy overrides (all other configuration lives in .env)
NAMESPACE ?= noka
HELM_RELEASE ?= noka
HELM_EXTRA_ARGS ?=
CREATE_NAMESPACE ?= --create-namespace
PIPELINES_NAME ?= noka-pipelines

# In-cluster eval & verification defaults
EVAL_JOB_WAIT ?= 185m
EVAL_MCQ_ENABLED ?= true
EVAL_RAGAS_ENABLED ?= true
EVAL_JUDGE_ENABLED ?= true
EVAL_JUDGE_URL ?=
EVAL_JUDGE_MODEL ?=
EVAL_JUDGE_API_KEY ?=
EVAL_JUDGE_SAMPLE_QUESTIONS ?= 0
EVAL_JUDGE_SAMPLE_OFF_TOPIC ?= 0
EVAL_JUDGE_SAMPLE_CONTRAST ?= 0
EVAL_JUDGE_SAMPLE_SEED ?= 0

PY_PACKAGES := packages/api packages/bootstrap packages/common packages/evals packages/osft-trainer packages/pipeline
APP_IMAGES := noka-bff noka-ui noka-bootstrap noka-llama-server noka-guardrails noka-evals
OSFT_IMAGES := noka-osft-trainer

.PHONY: setup up deploy preflight chat-smoke undeploy verify-deploy \
	lint fmt test typecheck dev dev-api dev-ui dev-compose clean \
	dockerignore-guard bff-env-wiring-guard version \
	containers-build containers-build-api containers-build-ui containers-build-bootstrap \
	containers-build-llama-server containers-build-guardrails containers-build-evals \
	containers-build-osft containers-push-osft push-images build-and-deploy \
	build-all-images push-all-images build-osft-images push-osft-images \
	build-push-images-needed \
	helm-dep helm-lint helm-template helm-install-test test-short-e2e \
	evals-in-cluster pipelines-compile pipeline-run

## setup: install Python (uv) and UI (pnpm) dependencies
setup:
	uv sync --all-packages --extra sdg
	pnpm install

# ─── Deployment (`make up` + .env) ────────────────────────────────────

up deploy preflight chat-smoke: export NOKA_ENV_FILE := $(value ENV_FILE)
ifeq ($(origin NAMESPACE),command line)
up deploy preflight chat-smoke: export NOKA_NAMESPACE_OVERRIDE := $(value NAMESPACE)
endif
ifeq ($(origin HELM_EXTRA_ARGS),command line)
up deploy preflight: export NOKA_HELM_EXTRA_ARGS_OVERRIDE := $(value HELM_EXTRA_ARGS)
endif
up deploy: export NOKA_CONTAINER_TOOL := $(CONTAINER_TOOL)

## up: reconcile deployment from .env, wait for serving, and print the UI URL
up:
	uv run --package noka-pipeline python -m noka_cli up $(if $(filter 1,$(RETRY_FAILED)),--retry-failed)

## deploy: alias for up
deploy: up

## preflight: validate .env configuration and cluster prerequisites
preflight:
	uv run --package noka-pipeline python -m noka_cli preflight

## chat-smoke: verify the deployed chatbot answers the smoke prompt
chat-smoke:
	uv run --package noka-pipeline python -m noka_cli chat-smoke

## undeploy: remove the Helm release, EvalHub instance, stale jobs, and stray RBAC (preserves durable PVCs)
undeploy:
	helm uninstall $(HELM_RELEASE) --namespace $(NAMESPACE) --ignore-not-found
	oc delete evalhub noka-evalhub -n $(NAMESPACE) --ignore-not-found
	oc delete jobs -n $(NAMESPACE) --all
	oc delete pods -n $(NAMESPACE) --field-selector=status.phase==Succeeded
	oc delete role,rolebinding mlflow-client-registry-read -n $(NAMESPACE) --ignore-not-found

## verify-deploy: post-install smoke test (routes + health + chat + helm test + guardrails)
verify-deploy:
	NAMESPACE=$(NAMESPACE) HELM_RELEASE=$(HELM_RELEASE) PREFIXED_SERVICE_NAMES=$(or $(PREFIXED_SERVICE_NAMES),false) bash scripts/ci/verify-deploy.sh

# ─── Quality & local development ──────────────────────────────────────

## lint: ruff (Python) + eslint (UI)
lint: dockerignore-guard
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

BFF_ENV_VARS := OGX_BASE_URL OGX_MODEL OGX_VECTOR_STORE_NAME OGX_VECTOR_STORE_ID OGX_VECTOR_STORE_TTL_SECONDS OGX_API_KEY MODEL_TIMEOUT_SECONDS CORS_ORIGINS
$(foreach v,$(BFF_ENV_VARS),$(if $(strip $($(v))),$(eval dev-api: private export $(v) := $($(v)))))
BFF_DEV_CMD ?= uv run uvicorn noka_bff:app --reload --host 0.0.0.0 --port 8000

## dev-api: run the BFF locally (http://localhost:8000)
dev-api:
	cd packages/api && $(BFF_DEV_CMD)

## dev-ui: run the chat UI dev server (http://localhost:5173)
dev-ui:
	pnpm dev

## dev: run BFF + UI together
dev:
	@trap 'kill 0' INT TERM; $(MAKE) dev-api & $(MAKE) dev-ui & wait

## dev-compose: run the local CPU stack via podman compose
dev-compose:
	$(CONTAINER_TOOL) compose up --build

## bff-env-wiring-guard: assert .env BFF variables reach make dev-api
bff-env-wiring-guard:
	MAKE="$(MAKE)" bash scripts/ci/bff-env-wiring-guard.sh

# ─── Container images ─────────────────────────────────────────────────

## dockerignore-guard: assert .dockerignore excludes local node_modules/.venv/.git
dockerignore-guard:
	@test -f .dockerignore || { echo "dockerignore-guard FAILED: .dockerignore missing"; exit 1; }
	@for pattern in '**/node_modules' '**/.venv' '.git'; do \
		grep -qxF "$$pattern" .dockerignore || { echo "dockerignore-guard FAILED: missing $$pattern"; exit 1; }; \
	done

## version: print the release version from chart/Chart.yaml
version:
	@awk -F'"' '/^appVersion:/ {print $$2}' chart/Chart.yaml

## containers-build: build all application images
containers-build: dockerignore-guard containers-build-api containers-build-ui containers-build-bootstrap containers-build-llama-server containers-build-guardrails containers-build-evals

containers-build-api:
	$(CONTAINER_TOOL) build -t $(IMAGE_REGISTRY)/noka-bff:$(IMAGE_TAG) -f packages/api/Containerfile .
containers-build-ui:
	$(CONTAINER_TOOL) build -t $(IMAGE_REGISTRY)/noka-ui:$(IMAGE_TAG) -f packages/ui/Containerfile .
containers-build-bootstrap:
	$(CONTAINER_TOOL) build -t $(IMAGE_REGISTRY)/noka-bootstrap:$(IMAGE_TAG) -f packages/bootstrap/Containerfile .
containers-build-llama-server:
	$(CONTAINER_TOOL) build --platform linux/amd64 -t $(IMAGE_REGISTRY)/noka-llama-server:$(IMAGE_TAG) -f serving/llama-server/Containerfile serving/llama-server
containers-build-guardrails:
	$(CONTAINER_TOOL) build -t $(IMAGE_REGISTRY)/noka-guardrails:$(IMAGE_TAG) -f serving/guardrails/Containerfile .
containers-build-evals:
	$(CONTAINER_TOOL) build -t $(IMAGE_REGISTRY)/noka-evals:$(IMAGE_TAG) -f packages/evals/Containerfile .
containers-build-osft: dockerignore-guard
	$(CONTAINER_TOOL) build --platform linux/amd64 -t $(IMAGE_REGISTRY)/noka-osft-trainer:$(IMAGE_TAG) -f packages/osft-trainer/Containerfile .
containers-push-osft:
	$(CONTAINER_TOOL) push $(IMAGE_REGISTRY)/noka-osft-trainer:$(IMAGE_TAG)

## push-images: push all application images at IMAGE_REGISTRY:IMAGE_TAG
push-images:
	@for img in $(APP_IMAGES); do \
		echo ">> push $(IMAGE_REGISTRY)/$$img:$(IMAGE_TAG)"; \
		$(CONTAINER_TOOL) push $(IMAGE_REGISTRY)/$$img:$(IMAGE_TAG) || exit 1; \
	done

## build-and-deploy: build, push, and deploy via make up
build-and-deploy: containers-build push-images up

build-all-images:
	$(MAKE) containers-build IMAGE_REGISTRY=$(REGISTRY) IMAGE_TAG=$(VERSION)

push-all-images:
	@for img in $(APP_IMAGES); do \
		echo ">> push $(REGISTRY)/$$img:$(VERSION)"; \
		$(CONTAINER_TOOL) push $(PUSH_TLS_ARGS) $(REGISTRY)/$$img:$(VERSION) || exit 1; \
	done

build-osft-images:
	$(MAKE) containers-build-osft IMAGE_REGISTRY=$(REGISTRY) IMAGE_TAG=$(VERSION)

push-osft-images:
	@for img in $(OSFT_IMAGES); do \
		echo ">> push $(REGISTRY)/$$img:$(VERSION)"; \
		$(CONTAINER_TOOL) push $(PUSH_TLS_ARGS) $(REGISTRY)/$$img:$(VERSION) || exit 1; \
	done

## build-push-images-needed: exit 0 when the app images need publishing.
# CI contract (build-and-push.yaml): a nonzero exit skips build, push, and
# retagging unless the workflow is dispatched with force_build_all=TRUE.
build-push-images-needed:
	@bash scripts/ci/image-publish-needed.sh

# ─── Helm validation, CI & pipelines ──────────────────────────────────

## helm-dep: refresh Helm subchart dependencies
helm-dep:
	helm dependency update chart/

## helm-lint: lint the chart across serving and feature paths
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

## helm-template: render chart manifests and run chart/env guard checks
helm-template: helm-dep
	HELM_RELEASE=$(HELM_RELEASE) NAMESPACE=$(NAMESPACE) bash scripts/ci/helm-template-checks.sh
	$(MAKE) --no-print-directory bff-env-wiring-guard

## helm-install-test: Kind PR E2E install (values-dev + values-ci)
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

## test-short-e2e: Kind PR E2E smoke test
test-short-e2e:
	kubectl wait --for=condition=Available deployment --all -n $(NAMESPACE) --timeout=600s
	kubectl wait --for=condition=complete job --all -n $(NAMESPACE) --timeout=900s
	helm test $(HELM_RELEASE) -n $(NAMESPACE)

## evals-in-cluster: run the in-cluster evaluation Job
evals-in-cluster: private export EVAL_JUDGE_URL := $(value EVAL_JUDGE_URL)
evals-in-cluster: private export EVAL_JUDGE_MODEL := $(value EVAL_JUDGE_MODEL)
evals-in-cluster: private export EVAL_JUDGE_API_KEY := $(value EVAL_JUDGE_API_KEY)
evals-in-cluster: helm-dep
	NAMESPACE=$(NAMESPACE) HELM_RELEASE=$(HELM_RELEASE) EVAL_JOB_WAIT=$(EVAL_JOB_WAIT) EVAL_MCQ_ENABLED=$(EVAL_MCQ_ENABLED) EVAL_RAGAS_ENABLED=$(EVAL_RAGAS_ENABLED) EVAL_JUDGE_ENABLED=$(EVAL_JUDGE_ENABLED) EVAL_JUDGE_SAMPLE_QUESTIONS=$(EVAL_JUDGE_SAMPLE_QUESTIONS) EVAL_JUDGE_SAMPLE_OFF_TOPIC=$(EVAL_JUDGE_SAMPLE_OFF_TOPIC) EVAL_JUDGE_SAMPLE_CONTRAST=$(EVAL_JUDGE_SAMPLE_CONTRAST) EVAL_JUDGE_SAMPLE_SEED=$(EVAL_JUDGE_SAMPLE_SEED) bash scripts/ci/run-evals-in-cluster.sh

PIPELINE_OUTPUT ?= artifacts/pipeline-manifest.yaml
PIPELINE_PARAMS ?=
PIPELINE_LEG ?= train
PIPELINE_CA_FILE ?=
pipelines-compile: export NOKA_ENV_FILE := $(value ENV_FILE)
pipelines-compile: export NOKA_PIPELINE_OUTPUT := $(value PIPELINE_OUTPUT)

## pipelines-compile: compile KFP pipeline manifests (PIPELINE_COMPILE_DEFAULTS=1 for CI artifacts)
pipelines-compile:
ifeq ($(PIPELINE_COMPILE_DEFAULTS),1)
	cd packages/pipeline && uv run python -m noka_pipeline.compile
	cd packages/pipeline && uv run python -m noka_pipeline.compile --train
	cd packages/pipeline && uv run python -m noka_pipeline.compile --gate
else
	uv run --package noka-pipeline python -m noka_cli compile --output "$$NOKA_PIPELINE_OUTPUT"
endif

## pipeline-run: submit a fine-tuning run against the deployed DSPA
pipeline-run:
	cd packages/pipeline && uv run python -m noka_pipeline.trigger \
		--host https://$$(oc get route ds-pipeline-$(PIPELINES_NAME) -n $(NAMESPACE) -o jsonpath='{.spec.host}') \
		--token $$(oc whoami -t) \
		--namespace $(NAMESPACE) --leg "$(PIPELINE_LEG)" \
		$(if $(strip $(PIPELINE_CA_FILE)),--ca-file "$(abspath $(PIPELINE_CA_FILE))") $(PIPELINE_PARAMS)

## clean: remove build and cache artifacts
clean:
	rm -rf packages/ui/dist packages/ui/node_modules
	find packages -name __pycache__ -type d -prune -exec rm -rf {} +
	rm -rf packages/*/.pytest_cache packages/*/.ruff_cache
