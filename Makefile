# Network Operations Knowledge Assistant
PYTHON_VERSION ?= 3.12
CONTAINER_TOOL ?= podman
IMAGE_REGISTRY ?= quay.io/rh-ai-quickstart
# Single source of truth for the tag the chart deploys (passed to helm as
# global.imageTag; chart/values.yaml carries the same default as a fallback
# for bare helm usage). This is a STABLE dev tag: build-and-deploy re-pushes
# it without bumping, and the chart forces a rollout on every helm upgrade
# (noka.io/helm-revision pod annotation + imagePullPolicy: Always), so a
# re-pushed same-tag image is always picked up.
IMAGE_TAG ?= 0.1.0

# Personal deploy overrides (IMAGE_REGISTRY, HF_TOKEN, ...) — gitignored,
# same format as .env.example. Loaded automatically so build-and-deploy
# pushes to / deploys from the personal registry without manual sourcing.
-include .env

# CI contract (used by .github/workflows/*): REGISTRY + VERSION drive
# build-all-images / push-all-images / helm-install-test. Kind E2E sets
# REGISTRY=localhost:5001 (shared kind-with-registry.sh local registry);
# build-and-push sets VERSION from `make version`.
REGISTRY ?= $(IMAGE_REGISTRY)
VERSION ?= ci

# Deploy settings (override in gitignored .env for personal deployments)
NAMESPACE ?= noka
HELM_RELEASE ?= noka
# -- Mirror of the chart value global.prefixedServiceNames (Service names
# prefixed with the release name). verify-deploy derives the ui Route and
# guardrails Service names from these variables the same way the chart
# derives them from the toggle, so the smoke works in both modes. Must be
# set to match the deployment: a release deployed with
# HELM_SET=--set global.prefixedServiceNames=true needs
# PREFIXED_SERVICE_NAMES=true on verify-deploy (there is no other way for
# the Makefile to know the rendered names).
PREFIXED_SERVICE_NAMES ?= false
UI_ROUTE_NAME := $(if $(filter true,$(PREFIXED_SERVICE_NAMES)),$(HELM_RELEASE)-ui,ui)
GUARDRAILS_SVC_NAME := $(if $(filter true,$(PREFIXED_SERVICE_NAMES)),$(HELM_RELEASE)-guardrails,guardrails)
# cpu = vLLM CPU + KServe (chart default); gpu = vLLM GPU + KServe
# (-f chart/values-gpu.yaml); cpu-dev = self-serve llama.cpp
# (-f chart/values-dev.yaml, local/dev flag — no serving operators).
SERVING_DEVICE ?= cpu
# GGUF served on the cpu-dev path (llama-server). Setting MODEL_URL
# switches the served model — the shared-volume path
# (serving.cpu.modelPath) and the MLflow registry name both derive from
# the URL's filename, so a different model stages and registers under its
# own name instead of mixing versions into the default gpt-oss-20b-gguf
# entry. MODEL_NAME overrides the derived name.
MODEL_URL ?=
MODEL_NAME ?= $(basename $(notdir $(MODEL_URL)))
# -- Served model identity for the smoke tests (chart value
# serving.modelId; the /v1/checks bodies carry its short name — the
# last path segment — because nemoguardrails validates the request as
# an OpenAI chat completion, which requires a non-empty model). The
# value is never used to call an LLM and any non-empty string passes
# (see guardrails_client.py); deriving it from serving.modelId just
# keeps the smoke tracking the served model on a swap.
MODEL_ID ?= openai/gpt-oss-20b
MODEL_SHORT_NAME ?= $(notdir $(MODEL_ID))
# Extra helm VALUE flags appended to deploy (e.g. HELM_SET=--set foo=bar)
# and the --create-namespace flag (nightly CI clears it: the
# pre-provisioned ServiceAccount has no rights to query/create Namespace
# objects). HELM_SET is also fed to the pre-upgrade chart render that
# computes the ogx-run-config checksum, so it must be valid for
# `helm template` too, not just `helm upgrade` (a bad flag fails the
# deploy loudly).
HELM_SET ?=
CREATE_NAMESPACE ?= --create-namespace
# Helm waits synchronously on post-install hooks; 30m covers the CPU/GPU
# paths' bootstrap/seed jobs. The SDG path's hook budget is 4h+, so
# deploy-sdg passes SDG_HELM_TIMEOUT instead.
HELM_TIMEOUT ?= 30m
SDG_HELM_TIMEOUT ?= 4h30m

# -- Chat smoke budget (seconds); keep >= bff.modelTimeoutSeconds so the
# smoke curl does not cut the stream before the BFF's own model timeout.
CHAT_SMOKE_TIMEOUT ?= 300

# -- Guardrails smoke budget (seconds); the checks are pattern-only, so
# this only bounds a hung port-forward or an unresponsive server.
GUARDRAILS_SMOKE_TIMEOUT ?= 30
# -- How long make evals-in-cluster waits for the eval Job to reach a
# terminal condition (Complete or Failed). Keep above the Job's
# evals.job.activeDeadlineSeconds so a wedged leg flips the Job to Failed
# (its deadline fires first) and the wait reports it, not a timeout.
EVAL_JOB_WAIT ?= 185m
# -- Per-leg toggles for the in-cluster eval Job (chart values
# evals.job.mcq.enabled / evals.job.ragas.enabled). Judge-only smoke
# run — the judge leg alone, no MCQ/RAGAS, gates on the judge
# thresholds: make evals-in-cluster EVAL_MCQ_ENABLED=false
# EVAL_RAGAS_ENABLED=false.
EVAL_MCQ_ENABLED ?= true
EVAL_RAGAS_ENABLED ?= true
# -- Run the judge leg (third eval leg) in the in-cluster eval Job.
# false skips it: the run gates composite-only (MCQ + RAGAS) and takes
# roughly half the time. Chart value: evals.job.judge.enabled. With
# either composite leg disabled, the judge leg must stay enabled (the
# chart refuses to render otherwise — nothing would gate).
EVAL_JUDGE_ENABLED ?= true
# -- Judge endpoint overrides for evals-in-cluster (chart values
# evals.job.judge.url / .model / .apiKey). Empty = self-judging: the
# deployed model server grades, no bearer token. Point at an external
# OpenAI-compatible endpoint with all three; the API key reaches helm
# the same way HF_TOKEN does (never committed).
EVAL_JUDGE_URL ?=
EVAL_JUDGE_MODEL ?=
EVAL_JUDGE_API_KEY ?=
# -- Judge smoke-run subset (chart values evals.job.judge.sample.*):
# randomly sample N questions per judge fixture set, seeded so reruns
# judge the same subset. 0 = judge every fixture (the gating default).
# Example: 15 correctness / 10 off-topic / 10 contrast cuts the judge
# leg's wall-clock roughly in half without disabling it.
EVAL_JUDGE_SAMPLE_QUESTIONS ?= 0
EVAL_JUDGE_SAMPLE_OFF_TOPIC ?= 0
EVAL_JUDGE_SAMPLE_CONTRAST ?= 0
EVAL_JUDGE_SAMPLE_SEED ?= 0
# DSPA name (chart values pipelines.name) — the run-pod service account
# and the ds-pipeline Route are named after it.
PIPELINES_NAME ?= noka-pipelines


PY_PACKAGES := packages/api packages/bootstrap packages/evals packages/osft-trainer packages/pipeline
UI_PACKAGE := noka-ui
# Application images built/pushed together (the chart references them all;
# the eval image backs the optional in-cluster eval Job).
APP_IMAGES := noka-bff noka-ui noka-bootstrap noka-llama-server noka-evals
# OSFT trainer image (GAP-12), deliberately separate from APP_IMAGES: the
# torch image is huge and only the fine-tuning TrainJob (chart: osft.enabled)
# needs it, so the default dev build/push paths skip it. CI publishes it
# through its own contract (build-osft-images / push-osft-images, wired to a
# path-filtered job in build-and-push.yaml).
OSFT_IMAGES := noka-osft-trainer

.PHONY: setup lint fmt test typecheck dev dev-api dev-ui containers-build containers-build-api containers-build-ui containers-build-bootstrap containers-build-llama-server containers-build-evals containers-build-osft containers-push-osft clean helm-dep helm-lint helm-template deploy deploy-sdg undeploy verify-deploy dev-compose version build-all-images push-all-images build-osft-images push-osft-images push-images build-and-deploy helm-install-test test-short-e2e evals-in-cluster pipelines-compile pipeline-run

## setup: install all dependencies (uv for Python, pnpm for the UI)
setup:
	@for pkg in $(PY_PACKAGES); do \
		echo ">> uv sync $$pkg"; \
		(cd $$pkg && uv sync) || exit 1; \
	done
# bootstrap's sdg extra (sdg_hub/openai/datasets) is installed in dev and
# CI too, not just the image: the SDG tests resolve the real bundled flows
# against the locked sdg_hub. The earlier flat-file/set_client breakage
# slipped through precisely because run_flows was only ever exercised via
# doubles — resolving the real flows is what keeps that from recurring.
	@echo ">> uv sync packages/bootstrap --extra sdg"
	@cd packages/bootstrap && uv sync --extra sdg
	pnpm install

## lint: ruff (Python) + eslint (UI)
lint:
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
		(cd $$pkg && uv run pytest) || exit 1; \
	done
	pnpm test

## dev-api: run the BFF locally (http://localhost:8000)
dev-api:
	cd packages/api && uv run uvicorn noka_bff:app --reload --host 0.0.0.0 --port 8000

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
containers-build: containers-build-api containers-build-ui containers-build-bootstrap containers-build-llama-server containers-build-evals

## version: print the release version (chart appVersion; CI image-tag source)
version:
	@awk -F'"' '/^appVersion:/ {print $$2}' chart/Chart.yaml

## build-all-images: CI contract — build all images at REGISTRY:VERSION
build-all-images:
	$(MAKE) containers-build IMAGE_REGISTRY=$(REGISTRY) IMAGE_TAG=$(VERSION)

## push-all-images: CI contract — push all images at REGISTRY:VERSION
## (PUSH_EXTRA_ARGS is set by CI for the TLS-less local Kind registry)
push-all-images:
	@for img in $(APP_IMAGES); do \
		echo ">> push $(REGISTRY)/$$img:$(VERSION)"; \
		$(CONTAINER_TOOL) push $(PUSH_EXTRA_ARGS) $(REGISTRY)/$$img:$(VERSION) || exit 1; \
	done

## build-osft-images: CI contract — build the osft trainer image at
## REGISTRY:VERSION. Separate from build-all-images so the default image
## set stays small; build-and-push.yaml runs this only when the training
## path changed (path-filtered job).
build-osft-images:
	$(MAKE) containers-build-osft IMAGE_REGISTRY=$(REGISTRY) IMAGE_TAG=$(VERSION)

## push-osft-images: CI contract — push the osft trainer image at REGISTRY:VERSION
push-osft-images:
	@for img in $(OSFT_IMAGES); do \
		echo ">> push $(REGISTRY)/$$img:$(VERSION)"; \
		$(CONTAINER_TOOL) push $(PUSH_EXTRA_ARGS) $(REGISTRY)/$$img:$(VERSION) || exit 1; \
	done

containers-build-api:
	$(CONTAINER_TOOL) build -t $(IMAGE_REGISTRY)/noka-bff:$(IMAGE_TAG) -f packages/api/Containerfile packages/api

# UI and bootstrap build from the repo root: the UI needs the pnpm workspace,
# the bootstrap image bakes in the corpus/ runbooks.
containers-build-ui:
	$(CONTAINER_TOOL) build -t $(IMAGE_REGISTRY)/noka-ui:$(IMAGE_TAG) -f packages/ui/Containerfile .

containers-build-bootstrap:
	$(CONTAINER_TOOL) build -t $(IMAGE_REGISTRY)/noka-bootstrap:$(IMAGE_TAG) -f packages/bootstrap/Containerfile .

containers-build-llama-server:
	$(CONTAINER_TOOL) build -t $(IMAGE_REGISTRY)/noka-llama-server:$(IMAGE_TAG) -f serving/llama-server/Containerfile serving/llama-server

# OSFT trainer (GAP-12): built on demand for GPU clusters running the
# TrainJob (chart: osft.enabled). Deliberately NOT part of
# containers-build / build-all-images — the torch image is huge and only
# the fine-tuning path needs it. Push with containers-push-osft (or the
# CI contract pair build-osft-images / push-osft-images).
containers-build-osft:
	$(CONTAINER_TOOL) build -t $(IMAGE_REGISTRY)/noka-osft-trainer:$(IMAGE_TAG) -f packages/osft-trainer/Containerfile .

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

## build-and-deploy: build + push all images at IMAGE_TAG (stable dev tag —
## no version bump), then deploy the same tag. The chart rolls pods on every
## upgrade, so the re-pushed same-tag images are served.
build-and-deploy:
	$(MAKE) containers-build
	$(MAKE) push-images
	$(MAKE) deploy

# ─── Helm / cluster deploy ─────────────────────────────────────────────
# Helm is the sole cluster install entry point; oc is used read-only by
# verify-deploy to discover route hosts.

GPU_VALUES := $(if $(filter gpu,$(SERVING_DEVICE)),-f chart/values-gpu.yaml,)
DEV_VALUES := $(if $(filter cpu-dev,$(SERVING_DEVICE)),-f chart/values-dev.yaml,)
DEVICE_VALUES := $(GPU_VALUES) $(DEV_VALUES)

# Value flags shared by deploy and the ogx-run-config checksum render
# (APPENG-7108): one definition so the checksum always hashes exactly the
# values being deployed, on every serving-device path. Recursive (=) so
# the expansion always reflects the inputs' final values.
HELM_VALUE_FLAGS = \
	--set global.imageRegistry=$(IMAGE_REGISTRY) \
	--set global.imageTag=$(IMAGE_TAG) \
	$(DEVICE_VALUES) \
	$(if $(HF_TOKEN),--set serving.hfToken=$${HF_TOKEN},) \
	$(if $(MODEL_URL),--set serving.cpu.modelUrl=$(MODEL_URL) --set serving.cpu.modelPath=/artifacts/models/$(notdir $(MODEL_URL)),) \
	$(if $(MODEL_NAME),--set serving.cpu.modelRegistry.modelName=$(MODEL_NAME),) \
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

## helm-template: render manifests for all serving paths, the
## sdg-enabled path, and the guardrails-, pipelines-, GSMA-, OSFT-, and
## eval-job-enabled paths (no TrustyAI or DSPO needed to render, only to
## deploy), and verify the OGX rollout checksum mechanism (APPENG-7108)
## through the same script `make deploy` uses: the ogx-run-config
## checksum must change with the config content and render as a pod
## annotation on the ogx-ai Deployment.
helm-template: helm-dep
	helm template $(HELM_RELEASE) chart/ -n $(NAMESPACE) > /dev/null
	helm template $(HELM_RELEASE) chart/ -n $(NAMESPACE) -f chart/values-gpu.yaml > /dev/null
	helm template $(HELM_RELEASE) chart/ -n $(NAMESPACE) -f chart/values-dev.yaml > /dev/null
	# cpu-dev + modelUrl: the model-sync hook's single-file (GGUF) branch
	# (APPENG-7114) — renders only with modelRegistry + mlflow enabled.
	helm template $(HELM_RELEASE) chart/ -n $(NAMESPACE) -f chart/values-dev.yaml --set serving.cpu.modelUrl=https://example.com/model.gguf > /dev/null
	helm template $(HELM_RELEASE) chart/ -n $(NAMESPACE) -f chart/values-gpu.yaml -f chart/values-sdg.yaml > /dev/null
	helm template $(HELM_RELEASE) chart/ -n $(NAMESPACE) --set guardrails.enabled=true > /dev/null
	helm template $(HELM_RELEASE) chart/ -n $(NAMESPACE) --set pipelines.enabled=true > /dev/null
	helm template $(HELM_RELEASE) chart/ -n $(NAMESPACE) --set corpus.gsma.enabled=true > /dev/null
	helm template $(HELM_RELEASE) chart/ -n $(NAMESPACE) --set osft.enabled=true > /dev/null
	helm template $(HELM_RELEASE) chart/ -n $(NAMESPACE) --set evals.job.enabled=true --set evals.job.runId=ci > /dev/null
	helm template $(HELM_RELEASE) chart/ -n $(NAMESPACE) -f chart/values-dev.yaml --set evals.job.enabled=true --set evals.job.runId=ci > /dev/null
	helm template $(HELM_RELEASE) chart/ -n $(NAMESPACE) --set mlflow.rbac.create=false --set evals.job.enabled=true --set evals.job.runId=ci > /dev/null
	helm template $(HELM_RELEASE) chart/ -n $(NAMESPACE) -f chart/values-dev.yaml --set global.prefixedServiceNames=true > /dev/null
	helm template $(HELM_RELEASE) chart/ -n $(NAMESPACE) -f chart/values-gpu.yaml -f chart/values-sdg.yaml --set global.prefixedServiceNames=true > /dev/null
	helm template $(HELM_RELEASE) chart/ -n $(NAMESPACE) --set guardrails.enabled=true --set global.prefixedServiceNames=true > /dev/null
	helm template $(HELM_RELEASE) chart/ -n $(NAMESPACE) --set pipelines.enabled=true --set global.prefixedServiceNames=true > /dev/null
	# Negative paths: the eval-job template's `fail` guards must reject
	# an enabled job without a runId, and one without the MLflow it logs
	# to — a render that silently succeeded would deploy a broken Job.
	if helm template $(HELM_RELEASE) chart/ -n $(NAMESPACE) --set evals.job.enabled=true >/dev/null 2>&1; then \
		echo "helm-template FAILED: evals.job.enabled without evals.job.runId must be rejected"; exit 1; fi
	if helm template $(HELM_RELEASE) chart/ -n $(NAMESPACE) --set evals.job.enabled=true --set evals.job.runId=ci --set mlflow.enabled=false >/dev/null 2>&1; then \
		echo "helm-template FAILED: evals.job.enabled without mlflow.enabled must be rejected"; exit 1; fi
	# Negative paths (APPENG-7133): the passthrough TLS combo is rejected
	# by route admission only after deploy, and an empty --base-model
	# fails only inside the trainer — both must fail the render instead.
	if helm template $(HELM_RELEASE) chart/ -n $(NAMESPACE) --set ui.route.tls.termination=passthrough >/dev/null 2>&1; then \
		echo "helm-template FAILED: ui.route.tls passthrough with insecureEdgeTerminationPolicy must be rejected"; exit 1; fi
	if helm template $(HELM_RELEASE) chart/ -n $(NAMESPACE) --set ogx-ai.enabled=false --set osft.enabled=true --set serving.modelId="" >/dev/null 2>&1; then \
		echo "helm-template FAILED: an empty --base-model TrainJob must be rejected"; exit 1; fi
	# Model-swap consistency guards (APPENG-7137): changing
	# serving.modelId without repointing ogx-ai.models.noka-llm.url, or
	# without recompiling chart/files/pipeline-manifest.yaml, must fail
	# the render — succeeding would deploy a chat path whose OGX pod
	# hangs in Init:0/1 (the ogx-ai subchart's wait-for-models init
	# container retries the stale predictor URL forever) and a
	# fine-tuning chain training the previous base model.
	if helm template $(HELM_RELEASE) chart/ -n $(NAMESPACE) --set serving.modelId=org/test-model >/dev/null 2>&1; then \
		echo "helm-template FAILED: serving.modelId swap with a stale ogx-ai.models.noka-llm.url must be rejected"; exit 1; fi
	# ogx guard heuristics (APPENG-7149): the URL-shape match must go
	# through the host's first DNS label, so FQDN and scheme-less
	# predictor spellings cannot bypass the guard — while a custom
	# external -vllm host (not a chart-rendered predictor, not the
	# in-cluster predictor port) still passes untouched.
	if helm template $(HELM_RELEASE) chart/ -n $(NAMESPACE) --set serving.modelId=org/test-model --set-string ogx-ai.models.noka-llm.url=http://gpt-oss-20b-vllm.default.svc.cluster.local:80/v1 >/dev/null 2>&1; then \
		echo "helm-template FAILED: serving.modelId swap with an FQDN ogx-ai.models.noka-llm.url must be rejected"; exit 1; fi
	if helm template $(HELM_RELEASE) chart/ -n $(NAMESPACE) --set serving.modelId=org/test-model --set-string ogx-ai.models.noka-llm.url=gpt-oss-20b-vllm:80/v1 >/dev/null 2>&1; then \
		echo "helm-template FAILED: serving.modelId swap with a scheme-less ogx-ai.models.noka-llm.url must be rejected"; exit 1; fi
	if ! helm template $(HELM_RELEASE) chart/ -n $(NAMESPACE) --set-string ogx-ai.models.noka-llm.url=http://shared-vllm:8000/v1 >/dev/null 2>&1; then \
		echo "helm-template FAILED: a custom external -vllm endpoint must pass the ogx guard"; exit 1; fi
	if helm template $(HELM_RELEASE) chart/ -n $(NAMESPACE) --set ogx-ai.enabled=false --set pipelines.enabled=true --set serving.modelId=org/test-model >/dev/null 2>&1; then \
		echo "helm-template FAILED: serving.modelId swap with a stale compiled pipeline manifest must be rejected"; exit 1; fi
	# Pipeline manifest guard anchor (APPENG-7149): a swap to a model id
	# that is a SUBSTRING of the old one (gpt-oss-20b of
	# openai/gpt-oss-20b) passed the old bare-substring guard vacuously
	# against a stale manifest — the anchored checkpoint-prefix check
	# must reject it.
	if helm template $(HELM_RELEASE) chart/ -n $(NAMESPACE) --set ogx-ai.enabled=false --set pipelines.enabled=true --set serving.modelId=gpt-oss-20b >/dev/null 2>&1; then \
		echo "helm-template FAILED: substring-colliding serving.modelId swap with a stale compiled pipeline manifest must be rejected"; exit 1; fi
	# Positive path: with ogx-ai out of the way (its guard is tested
	# above), the guardrails-config main model and the BFF's check model
	# must both follow serving.modelId's short name.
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
	# osft.baseModel precedence (APPENG-7133): an explicit osft.baseModel
	# must win over a set serving.modelId. The plain osft render above
	# proves only the fallback direction (serving.modelId used when
	# baseModel is empty) — an operand inversion of the template's
	# `default` would pass that check alone.
	OSFT_BASE="$$(helm template $(HELM_RELEASE) chart/ -n $(NAMESPACE) --set ogx-ai.enabled=false \
		--set osft.enabled=true --set osft.baseModel=org/explicit-base --set serving.modelId=org/test-model)"; \
	echo "$$OSFT_BASE" | grep -q -- "--base-model=org/explicit-base" \
		|| { echo "helm-template FAILED: explicit osft.baseModel must win over a set serving.modelId"; exit 1; }; \
	if echo "$$OSFT_BASE" | grep -q -- "--base-model=org/test-model"; then \
		echo "helm-template FAILED: serving.modelId leaked into --base-model despite an explicit osft.baseModel"; exit 1; fi; \
	echo "osft base-model precedence verified (explicit osft.baseModel wins over a set serving.modelId)"
	# Swapped-model cpu-dev render (APPENG-7133): the derivation helpers
	# must also render with a swapped model on the llama.cpp path — the
	# shared-volume GGUF path derives from serving.modelId's short name.
	CPU_DEV_SWAP="$$(helm template $(HELM_RELEASE) chart/ -n $(NAMESPACE) -f chart/values-dev.yaml --set serving.modelId=org/test-model)"; \
	echo "$$CPU_DEV_SWAP" | grep -q "/artifacts/models/test-model.gguf" \
		|| { echo "helm-template FAILED: cpu-dev GGUF path does not follow serving.modelId"; exit 1; }; \
	echo "cpu-dev swapped-model render verified (derived GGUF path follows serving.modelId)"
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
	# Only the parent chart's documents below: the subcharts read raw
	# values (their model URLs follow the toggle only via deploy-time
	# overrides — see chart/values-dev.yaml), so their renders
	# legitimately keep the short names. One subchart doc to keep an eye
	# on: the ogx-ai subchart's own run-config ConfigMap still renders
	# base_url: http://llama-server:8080/v1 under the toggle — harmless
	# while unmounted (the parent's ogx-run-config ConfigMap, which IS
	# mounted, is rewritten), but it must never be mounted without also
	# fixing its url; these assertions cannot see it.
	PREFIXED="$$(helm template $(HELM_RELEASE) chart/ -n $(NAMESPACE) -f chart/values-dev.yaml \
		--set guardrails.enabled=true --set pipelines.enabled=true \
		--set sdg.enabled=true --set sdg.teacher.enabled=true \
		--set evals.job.enabled=true --set evals.job.runId=ci \
		--set global.prefixedServiceNames=true)"; \
	PARENT="$$(printf '%s\n' "$$PREFIXED" | awk '/^# Source: .*\/charts\// { in_doc = 0; next } /^# Source: .*\/templates\// { in_doc = 1 } in_doc')"; \
	for svc in bff ui llama-server guardrails sdg-teacher; do \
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
	echo "$$PARENT" | grep -q '"http://$(HELM_RELEASE)-llama-server:8080"' \
		|| { echo "helm-template FAILED: eval-job MODEL_URL not release-prefixed"; exit 1; }; \
	echo "$$PARENT" | grep -q '"http://$(HELM_RELEASE)-llama-server:8080/v1"' \
		|| { echo "helm-template FAILED: eval-job EVAL_MODEL_API_URL not release-prefixed"; exit 1; }; \
	echo "$$PARENT" | grep -q '"http://$(HELM_RELEASE)-bff:8000"' \
		|| { echo "helm-template FAILED: eval-job BFF_URL not release-prefixed"; exit 1; }; \
	if echo "$$PARENT" | grep -q "http://bff:\|http://llama-server:\|http://guardrails:\|http://sdg-teacher:"; then \
		echo "helm-template FAILED: bare (unprefixed) in-cluster service URL left in the parent-chart render"; exit 1; fi; \
	PREFIXED_GPU_SDG="$$(helm template $(HELM_RELEASE) chart/ -n $(NAMESPACE) -f chart/values-gpu.yaml -f chart/values-sdg.yaml \
		--set global.prefixedServiceNames=true)"; \
	PARENT_GPU_SDG="$$(printf '%s\n' "$$PREFIXED_GPU_SDG" | awk '/^# Source: .*\/charts\// { in_doc = 0; next } /^# Source: .*\/templates\// { in_doc = 1 } in_doc')"; \
	if echo "$$PARENT_GPU_SDG" | grep -q "http://bff:\|http://llama-server:\|http://guardrails:\|http://sdg-teacher:"; then \
		echo "helm-template FAILED: bare (unprefixed) in-cluster service URL left in the gpu+sdg parent-chart render"; exit 1; fi; \
	echo "prefixed service names verified (services + ui nginx + bff envs + ogx config + sdg job + eval-job envs + pipeline manifest, cpu-dev and gpu+sdg flavors)"

## deploy: install/upgrade the release (helm-only cluster entry point).
## Injects a sha256 of the rendered ogx-run-config ConfigMap (plus the
## ogx-ai-env Secret, see scripts/ogx-run-config-checksum.sh) as the
## ogx-ai pod annotation noka.io/ogx-run-config-checksum (APPENG-7108):
## the ogx-ai subchart has no rollout hook of its own, so without it a
## run-config change (e.g. flipping guardrails.enabled) would leave stale
## OGX pods serving the old config. A failed checksum render is fatal —
## it must never be mistaken for "ogx-ai disabled".
## HELM_TIMEOUT must cover every hook the release waits on; the SDG job
## (deploy-sdg) is the one path whose hook budget exceeds the default.
deploy: helm-dep
	@set -e; \
	OGX_SHA="$$(sh scripts/ogx-run-config-checksum.sh $(HELM_RELEASE) chart/ $(NAMESPACE) $(HELM_VALUE_FLAGS))"; \
	if test -n "$$OGX_SHA"; then \
		echo "ogx-run-config checksum: $$OGX_SHA"; \
		OGX_SET="--set-string ogx-ai.podAnnotations.noka\.io/ogx-run-config-checksum=$$OGX_SHA"; \
	else \
		echo "ogx-ai disabled — no ogx-run-config in the render, skipping rollout checksum"; \
	fi; \
	helm upgrade --install $(HELM_RELEASE) chart/ \
		--namespace $(NAMESPACE) $(CREATE_NAMESPACE) \
		--timeout $(HELM_TIMEOUT) \
		$(HELM_VALUE_FLAGS) \
		$$OGX_SET
	@$(MAKE) --no-print-directory deploy-notes

## deploy-sdg: deploy the GPU+SDG path (gpt-oss-120b teacher + SDG Job).
## Helm waits synchronously on post-install hooks. The SDG job's budget
## is activeDeadlineSeconds=14400 (4h), and the teacher's weight download
## happens INSIDE that budget (the job polls the teacher for up to
## sdg.waitSeconds=3600 before generating), so a healthy run can
## legitimately take hours. The default 30m timeout would report the
## release FAILED while the job is still running — and the next same-tag
## redeploy would then kill the still-running job (before-hook-creation)
## and restart from zero. This target passes a timeout covering the job's
## full budget plus margin.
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
	# Sweep the mlflow-client-registry-read Role/RoleBinding
	# (templates/mlflow-rbac.yaml, name from mlflow.serviceAccount):
	# copies kubectl-apply-ed manually before the chart rendered them
	# carry no helm ownership annotations, so helm uninstall leaves them
	# behind and the next install aborts with "invalid ownership
	# metadata". --ignore-not-found keeps this a no-op when the release
	# owned (and helm already deleted) them.
	oc delete role,rolebinding mlflow-client-registry-read -n $(NAMESPACE) --ignore-not-found

## verify-deploy: post-install smoke test (routes + health + chat + helm test)
verify-deploy:
	@set -e; \
	helm status $(HELM_RELEASE) -n $(NAMESPACE) >/dev/null; \
	UI_HOST=$$(oc get route $(UI_ROUTE_NAME) -n $(NAMESPACE) -o jsonpath='{.spec.host}'); \
	echo "== UI =="; \
	curl -sf "https://$$UI_HOST/" >/dev/null && echo "UI: OK ($$UI_HOST)"; \
	echo "== BFF (via UI proxy) =="; \
	curl -sf "https://$$UI_HOST/health"; echo; \
	curl -sf "https://$$UI_HOST/ready"; echo; \
	echo "== OGX =="; \
	OGX_HOST=$$(oc get route ogx-ai -n $(NAMESPACE) -o jsonpath='{.spec.host}'); \
	curl -sf "https://$$OGX_HOST/v1/health"; echo; \
	echo "== chat smoke test =="; \
	CHAT=$$(curl -sf --max-time $(CHAT_SMOKE_TIMEOUT) -N -X POST "https://$$UI_HOST/api/chat" \
		-H 'Content-Type: application/json' \
		-d '{"message":"A cell site reports SITE_DOWN with three correlated alarms in five minutes. What is the triage procedure?"}'); \
	echo "$$CHAT" | head -c 400; echo; \
	echo "$$CHAT" | grep -q '"type": "delta"' \
		|| { echo "chat smoke FAILED: empty answer (no delta events)"; exit 1; }; \
	echo "$$CHAT" | grep -q '"status": "ok"' \
		|| { echo "chat smoke FAILED: degraded dependencies"; exit 1; }; \
	echo "== helm test =="; \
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
	fi

## helm-install-test: install the release for Kind PR E2E (chart/values-ci.yaml
## layered on chart/values-dev.yaml: dev-flag llama.cpp path — Kind has no
## serving operators — plus no Routes, no MLflow, small CI model; images from
## REGISTRY:VERSION)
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

## evals-in-cluster: run the eval legs as an in-cluster Job (APPENG-7099)
## against in-cluster endpoints — no port-forward. The Job logs its gating
## metrics to the platform MLflow and runs the promotion gate itself, so
## its completion status is the gate verdict. Requires the noka-evals
## image to be built and pushed (make containers-build-evals push-images)
## and the release deployed (make deploy). Requires an oc login. The wait
## logic lives in a bash script (Makefile recipes run under /bin/sh; the
## poll loop's transient-error handling needs bash).
evals-in-cluster: private export EVAL_JUDGE_URL := $(value EVAL_JUDGE_URL)
evals-in-cluster: private export EVAL_JUDGE_MODEL := $(value EVAL_JUDGE_MODEL)
evals-in-cluster: private export EVAL_JUDGE_API_KEY := $(value EVAL_JUDGE_API_KEY)
evals-in-cluster: helm-dep
	NAMESPACE=$(NAMESPACE) HELM_RELEASE=$(HELM_RELEASE) EVAL_JOB_WAIT=$(EVAL_JOB_WAIT) EVAL_MCQ_ENABLED=$(EVAL_MCQ_ENABLED) EVAL_RAGAS_ENABLED=$(EVAL_RAGAS_ENABLED) EVAL_JUDGE_ENABLED=$(EVAL_JUDGE_ENABLED) EVAL_JUDGE_SAMPLE_QUESTIONS=$(EVAL_JUDGE_SAMPLE_QUESTIONS) EVAL_JUDGE_SAMPLE_OFF_TOPIC=$(EVAL_JUDGE_SAMPLE_OFF_TOPIC) EVAL_JUDGE_SAMPLE_CONTRAST=$(EVAL_JUDGE_SAMPLE_CONTRAST) EVAL_JUDGE_SAMPLE_SEED=$(EVAL_JUDGE_SAMPLE_SEED) bash scripts/ci/run-evals-in-cluster.sh

# Fine-tuning pipeline (APPENG-7105). The chart renders the compiled
# Pipeline/PipelineVersion CRs from chart/files/pipeline-manifest.yaml —
# a build artifact regenerated by pipelines-compile whenever anything it
# bakes changes (images, base model, serving shape, MLflow endpoints).
# The namespace is not baked: the chart substitutes the Helm release
# namespace at render time, so the manifest serves every namespace.
# SERVING_DEVICE is honored the same way as deploy, so the GPU path
# compiles the GPU serving shape (tolerations, args, resources).
PIPELINE_COMPILE_VALUES := $(if $(filter gpu,$(SERVING_DEVICE)),--values ../../chart/values.yaml --values ../../chart/values-gpu.yaml,)
# Pipeline parameter overrides for pipeline-run, e.g.
# PIPELINE_PARAMS="--param epochs=5 --param learning-rate=5e-5"
PIPELINE_PARAMS ?=

## pipelines-compile: regenerate chart/files/pipeline-manifest.yaml from
## chart values (single source of truth) and commit the result
pipelines-compile:
	cd packages/pipeline && uv run python -m noka_pipeline.compile \
		$(PIPELINE_COMPILE_VALUES)

## pipeline-run: submit a fine-tuning pipeline run against the deployed
## DSPA (requires pipelines.enabled release, an oc login with pipeline
## RBAC, and the noka images built+pushed). Progress: the OpenShift AI
## pipeline-run UI.
pipeline-run:
	cd packages/pipeline && uv run python -m noka_pipeline.trigger \
		--host https://$$(oc get route ds-pipeline-$(PIPELINES_NAME) -n $(NAMESPACE) -o jsonpath='{.spec.host}') \
		--token $$(oc whoami -t) \
		--namespace $(NAMESPACE) $(PIPELINE_PARAMS)

## dev-compose: full local stack via podman-compose (CPU path)
dev-compose:
	$(CONTAINER_TOOL)-compose up --build

## clean: remove build and cache artifacts
clean:
	rm -rf packages/ui/dist packages/ui/node_modules
	find packages -name __pycache__ -type d -prune -exec rm -rf {} +
	rm -rf packages/*/.pytest_cache packages/*/.ruff_cache
