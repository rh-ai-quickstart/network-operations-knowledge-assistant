#!/usr/bin/env bash
# Helm chart render & guard checks invoked by `make helm-template`.
# pipefail is off: `grep -q` exits at the first hit and SIGPIPEs the
# writer. With pipefail that write error fails the check even when the
# pattern is present (full-chart renders are large enough to hit it).
set -eu

HELM_RELEASE="${HELM_RELEASE:-noka}"
NAMESPACE="${NAMESPACE:-noka}"
BARE_SERVICE_URL_PATTERN='http://bff:\|http://bff/\|http://llama-server:\|http://llama-server/\|http://guardrails:\|http://guardrails/\|http://sdg-teacher:\|http://sdg-teacher/\|http://embedding-vllm:\|http://embedding-vllm/'

helm template "$HELM_RELEASE" chart/ -n "$NAMESPACE" >/dev/null
helm template "$HELM_RELEASE" chart/ -n "$NAMESPACE" -f chart/values-gpu.yaml >/dev/null
helm template "$HELM_RELEASE" chart/ -n "$NAMESPACE" -f chart/values-dev.yaml >/dev/null
helm template "$HELM_RELEASE" chart/ -n "$NAMESPACE" -f chart/values-dev.yaml --set serving.cpu.modelUrl=https://example.com/model.gguf >/dev/null
helm template "$HELM_RELEASE" chart/ -n "$NAMESPACE" -f chart/values-gpu.yaml -f chart/values-sdg.yaml >/dev/null
helm template "$HELM_RELEASE" chart/ -n "$NAMESPACE" --set guardrails.enabled=true >/dev/null

GUARDRAILS="$(helm template "$HELM_RELEASE" chart/ -n "$NAMESPACE" \
	--set guardrails.enabled=true --show-only templates/guardrails.yaml)"
printf '%s\n' "$GUARDRAILS" | grep -qx 'kind: Deployment'
printf '%s\n' "$GUARDRAILS" | grep -qx 'kind: Service'
if printf '%s\n' "$GUARDRAILS" | grep -qx 'kind: NemoGuardrails'; then exit 1; fi
sh scripts/helm-reject.sh "guarded chat requires ogx-ai.route.enabled=false" \
	template "$HELM_RELEASE" chart/ -n "$NAMESPACE" --set guardrails.enabled=true --set ogx-ai.route.enabled=true

helm template "$HELM_RELEASE" chart/ -n "$NAMESPACE" --set pipelines.enabled=true >/dev/null
# EvalHub renders only when the own-instance gate asks for it, and helm
# owns it from then on: uninstall removes it with the release.
if helm template "$HELM_RELEASE" chart/ -n "$NAMESPACE" -s templates/evalhub.yaml \
	| grep -qx 'kind: EvalHub'; then exit 1; fi
EVALHUB="$(helm template "$HELM_RELEASE" chart/ -n "$NAMESPACE" \
	--set pipelines.enabled=true --set pipelines.gate.create=true --show-only templates/evalhub.yaml)"
printf '%s\n' "$EVALHUB" | grep -qx 'kind: EvalHub'
printf '%s\n' "$EVALHUB" | grep -q 'helm.sh/chart'
helm template "$HELM_RELEASE" chart/ -n "$NAMESPACE" --set corpus.gsma.enabled=true >/dev/null
helm template "$HELM_RELEASE" chart/ -n "$NAMESPACE" --set osft.enabled=true >/dev/null
helm template "$HELM_RELEASE" chart/ -n "$NAMESPACE" --set embedding.provider=vllm >/dev/null
helm template "$HELM_RELEASE" chart/ -n "$NAMESPACE" --set evals.job.enabled=true --set evals.job.runId=ci >/dev/null
helm template "$HELM_RELEASE" chart/ -n "$NAMESPACE" -f chart/values-dev.yaml --set evals.job.enabled=true --set evals.job.runId=ci >/dev/null
helm template "$HELM_RELEASE" chart/ -n "$NAMESPACE" --set mlflow.rbac.create=false --set evals.job.enabled=true --set evals.job.runId=ci >/dev/null
helm template "$HELM_RELEASE" chart/ -n "$NAMESPACE" -f chart/values-dev.yaml --set global.prefixedServiceNames=true --set "ogx-ai.models.noka-llm.url=http://${HELM_RELEASE}-llama-server:8080/v1" >/dev/null
helm template "$HELM_RELEASE" chart/ -n "$NAMESPACE" -f chart/values-gpu.yaml -f chart/values-sdg.yaml --set global.prefixedServiceNames=true >/dev/null
helm template "$HELM_RELEASE" chart/ -n "$NAMESPACE" --set guardrails.enabled=true --set global.prefixedServiceNames=true >/dev/null
helm template "$HELM_RELEASE" chart/ -n "$NAMESPACE" --set pipelines.enabled=true --set global.prefixedServiceNames=true >/dev/null

for component in bff ui; do
	IDLE="$(helm template "$HELM_RELEASE" chart/ -s "templates/${component}.yaml")"
	echo "$IDLE" | grep -q '^  replicas: 0$'
	PROMOTED="$(helm template "$HELM_RELEASE" chart/ -f chart/values-gpu.yaml \
		--set-string serving.promotedCheckpointUri=s3://artifacts/models/openai/gpt-oss-20b/osft/ci \
		--set llm-service.models.gpt-oss-20b.enabled=false -s "templates/${component}.yaml")"
	echo "$PROMOTED" | grep -q '^  replicas: 1$'
	echo "$PROMOTED" | grep -q 'name: wait-for-promoted-predictor'
done

sh scripts/helm-reject.sh "evals.job.runId must be set when evals.job.enabled=true" \
	template "$HELM_RELEASE" chart/ -n "$NAMESPACE" --set evals.job.enabled=true
sh scripts/helm-reject.sh "evals.job.enabled requires mlflow.enabled=true" \
	template "$HELM_RELEASE" chart/ -n "$NAMESPACE" --set evals.job.enabled=true --set evals.job.runId=ci --set mlflow.enabled=false
sh scripts/helm-reject.sh "insecureEdgeTerminationPolicy is only valid with edge/reencrypt" \
	template "$HELM_RELEASE" chart/ -n "$NAMESPACE" --set ui.route.tls.termination=passthrough
helm template "$HELM_RELEASE" chart/ -n "$NAMESPACE" --set ui.route.tls.termination=passthrough --set ui.route.tls.insecureEdgeTerminationPolicy=null >/dev/null
sh scripts/helm-reject.sh "osft: --base-model would render empty" \
	template "$HELM_RELEASE" chart/ -n "$NAMESPACE" --set ogx-ai.enabled=false --set osft.enabled=true --set serving.modelId=""

APIS='trainer.kubeflow.org/v1alpha1/TrainJob trainer.kubeflow.org/v1alpha1/TrainingRuntime datasciencepipelinesapplications.opendatahub.io/v1/DataSciencePipelinesApplication pipelines.kubeflow.org/v2beta1/Pipeline pipelines.kubeflow.org/v2beta1/PipelineVersion'
ALL_APIS="$(printf '%s\n' $APIS | paste -sd, -)"
helm template "$HELM_RELEASE" chart/ -n "$NAMESPACE" --api-versions v1/Namespace >/dev/null
helm template "$HELM_RELEASE" chart/ -n "$NAMESPACE" --set osft.enabled=true \
	--api-versions trainer.kubeflow.org/v1alpha1/TrainJob >/dev/null
helm template "$HELM_RELEASE" chart/ -n "$NAMESPACE" --set osft.enabled=true --set osft.trainJob.enabled=false \
	--api-versions "v1/Namespace,trainer.kubeflow.org/v1alpha1/TrainingRuntime" >/dev/null
RUNTIME="$(helm template "$HELM_RELEASE" chart/ -n "$NAMESPACE" --set pipelines.enabled=true \
	--api-versions "v1/Namespace,${ALL_APIS}" -s templates/osft-trainingruntime.yaml)"
printf '%s\n' "$RUNTIME" | grep -q '^kind: TrainingRuntime$'
for missing_api in $APIS; do
	AVAILABLE="$(printf '%s\n' $APIS | grep -Fvx "$missing_api" | paste -sd, -)"
	sh scripts/helm-reject.sh "Cluster does not serve $missing_api" \
		template "$HELM_RELEASE" chart/ -n "$NAMESPACE" --set pipelines.enabled=true \
		--api-versions "v1/Namespace,kubeflow.org/v1/PyTorchJob,${AVAILABLE}"
done
echo "Trainer and DSPA API discovery verified"

sh scripts/helm-reject.sh "names an llm-service predictor" \
	template "$HELM_RELEASE" chart/ -n "$NAMESPACE" --set serving.modelId=org/test-model
sh scripts/helm-reject.sh "names an llm-service predictor" \
	template "$HELM_RELEASE" chart/ -n "$NAMESPACE" --set serving.modelId=org/test-model --set-string ogx-ai.models.noka-llm.url=http://gpt-oss-20b-vllm.default.svc.cluster.local:80/v1
sh scripts/helm-reject.sh "names an llm-service predictor" \
	template "$HELM_RELEASE" chart/ -n "$NAMESPACE" --set serving.modelId=org/test-model --set-string ogx-ai.models.noka-llm.url=gpt-oss-20b-vllm:80/v1
sh scripts/helm-reject.sh "names an llm-service predictor" \
	template "$HELM_RELEASE" chart/ -n "$NAMESPACE" --set serving.modelId=org/test-model --set-string ogx-ai.models.noka-llm.url=http://gpt-oss-20b-vllm/v1
sh scripts/helm-reject.sh "names an llm-service predictor" \
	template "$HELM_RELEASE" chart/ -n "$NAMESPACE" --set serving.modelId=org/test-model --set-string ogx-ai.models.noka-llm.url=http://gpt-oss-20b-vllm:8080/v1
sh scripts/helm-reject.sh "names an llm-service predictor" \
	template "$HELM_RELEASE" chart/ -n "$NAMESPACE" --set-string ogx-ai.models.noka-llm.url=http://old-model-vllm/v1
if ! helm template "$HELM_RELEASE" chart/ -n "$NAMESPACE" --set-string ogx-ai.models.noka-llm.url=http://shared-vllm:8000/v1 >/dev/null 2>&1; then
	echo "helm-template FAILED: a custom external -vllm endpoint must pass the ogx guard"; exit 1
fi
if ! helm template "$HELM_RELEASE" chart/ -n "$NAMESPACE" --set-string ogx-ai.models.noka-llm.url=http://shared-vllm.mycompany.com/v1 >/dev/null 2>&1; then
	echo "helm-template FAILED: an external port-80 -vllm endpoint must pass the ogx guard"; exit 1
fi
sh scripts/helm-reject.sh "does not match the manifest's checkpoint prefix" \
	template "$HELM_RELEASE" chart/ -n "$NAMESPACE" --set ogx-ai.enabled=false --set pipelines.enabled=true --set serving.modelId=org/test-model
sh scripts/helm-reject.sh "does not match the manifest's checkpoint prefix" \
	template "$HELM_RELEASE" chart/ -n "$NAMESPACE" --set ogx-ai.enabled=false --set pipelines.enabled=true --set serving.modelId=gpt-oss-20b
if helm template "$HELM_RELEASE" chart/ -n "$NAMESPACE" --set pipelines.enabled=true --set pipelines.pipelineName=wrong-name >/dev/null 2>&1; then
	echo "helm-template FAILED: a pipelines.pipelineName override diverging from the compiled manifest must be rejected"; exit 1
fi
if ! helm template "$HELM_RELEASE" chart/ -n "$NAMESPACE" --set pipelines.enabled=true --set pipelines.pipelineName=noka-fine-tuning >/dev/null 2>&1; then
	echo "helm-template FAILED: a pipelines.pipelineName override matching the compiled manifest must pass the guard"; exit 1
fi
sh scripts/helm-reject.sh "does not match the manifest's EVAL_EMBEDDING_MODEL" \
	template "$HELM_RELEASE" chart/ -n "$NAMESPACE" --set pipelines.enabled=true --set embedding.provider=vllm
sh scripts/helm-reject.sh "does not match the manifest's EVAL_EMBEDDING_MODEL" \
	template "$HELM_RELEASE" chart/ -n "$NAMESPACE" --set pipelines.enabled=true --set-string embedding.modelId=farbodtavakkoli/OTel-Embedding-600M
if ! helm template "$HELM_RELEASE" chart/ -n "$NAMESPACE" --set pipelines.enabled=true --set-string embedding.modelId=farbodtavakkoli/OTel-Embedding-109M >/dev/null 2>&1; then
	echo "helm-template FAILED: an embedding.modelId override matching the compiled manifest must pass the guard"; exit 1
fi

PIPELINES_PREFIXED="$(helm template "$HELM_RELEASE" chart/ -n "$NAMESPACE" \
	--set pipelines.enabled=true --set global.prefixedServiceNames=true)"
echo "$PIPELINES_PREFIXED" | grep -q "value: http://${HELM_RELEASE}-sdg-teacher:80/v1" \
	|| { echo "helm-template FAILED: pipeline manifest sdg-teacher URL not release-prefixed"; exit 1; }
if echo "$PIPELINES_PREFIXED" | grep -q "http://sdg-teacher:"; then
	echo "helm-template FAILED: bare sdg-teacher URL left in the prefixed pipeline manifest render"; exit 1
fi

MODEL_SWAP="$(helm template "$HELM_RELEASE" chart/ -n "$NAMESPACE" --set ogx-ai.enabled=false \
	--set guardrails.enabled=true --set serving.modelId=org/test-model)"
test -n "$MODEL_SWAP" || { echo "helm-template FAILED: model-swap positive render failed"; exit 1; }
echo "$MODEL_SWAP" | grep -q "model: test-model$" \
	|| { echo "helm-template FAILED: guardrails config main model does not follow serving.modelId"; exit 1; }
echo "$MODEL_SWAP" | grep -A1 "name: GUARDRAILS_CHECK_MODEL" | grep -q '"test-model"' \
	|| { echo "helm-template FAILED: BFF GUARDRAILS_CHECK_MODEL does not follow serving.modelId"; exit 1; }
echo "$MODEL_SWAP" | grep -q '"http://test-model-vllm:80/health"' \
	|| { echo "helm-template FAILED: BFF MODEL_HEALTH_URL does not follow serving.modelId"; exit 1; }
echo "model-swap guards verified"

OSFT_BASE="$(helm template "$HELM_RELEASE" chart/ -n "$NAMESPACE" --set ogx-ai.enabled=false \
	--set osft.enabled=true --set osft.baseModel=org/explicit-base --set serving.modelId=org/test-model)"
echo "$OSFT_BASE" | grep -q -- "--base-model=org/explicit-base" \
	|| { echo "helm-template FAILED: explicit osft.baseModel must win over a set serving.modelId"; exit 1; }
if echo "$OSFT_BASE" | grep -q -- "--base-model=org/test-model"; then
	echo "helm-template FAILED: serving.modelId leaked into --base-model despite an explicit osft.baseModel"; exit 1
fi

CPU_DEV_SWAP="$(helm template "$HELM_RELEASE" chart/ -n "$NAMESPACE" -f chart/values-dev.yaml --set serving.modelId=org/test-model)"
echo "$CPU_DEV_SWAP" | grep -q "/artifacts/models/test-model.gguf" \
	|| { echo "helm-template FAILED: cpu-dev GGUF path does not follow serving.modelId"; exit 1; }

EMBED_INLINE="$(helm template "$HELM_RELEASE" chart/ -n "$NAMESPACE")"
echo "$EMBED_INLINE" | grep -q 'model_id: farbodtavakkoli/OTel-Embedding-109M' \
	|| { echo "helm-template FAILED: default embedding model not in the ogx run-config"; exit 1; }
echo "$EMBED_INLINE" | grep -q 'provider_id: sentence-transformers' \
	|| { echo "helm-template FAILED: inline default must register the embedding under sentence-transformers"; exit 1; }
echo "$EMBED_INLINE" | grep -q 'model_type: embedding' \
	|| { echo "helm-template FAILED: embedding model not registered with model_type embedding"; exit 1; }
echo "$EMBED_INLINE" | grep -q 'embedding_dimension: 768' \
	|| { echo "helm-template FAILED: embedding registration missing the dimension metadata"; exit 1; }
echo "$EMBED_INLINE" | grep -q 'sentence-transformers/farbodtavakkoli/OTel-Embedding-109M' \
	|| { echo "helm-template FAILED: seed job EMBEDDING_MODEL not derived from the embedding values"; exit 1; }
if echo "$EMBED_INLINE" | grep -q 'app: embedding-vllm'; then
	echo "helm-template FAILED: embedding-vllm workload rendered while embedding.provider is inline"; exit 1
fi

EMBED_VLLM_CFG="$(helm template "$HELM_RELEASE" chart/ -n "$NAMESPACE" --set embedding.provider=vllm \
	--set-string embedding.modelId=farbodtavakkoli/OTel-Embedding-600M --set embedding.dimension=1024 \
	-s templates/ogx-run-config.yaml -s templates/seed.yaml)"
echo "$EMBED_VLLM_CFG" | grep -q 'provider_id: embedding-vllm' \
	|| { echo "helm-template FAILED: vllm render must register the embedding under embedding-vllm"; exit 1; }
echo "$EMBED_VLLM_CFG" | grep -q 'base_url: http://embedding-vllm:80/v1' \
	|| { echo "helm-template FAILED: vllm render must point OGX at the embedding-vllm Service"; exit 1; }
echo "$EMBED_VLLM_CFG" | grep -q 'embedding_dimension: 1024' \
	|| { echo "helm-template FAILED: embedding dimension does not follow embedding.dimension"; exit 1; }
echo "$EMBED_VLLM_CFG" | grep -q 'embedding-vllm/farbodtavakkoli/OTel-Embedding-600M' \
	|| { echo "helm-template FAILED: seed job EMBEDDING_MODEL not provider-prefixed on the vllm path"; exit 1; }
if echo "$EMBED_VLLM_CFG" | grep -q 'inline::sentence-transformers'; then
	echo "helm-template FAILED: inline embedding provider rendered while embedding.provider is vllm"; exit 1
fi

EMBED_VLLM_SVC="$(helm template "$HELM_RELEASE" chart/ -n "$NAMESPACE" --set embedding.provider=vllm \
	--set-string embedding.modelId=farbodtavakkoli/OTel-Embedding-600M --set embedding.dimension=1024 \
	-s templates/embedding-vllm.yaml)"
echo "$EMBED_VLLM_SVC" | grep -A1 -- '- --runner' | grep -q 'pooling' \
	|| { echo "helm-template FAILED: embedding-vllm not started with --runner pooling"; exit 1; }
echo "$EMBED_VLLM_SVC" | grep -A1 -- '- --served-model-name' | grep -q 'farbodtavakkoli/OTel-Embedding-600M' \
	|| { echo "helm-template FAILED: embedding-vllm --served-model-name does not follow embedding.modelId"; exit 1; }
sh scripts/helm-reject.sh "embedding.provider must be" \
	template "$HELM_RELEASE" chart/ -n "$NAMESPACE" --set embedding.provider=tei
sh scripts/helm-reject.sh "embedding.dimension must be a positive integer" \
	template "$HELM_RELEASE" chart/ -n "$NAMESPACE" --set embedding.dimension=0
sh scripts/helm-reject.sh "embedding.dimension must be a positive integer" \
	template "$HELM_RELEASE" chart/ -n "$NAMESPACE" --set-string embedding.dimension=wide
echo "embedding provider verified"

SDG_TEACHER="$(helm template "$HELM_RELEASE" chart/ -n "$NAMESPACE" -f chart/values-gpu.yaml -f chart/values-sdg.yaml -s templates/sdg-teacher.yaml)"
echo "$SDG_TEACHER" | grep -q 'mountPath: /dev/shm' \
	|| { echo "helm-template FAILED: sdg-teacher /dev/shm mount missing"; exit 1; }
echo "$SDG_TEACHER" | grep -A3 '^        - name: shm$' | grep -q 'medium: Memory' \
	|| { echo "helm-template FAILED: sdg-teacher shm volume is not Memory-backed"; exit 1; }
echo "$SDG_TEACHER" | grep -q 'nvidia.com/gpu.product: NVIDIA-L40S' \
	|| { echo "helm-template FAILED: sdg-teacher nodeSelector not rendered from the GPU+SDG overlay"; exit 1; }
SDG_JOB="$(helm template "$HELM_RELEASE" chart/ -n "$NAMESPACE" -f chart/values-gpu.yaml -f chart/values-sdg.yaml -s templates/sdg.yaml)"
echo "$SDG_JOB" | grep -A1 'name: HOME' | grep -q 'value: /tmp' \
	|| { echo "helm-template FAILED: sdg Job HOME env missing or not /tmp"; exit 1; }
echo "$SDG_JOB" | grep -A1 'name: HF_HOME' | grep -q 'value: /tmp' \
	|| { echo "helm-template FAILED: sdg Job HF_HOME env missing or not under /tmp"; exit 1; }
echo "$SDG_TEACHER" | grep -q 'runAsNonRoot: true' \
	|| { echo "helm-template FAILED: sdg-teacher missing container securityContext"; exit 1; }
echo "$SDG_JOB" | grep -q 'runAsNonRoot: true' \
	|| { echo "helm-template FAILED: sdg Job missing container securityContext"; exit 1; }
if echo "$SDG_TEACHER" | grep -q 'noka.io/helm-revision'; then
	echo "helm-template FAILED: sdg-teacher still rolls on every helm upgrade"; exit 1
fi
echo "gpu+sdg render verified"

for tpl in bff ui bootstrap seed model-sync test-model-access; do
	DOC="$(helm template "$HELM_RELEASE" chart/ -n "$NAMESPACE" -s "templates/${tpl}.yaml")"
	test -n "$DOC" || { echo "helm-template FAILED: templates/${tpl}.yaml rendered empty"; exit 1; }
	echo "$DOC" | grep -q 'allowPrivilegeEscalation: false' \
		|| { echo "helm-template FAILED: ${tpl} missing allowPrivilegeEscalation: false"; exit 1; }
	echo "$DOC" | grep -q 'runAsNonRoot: true' \
		|| { echo "helm-template FAILED: ${tpl} missing runAsNonRoot: true"; exit 1; }
done
for tpl_extra in "llama-server:-f chart/values-dev.yaml" "eval-job:--set evals.job.enabled=true --set evals.job.runId=ci" "osft-trainingruntime:--set osft.enabled=true" "embedding-vllm:--set embedding.provider=vllm"; do
	tpl="${tpl_extra%%:*}"
	flags="${tpl_extra#*:}"
	# shellcheck disable=SC2086
	DOC="$(helm template "$HELM_RELEASE" chart/ -n "$NAMESPACE" $flags -s "templates/${tpl}.yaml")"
	test -n "$DOC" || { echo "helm-template FAILED: templates/${tpl}.yaml rendered empty ($flags)"; exit 1; }
	echo "$DOC" | grep -q 'allowPrivilegeEscalation: false' \
		|| { echo "helm-template FAILED: ${tpl} missing allowPrivilegeEscalation: false"; exit 1; }
	echo "$DOC" | grep -q 'runAsNonRoot: true' \
		|| { echo "helm-template FAILED: ${tpl} missing runAsNonRoot: true"; exit 1; }
done

CPU_RENDER="$(helm template "$HELM_RELEASE" chart/ -n "$NAMESPACE")"
if echo "$CPU_RENDER" | grep -q 'huggingface-secret'; then
	echo "helm-template FAILED: huggingface-secret still rendered"; exit 1
fi
RUNTIME="$(helm template "$HELM_RELEASE" chart/ -n "$NAMESPACE" -s charts/llm-service/templates/serving-runtime.yaml)"
echo "$RUNTIME" | grep -A5 'name: HF_TOKEN' | grep -q 'name: hf-token' \
	|| { echo "helm-template FAILED: ServingRuntime does not reference the hf-token Secret"; exit 1; }
echo "$RUNTIME" | grep -A5 'name: HF_TOKEN' | grep -q 'optional: true' \
	|| { echo "helm-template FAILED: hf-token reference is not optional"; exit 1; }
echo "$CPU_RENDER" | grep -q 'noka.io/helm-revision' \
	|| { echo "helm-template FAILED: app pods lost the helm-revision annotation"; exit 1; }
echo "secrets hygiene verified"

sh scripts/helm-reject.sh "serving.hfToken is unsupported" \
	template "$HELM_RELEASE" chart/ -n "$NAMESPACE" --set serving.hfToken=hf-render-guard
sh scripts/helm-reject.sh "evals.job.judge.apiKey is unsupported" \
	template "$HELM_RELEASE" chart/ -n "$NAMESPACE" --set evals.job.judge.apiKey=judge-render-guard
sh scripts/helm-reject.sh "llm-service.secret.hf_token is unsupported" \
	template "$HELM_RELEASE" chart/ -n "$NAMESPACE" --set llm-service.secret.hf_token=hf-render-guard
sh scripts/helm-reject.sh "ogx-ai.secrets is unsupported" \
	template "$HELM_RELEASE" chart/ -n "$NAMESPACE" --set ogx-ai.secrets.OGX_API_KEY=ogx-render-guard

EVAL="$(helm template "$HELM_RELEASE" chart/ -n "$NAMESPACE" -s templates/eval-job.yaml \
	--set evals.job.enabled=true --set evals.job.runId=secret-refs \
	--set serving.hfTokenSecret=existing-hf --set evals.job.judge.secretName=existing-judge)"
echo "$EVAL" | grep -A5 'name: HF_TOKEN' | grep -q 'name: "existing-hf"'
echo "$EVAL" | grep -A5 'name: EVAL_JUDGE_API_KEY' | grep -q 'name: "existing-judge"'
OGX="$(helm template "$HELM_RELEASE" chart/ -n "$NAMESPACE" --set 'ogx-ai.extraSecretRefs[0].name=existing-ogx')"
echo "$OGX" | grep -A1 'secretRef:' | grep -q 'name: existing-ogx'

SHA_OFF="$(sh scripts/ogx-run-config-checksum.sh "$HELM_RELEASE" chart/ "$NAMESPACE")"
SHA_ON="$(sh scripts/ogx-run-config-checksum.sh "$HELM_RELEASE" chart/ "$NAMESPACE" --set guardrails.enabled=true)"
test -n "$SHA_OFF" && test -n "$SHA_ON" \
	|| { echo "helm-template FAILED: ogx-run-config checksum not produced"; exit 1; }
test "$SHA_OFF" != "$SHA_ON" \
	|| { echo "helm-template FAILED: ogx-run-config checksum unchanged when guardrails.enabled flips"; exit 1; }
helm template "$HELM_RELEASE" chart/ -n "$NAMESPACE" --set guardrails.enabled=true \
	--set-string "ogx-ai.podAnnotations.noka\.io/ogx-run-config-checksum=${SHA_ON}" \
	| grep -q "noka.io/ogx-run-config-checksum: ${SHA_ON}" \
	|| { echo "helm-template FAILED: ogx-run-config checksum annotation missing from ogx-ai Deployment"; exit 1; }
echo "ogx-run-config checksum verified"

RUNCFG="$(helm template "$HELM_RELEASE" chart/ -n "$NAMESPACE" -s templates/ogx-run-config.yaml)"
echo "$RUNCFG" | grep -A7 'provider_type: inline::auto' | grep -q 'clean_text: false' \
	|| { echo "helm-template FAILED: inline::auto file processor must render clean_text: false"; exit 1; }

PREFIXED="$(helm template "$HELM_RELEASE" chart/ -n "$NAMESPACE" -f chart/values-dev.yaml \
	--set guardrails.enabled=true \
	--set sdg.enabled=true --set sdg.teacher.enabled=true \
	--set evals.job.enabled=true --set evals.job.runId=ci \
	--set embedding.provider=vllm \
	--set global.prefixedServiceNames=true \
	--set "ogx-ai.models.noka-llm.url=http://${HELM_RELEASE}-llama-server:8080/v1")"
PARENT="$(printf '%s\n' "$PREFIXED" | awk '/^# Source: .*\/charts\// { in_doc = 0; next } /^# Source: .*\/templates\// { in_doc = 1 } in_doc')"
for svc in bff ui llama-server guardrails sdg-teacher embedding-vllm; do
	echo "$PARENT" | grep -q "name: ${HELM_RELEASE}-${svc}" \
		|| { echo "helm-template FAILED: Service ${svc} not release-prefixed"; exit 1; }
done
echo "$PARENT" | grep -q "proxy_pass http://${HELM_RELEASE}-bff:8000" \
	|| { echo "helm-template FAILED: UI nginx upstream not release-prefixed"; exit 1; }
echo "$PARENT" | grep -q "\"http://${HELM_RELEASE}-guardrails:8000\"" \
	|| { echo "helm-template FAILED: BFF guardrails URL not release-prefixed"; exit 1; }
echo "$PARENT" | grep -q "\"http://${HELM_RELEASE}-llama-server:8080/health\"" \
	|| { echo "helm-template FAILED: bff.modelHealthUrl not release-prefixed"; exit 1; }
echo "$PARENT" | grep -q "base_url: http://${HELM_RELEASE}-llama-server:8080/v1" \
	|| { echo "helm-template FAILED: OGX model URL not release-prefixed"; exit 1; }
echo "$PARENT" | grep -q "moderation_endpoint: http://${HELM_RELEASE}-bff:8000/moderations" \
	|| { echo "helm-template FAILED: OGX moderation endpoint not release-prefixed"; exit 1; }
echo "$PARENT" | grep -q "\"http://${HELM_RELEASE}-sdg-teacher:80/v1\"" \
	|| { echo "helm-template FAILED: SDG job teacher URL not release-prefixed"; exit 1; }
echo "$PARENT" | grep -q "base_url: http://${HELM_RELEASE}-embedding-vllm:80/v1" \
	|| { echo "helm-template FAILED: OGX embedding provider URL not release-prefixed"; exit 1; }
echo "$PARENT" | grep -q "\"http://${HELM_RELEASE}-llama-server:8080\"" \
	|| { echo "helm-template FAILED: eval-job MODEL_URL not release-prefixed"; exit 1; }
echo "$PARENT" | grep -q "\"http://${HELM_RELEASE}-llama-server:8080/v1\"" \
	|| { echo "helm-template FAILED: eval-job EVAL_MODEL_API_URL not release-prefixed"; exit 1; }
echo "$PARENT" | grep -q "\"http://${HELM_RELEASE}-bff:8000\"" \
	|| { echo "helm-template FAILED: eval-job BFF_URL not release-prefixed"; exit 1; }
if echo "$PARENT" | grep -q "$BARE_SERVICE_URL_PATTERN"; then
	echo "helm-template FAILED: bare in-cluster service URL left in parent-chart render"; exit 1
fi

PREFIXED_GPU_SDG="$(helm template "$HELM_RELEASE" chart/ -n "$NAMESPACE" -f chart/values-gpu.yaml -f chart/values-sdg.yaml \
	--set global.prefixedServiceNames=true)"
PARENT_GPU_SDG="$(printf '%s\n' "$PREFIXED_GPU_SDG" | awk '/^# Source: .*\/charts\// { in_doc = 0; next } /^# Source: .*\/templates\// { in_doc = 1 } in_doc')"
if echo "$PARENT_GPU_SDG" | grep -q "$BARE_SERVICE_URL_PATTERN"; then
	echo "helm-template FAILED: bare in-cluster service URL left in gpu+sdg parent-chart render"; exit 1
fi
if helm template "$HELM_RELEASE" chart/ -n "$NAMESPACE" -f chart/values-dev.yaml --set global.prefixedServiceNames=true >/dev/null 2>&1; then
	echo "helm-template FAILED: prefixed cpu-dev without ogx-ai.models.noka-llm.url override must be rejected"; exit 1
fi
if ! helm template "$HELM_RELEASE" chart/ -n "$NAMESPACE" -f chart/values-dev.yaml --set global.prefixedServiceNames=true \
	--set "ogx-ai.models.noka-llm.url=http://${HELM_RELEASE}-llama-server:8080/v1" >/dev/null 2>&1; then
	echo "helm-template FAILED: prefixed cpu-dev with ogx-ai.models.noka-llm.url override must render"; exit 1
fi
echo "prefixed service names verified"
