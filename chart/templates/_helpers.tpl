{{/* Image reference "<registry>/<image>:<tag>"; pass the component values
      dict (must define .image; optional .imageTag overrides global.imageTag). */}}
{{- define "noka.image" -}}
{{- $component := .component -}}
{{- printf "%s/%s:%s" .root.Values.global.imageRegistry $component.image ($component.imageTag | default .root.Values.global.imageTag) -}}
{{- end -}}

{{/* DNS-facing name for the chart's Services/Route/config objects:
      "<release>-<name>" when global.prefixedServiceNames, bare short
      name otherwise. All in-chart references render through this helper,
      so the toggle renames Services and consumers in one render. */}}
{{- define "noka.serviceName" -}}
{{- if .root.Values.global.prefixedServiceNames -}}
{{- printf "%s-%s" .root.Release.Name .name -}}
{{- else -}}
{{- .name -}}
{{- end -}}
{{- end -}}

{{/* Rewrite the chart's own in-cluster service URLs in a string to their
      release-prefixed forms. No-op unless global.prefixedServiceNames;
      other hosts pass through untouched (only "http://<service>:" and
      "http://<service>/" match — a bare host with neither is left alone). */}}
{{- define "noka.rewriteServiceUrls" -}}
{{- $url := .url -}}
{{- if .root.Values.global.prefixedServiceNames -}}
{{- range $svc := list "bff" "llama-server" "guardrails" "sdg-teacher" -}}
{{- $prefixed := include "noka.serviceName" (dict "root" $.root "name" $svc) -}}
{{- $url = $url | replace (printf "http://%s:" $svc) (printf "http://%s:" $prefixed) | replace (printf "http://%s/" $svc) (printf "http://%s/" $prefixed) -}}
{{- end -}}
{{- end -}}
{{- $url -}}
{{- end -}}

{{/* True when the cpu-dev path resolves its GGUF through the platform
      MLflow registry. Emits "true" or empty (never "false", which if
      would treat as truthy). */}}
{{- define "noka.cpuModelRegistry" -}}
{{- if and (eq .Values.serving.device "cpu-dev") .Values.mlflow.enabled .Values.serving.cpu.modelRegistry.enabled -}}
true
{{- end -}}
{{- end -}}

{{/* Short name of the served model: last path segment of
      serving.modelId. CONSTRAINT: the llm-service predictor Service is
      named after the llm-service.models MAP KEY (operator-maintained),
      so a model swap requires key == this short name and the entry's
      id == serving.modelId. The ogx-run-config guard catches only the
      key mismatch at render time; an id != serving.modelId passes
      render and surfaces later as a runtime vLLM 404. */}}
{{- define "noka.modelName" -}}
{{- base .Values.serving.modelId | lower -}}
{{- end -}}

{{/* True when the model-sync hook has a model to stage: the llm-service
      paths, or cpu-dev with a registry-resolved GGUF plus modelUrl. A
      cpu-dev deploy without modelUrl has nothing to stage. */}}
{{- define "noka.modelSync" -}}
{{- if and (not .Values.serving.promotedCheckpointUri) (or (index .Values "llm-service" "enabled") (and (include "noka.cpuModelRegistry" .) .Values.serving.cpu.modelUrl)) -}}
true
{{- end -}}
{{- end -}}

{{/* Predictor Service name the cpu/gpu paths target: the llm-service
      subchart names it "<map-key>-vllm". Correct only while the map key
      equals serving.modelId's short name; the ogx-run-config guard
      catches a violation at render time only when ogx-ai and
      llm-service are both enabled and the url is predictor-shaped —
      otherwise it passes render silently. */}}
{{- define "noka.predictorService" -}}
{{- printf "%s-vllm" (include "noka.modelName" .) -}}
{{- end -}}

{{- define "noka.chatbotReplicas" -}}
{{- if and .root.Values.serving.requirePromotedCheckpoint (not .root.Values.serving.promotedCheckpointUri) -}}
0
{{- else -}}
{{- .replicas -}}
{{- end -}}
{{- end -}}

{{- define "noka.waitForPromotedPredictor" -}}
{{- if .Values.serving.promotedCheckpointUri -}}
initContainers:
  - name: wait-for-promoted-predictor
    image: {{ include "noka.image" (dict "root" . "component" .Values.bff) | quote }}
    command: ["python", "-u", "-c"]
    args:
      - |
        import sys
        import time
        from urllib.request import urlopen

        while True:
            try:
                with urlopen(sys.argv[1], timeout=5):
                    break
            except OSError as error:
                print(f"Waiting for promoted predictor: {error}")
                time.sleep(5)
      - {{ printf "http://%s:80/health" (include "noka.predictorService" .) | quote }}
{{- end -}}
{{- end -}}

{{/* BFF model health URL: bff.modelHealthUrl when set, else the vLLM
      predictor /health derived from serving.modelId. */}}
{{- define "noka.modelHealthUrl" -}}
{{- .Values.bff.modelHealthUrl | default (printf "http://%s:80/health" (include "noka.predictorService" .)) -}}
{{- end -}}

{{/* Effective cpu-dev GGUF path (shared models volume): serving.cpu.
      modelPath, or /artifacts/models/<name>.gguf derived from
      serving.modelId. Must stay under /artifacts (only mounted volume). */}}
{{- define "noka.cpuModelPath" -}}
{{- .Values.serving.cpu.modelPath | default (printf "/artifacts/models/%s.gguf" (include "noka.modelName" .)) -}}
{{- end -}}

{{/* OGX provider_id hosting the embedding model: the inline
      sentence-transformers provider by default, the chart's vLLM
      pooling Deployment (embedding-vllm.yaml) when embedding.provider
      is "vllm". The full OGX identifier is
      "<noka.embeddingProviderId>/<embedding.modelId>" everywhere
      (run-config registration, default_embedding_model, seed job env,
      pipeline compile) so the provider swap renames all of them in one
      render. */}}
{{- define "noka.embeddingProviderId" -}}
{{- if eq .Values.embedding.provider "vllm" -}}
embedding-vllm
{{- else -}}
sentence-transformers
{{- end -}}
{{- end -}}

{{/* S4 client env (endpoint, bucket, credentials) shared by the jobs
      and the OSFT TrainJob. */}}
{{- define "noka.s4Env" -}}
- name: S4_ENDPOINT
  value: http://s4:7480
- name: S4_SECURE
  value: "false"
- name: S4_BUCKET
  value: {{ .Values.bootstrap.bucket | quote }}
- name: S4_ACCESS_KEY
  valueFrom:
    secretKeyRef:
      name: s4-credentials
      key: AWS_ACCESS_KEY_ID
- name: S4_SECRET_KEY
  valueFrom:
    secretKeyRef:
      name: s4-credentials
      key: AWS_SECRET_ACCESS_KEY
{{- end -}}
