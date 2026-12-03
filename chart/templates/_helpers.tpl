{{/* Application image reference: "<registry>/<image>:<tag>".
      Pass the component values dict (must define .image; .imageTag is
      optional and overrides global.imageTag), e.g.
      include "noka.image" (dict "root" . "component" .Values.bff) */}}
{{- define "noka.image" -}}
{{- $component := .component -}}
{{- printf "%s/%s:%s" .root.Values.global.imageRegistry $component.image ($component.imageTag | default .root.Values.global.imageTag) -}}
{{- end -}}

{{/* DNS-facing resource name for a chart-rendered component: the five
      Services (bff, ui, llama-server, guardrails, sdg-teacher), the UI
      Route, and the config objects that must travel with them (the UI
      nginx ConfigMap). Renders "<release>-<name>" when
      global.prefixedServiceNames is true, the bare short name otherwise
      (the default — existing deployments keep working). Every in-chart
      reference to these Services (env URLs, nginx upstream, OGX
      moderation endpoint) renders through this helper, so flipping the
      toggle renames the Services and their consumers in one render.
      Pass e.g. include "noka.serviceName" (dict "root" . "name" "bff") */}}
{{- define "noka.serviceName" -}}
{{- if .root.Values.global.prefixedServiceNames -}}
{{- printf "%s-%s" .root.Release.Name .name -}}
{{- else -}}
{{- .name -}}
{{- end -}}
{{- end -}}

{{/* Rewrite the default in-cluster service URLs embedded in a string
      (values-held URLs, the UI nginx conf, the compiled pipeline
      manifest) to their release-prefixed forms. No-op unless
      global.prefixedServiceNames; a URL pointing anywhere else (custom
      host, external endpoint) passes through untouched — the rewrite
      only matches the chart's own "<service>:" host pattern. Pass e.g.
      include "noka.rewriteServiceUrls" (dict "root" . "url" $someUrl) */}}
{{- define "noka.rewriteServiceUrls" -}}
{{- $url := .url -}}
{{- if .root.Values.global.prefixedServiceNames -}}
{{- range $svc := list "bff" "llama-server" "guardrails" "sdg-teacher" -}}
{{- $url = $url | replace (printf "http://%s:" $svc) (printf "http://%s:" (include "noka.serviceName" (dict "root" $.root "name" $svc))) -}}
{{- end -}}
{{- end -}}
{{- $url -}}
{{- end -}}

{{/* True when the cpu-dev (llama-server) path resolves its GGUF through
      the platform MLflow model registry (serving.cpu.modelRegistry; needs
      mlflow.enabled — the registry is the platform MLflow service).
      Emits "true" or empty (never the string "false", which if would
      treat as truthy). */}}
{{- define "noka.cpuModelRegistry" -}}
{{- if and (eq .Values.serving.device "cpu-dev") .Values.mlflow.enabled .Values.serving.cpu.modelRegistry.enabled -}}
true
{{- end -}}
{{- end -}}

{{/* Short name of the served model: the last path segment of
      serving.modelId (openai/gpt-oss-20b -> gpt-oss-20b). Feeds the
      MLflow registry name, the cpu-dev GGUF paths, and the guardrails
      check model. CONSTRAINT, not derivation: the llm-service
      predictor Service is named after the llm-service.models MAP KEY
      (an operator-maintained value this helper does not control), so a
      model swap requires the map key to equal this short name and the
      entry's id to equal serving.modelId — otherwise the URLs derived
      here point at a Service the swap does not render (the
      ogx-run-config model-swap guard catches the mismatch at render
      time). */}}
{{- define "noka.modelName" -}}
{{- base .Values.serving.modelId -}}
{{- end -}}

{{/* True when the model-sync hook has a served model to stage (APPENG-7114):
      the llm-service paths (cpu/gpu — serving.modelId is always served) or
      the cpu-dev path with a registry-resolved GGUF plus the
      serving.cpu.modelUrl it is staged from. A cpu-dev deploy without
      modelUrl has nothing to stage (the GGUF must already be in the
      registry/S4). Emits "true" or empty. */}}
{{- define "noka.modelSync" -}}
{{- if or (index .Values "llm-service" "enabled") (and (include "noka.cpuModelRegistry" .) .Values.serving.cpu.modelUrl) -}}
true
{{- end -}}
{{- end -}}

{{/* Predictor Service name the real serving paths (cpu/gpu) target: the
      llm-service subchart names it "<map-key>-vllm" from the
      llm-service.models map key. That key is operator-maintained — NOT
      derived from serving.modelId — so this helper is correct only
      while the convention "map key = serving.modelId's short name" is
      kept; a violation is caught at render time by the ogx-run-config
      model-swap guard (the URL would name a predictor that does not
      exist). */}}
{{- define "noka.predictorService" -}}
{{- printf "%s-vllm" (include "noka.modelName" .) -}}
{{- end -}}

{{/* BFF model health URL: bff.modelHealthUrl when set (values-dev.yaml
      repoints it at llama-server), else the vLLM predictor /health
      derived from serving.modelId. */}}
{{- define "noka.modelHealthUrl" -}}
{{- .Values.bff.modelHealthUrl | default (printf "http://%s:80/health" (include "noka.predictorService" .)) -}}
{{- end -}}

{{/* Effective cpu-dev GGUF path (shared models volume): the
      serving.cpu.modelPath value, or /artifacts/models/<name>.gguf
      derived from serving.modelId when unset. The path must stay under
      /artifacts — that is the only mounted volume. */}}
{{- define "noka.cpuModelPath" -}}
{{- .Values.serving.cpu.modelPath | default (printf "/artifacts/models/%s.gguf" (include "noka.modelName" .)) -}}
{{- end -}}

{{/* S4 (S3-compatible) client env shared by the bootstrap, seed, and
      model-sync jobs and the OSFT TrainJob: endpoint, transport,
      bucket, and credentials. */}}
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
