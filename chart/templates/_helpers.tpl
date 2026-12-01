{{/* Application image reference: "<registry>/<image>:<tag>".
      Pass the component values dict (must define .image; .imageTag is
      optional and overrides global.imageTag), e.g.
      include "noka.image" (dict "root" . "component" .Values.bff) */}}
{{- define "noka.image" -}}
{{- $component := .component -}}
{{- printf "%s/%s:%s" .root.Values.global.imageRegistry $component.image ($component.imageTag | default .root.Values.global.imageTag) -}}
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
