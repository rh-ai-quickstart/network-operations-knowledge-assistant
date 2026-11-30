import {
  Card,
  CardBody,
  CardHeader,
  CardTitle,
  Label,
  Spinner,
} from "@patternfly/react-core"
import type { ServiceStatus } from "../../services/api"

const SERVICE_LABELS: Record<string, string> = {
  bff: "BFF — chat API",
  ogx: "OGX — RAG engine",
  model: "Model serving — llama.cpp / vLLM",
  "vector-store": "Vector store — noc-corpus",
  s4: "S4 — object storage",
  mlflow: "MLflow — model registry",
  guardrails: "Guardrails — chat moderation",
}

const STATUS_VARIANTS: Record<string, { color: "green" | "red" | "grey"; text: string }> = {
  up: { color: "green", text: "Up" },
  down: { color: "red", text: "Down" },
  unknown: { color: "grey", text: "Unknown" },
}

/** One service's live health: name, status badge, latency, probe detail. */
export function ServiceCard({ service }: { service: ServiceStatus }) {
  const variant = STATUS_VARIANTS[service.status] ?? STATUS_VARIANTS.unknown
  return (
    <Card isCompact className="service-card">
      <CardHeader
        actions={{
          actions: (
            <Label color={variant.color} isCompact>
              {variant.text}
            </Label>
          ),
        }}
      >
        <CardTitle>{SERVICE_LABELS[service.name] ?? service.name}</CardTitle>
      </CardHeader>
      <CardBody>
        {service.latency_ms !== null ? (
          <p>
            Probe latency: <span className="mono-value">{service.latency_ms} ms</span>
          </p>
        ) : null}
        <p className="service-card-detail">{service.detail || "—"}</p>
      </CardBody>
    </Card>
  )
}

export function ServiceCardSkeleton() {
  return (
    <Card isCompact className="service-card">
      <CardBody>
        <Spinner size="lg" />
      </CardBody>
    </Card>
  )
}
