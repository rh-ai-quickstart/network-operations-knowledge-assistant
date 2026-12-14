import { Alert, Card, CardBody, Grid, GridItem, Title } from "@patternfly/react-core"
import { useServiceStatus } from "../../hooks/useServiceStatus"
import type { ServiceHealth } from "../../services/api"
import { ServiceCard, ServiceCardSkeleton } from "./ServiceCard"
import { WorkflowDiagram } from "./WorkflowDiagram"

const CARD_GRID_SPANS = { xl: 4, lg: 6, sm: 12 } as const

/** Services tab: architecture workflow with live status, plus health cards. */
export function ServicesView() {
  const { data: status, isLoading, isError } = useServiceStatus()
  const statuses: Record<string, ServiceHealth> = Object.fromEntries(
    (status?.services ?? []).map((service) => [service.name, service.status]),
  )
  return (
    <section className="services-view" aria-label="Services">
      <Title headingLevel="h2" size="xl">
        Services &amp; workflow
      </Title>
      {isError ? (
        <Alert
          variant="danger"
          title="Could not load service statuses"
          className="services-alert"
        />
      ) : status?.status === "degraded" ? (
        <Alert
          variant="warning"
          title="Degraded stack"
          className="services-alert"
        >{`Unavailable: ${(status.unavailable ?? []).join(", ")}`}</Alert>
      ) : null}
      <Card className="workflow-card">
        <CardBody>
          <WorkflowDiagram statuses={statuses} />
        </CardBody>
      </Card>
      <Title headingLevel="h3" size="lg">
        Service status
      </Title>
      {isLoading ? (
        <Grid hasGutter>
          {Array.from({ length: 6 }, (_, index) => (
            <GridItem key={index} {...CARD_GRID_SPANS}>
              <ServiceCardSkeleton />
            </GridItem>
          ))}
        </Grid>
      ) : (
        <Grid hasGutter>
          {(status?.services ?? []).map((service) => (
            <GridItem key={service.name} {...CARD_GRID_SPANS}>
              <ServiceCard service={service} />
            </GridItem>
          ))}
        </Grid>
      )}
    </section>
  )
}
