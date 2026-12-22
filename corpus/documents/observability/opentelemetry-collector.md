# OpenTelemetry Collector architecture

## Receivers, processors, and exporters

The OpenTelemetry Collector runs pipelines for traces, metrics, and logs. Receivers accept incoming data, for example through OTLP, or collect it from an input such as a Prometheus scrape. Optional processors can filter, transform, or sample records. Exporters send the processed signal to a backend or another Collector. Defining a component alone leaves it inactive until it is referenced in a pipeline under `service.pipelines`.

## Agent and gateway deployment

An agent runs near the workload, for example as a sidecar or a Kubernetes DaemonSet. A gateway exposes a shared endpoint where services or agents send telemetry. A deployment can combine both patterns, with agents collecting locally and forwarding to a gateway that centralizes export.

## Follow the missing signal

For missing traces, verify that the receiver accepts them, that the traces pipeline references the receiver and the expected exporter, and that sampling or filtering did not remove them. Check Collector logs and internal telemetry for receiver refusals, exporter failures, or queue pressure.

Sources

- [Collector architecture](https://opentelemetry.io/docs/collector/architecture/)
- [Collector configuration](https://opentelemetry.io/docs/collector/configuration/)
- [Collector deployment patterns](https://opentelemetry.io/docs/collector/deploy/)
