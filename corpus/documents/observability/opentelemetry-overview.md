# What is OpenTelemetry (OTel)?

OpenTelemetry is an open-source, vendor-neutral framework for generating, collecting, and exporting telemetry from software and infrastructure. It gives teams a common way to observe network services using traces, metrics, and logs. A separate observability backend stores and queries the data and provides dashboards or alerts.

## From network service to backend

Instrumentation in a service records operations through the OpenTelemetry API. The language SDK configures how that telemetry is processed and exported. An OTLP exporter can send it to the OpenTelemetry Collector, which can receive, process, and forward it to one or more backends.

For example, a NOC engineer investigating a slow provisioning API can use metrics to find when latency rose, a distributed trace to locate the slow dependency, and its correlated logs to inspect an upstream timeout.

## Shared names for telemetry

Semantic conventions give common operations and resources consistent names across languages and services. Set a recognizable service identity, such as `service.name=provisioning-api`, so operators can filter and correlate its telemetry.

Sources

- [What is OpenTelemetry?](https://opentelemetry.io/docs/what-is-opentelemetry/)
- [OpenTelemetry semantic conventions](https://opentelemetry.io/docs/specs/semconv/)
