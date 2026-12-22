# Instrumenting network services with OpenTelemetry

## Start with network service request paths

1. Configure the OpenTelemetry SDK for the service's language and set a stable service name, such as `inventory-api`. For Node.js, initialize instrumentation before loading the frameworks and clients it instruments.
2. Enable automatic instrumentation for supported HTTP, gRPC, database, or messaging libraries. Add manual spans around operations the libraries cannot see, such as a device poll, provisioning action, or protocol-specific retry.
3. Propagate trace context across service boundaries so related spans share a trace. Use the standard W3C Trace Context headers for supported HTTP integrations. For an unsupported protocol, explicitly inject and extract context where the protocol and trust boundary permit it.

## Export and verify the signals

Configure an OTLP exporter for the enabled signals and point it at the Collector receiver using the matching transport. Record request counts and latency histograms, and attach trace and span IDs to service logs where supported. Keep subscriber identifiers and payloads out of telemetry, and use bounded metric attributes such as operation and outcome.

Send a representative request and confirm that the backend shows the service name, parent and downstream spans, expected metric changes, and correlated logs. Application spans describe work performed by the instrumented services. For device-level measurements such as interface counters, collect those separately through device monitoring and correlate them by time and resource.

Sources

- [OpenTelemetry instrumentation](https://opentelemetry.io/docs/concepts/instrumentation/)
- [OpenTelemetry JavaScript instrumentation](https://opentelemetry.io/docs/languages/js/instrumentation/)
- [OpenTelemetry context propagation](https://opentelemetry.io/docs/concepts/context-propagation/)
