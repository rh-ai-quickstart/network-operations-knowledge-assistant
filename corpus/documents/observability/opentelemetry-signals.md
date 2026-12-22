# OpenTelemetry signals for network operations

## Traces follow a request

A distributed trace follows a unit of work across services. Each span records a timed operation, such as an incoming HTTP request or an outgoing RPC call. A trace ID groups spans and parent-child relationships show the call path. Use the spans in a slow inventory request to see whether the API or a downstream device-management service consumed most of the time.

## Metrics show rates and trends

Metrics aggregate numeric measurements over time. Use a counter for completed or failed requests, a histogram for request duration, and a gauge for a measurement such as queue depth. These measurements help a NOC detect rising error rates and compare latency across services. Keep metric dimensions bounded, for example by operation and outcome, and keep per-request identifiers out of metric attributes.

## Logs explain individual events

Logs record events with fields such as timestamp, severity, body, and attributes. Put a trace ID and span ID on logs emitted in the active request context so an operator can jump from a slow or failed span to the related application messages.

Sources

- [OpenTelemetry traces](https://opentelemetry.io/docs/concepts/signals/traces/)
- [OpenTelemetry metrics](https://opentelemetry.io/docs/concepts/signals/metrics/)
- [OpenTelemetry logs](https://opentelemetry.io/docs/concepts/signals/logs/)
