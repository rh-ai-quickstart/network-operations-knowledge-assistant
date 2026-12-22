# OpenTelemetry Protocol (OTLP)

OTLP defines how telemetry is encoded and sent between SDKs, Collectors, and compatible backends. Both OTLP/gRPC and OTLP/HTTP carry traces, metrics, and logs. An SDK can export to a Collector or straight to an OTLP-capable backend.

## Match protocol and endpoint

- OTLP/gRPC defaults to port `4317` and uses gRPC export methods.
- OTLP/HTTP defaults to port `4318` and uses signal paths `/v1/traces`, `/v1/metrics`, and `/v1/logs`.
- Configure the exporter protocol and endpoint together using the SDK's supported options. For a standard OTLP/HTTP exporter, `OTEL_EXPORTER_OTLP_ENDPOINT` is a base URL to which the exporter appends the signal path. A signal-specific variable such as `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT` takes the full URL, including the path.

If telemetry stops arriving, check service DNS and reachability, match the exporter transport to the enabled receiver, and check any TLS or authentication settings. Confirm the Collector has an active pipeline for the missing signal.

Sources

- [OTLP specification](https://opentelemetry.io/docs/specs/otlp/)
- [OTLP exporter configuration](https://opentelemetry.io/docs/specs/otel/protocol/exporter/)
