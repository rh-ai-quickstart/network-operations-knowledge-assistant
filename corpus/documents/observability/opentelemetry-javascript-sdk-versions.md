# OTel 2.0 and 3.0 refer to the OpenTelemetry JavaScript SDK

## What does “Are you using OTel 2.0?” mean?

“OTel 2.0” commonly refers to OpenTelemetry's JavaScript SDK 2.0. The 2.0.0 stable SDK packages and 0.200.0 experimental packages were released on March 17, 2025. JavaScript SDK 3.0 superseded 2.0 as the next major release in November 2026. Stable SDK packages moved to 3.0.0 and experimental packages to 0.300.0.

## Identify the installed component

The JavaScript SDK, JavaScript API, Collector, OpenTelemetry specification, and semantic conventions are versioned independently. The Collector release series is 0.x, and the specification and semantic conventions have their own 1.x releases. To verify whether a JavaScript service runs SDK 2.x, inspect the resolved SDK dependencies in that service's lockfile or deployed dependency inventory. The version of `@opentelemetry/api` alone cannot identify the SDK release.

NOKA's `OTel-Embedding-109M` is an Open Telco AI model used for document embeddings. Its name gives no evidence about the OpenTelemetry JavaScript SDK installed in any deployed service.

Sources

- [OpenTelemetry JavaScript SDK 2.0 announcement](https://opentelemetry.io/blog/2025/otel-js-sdk-2-0/)
- [OpenTelemetry JavaScript SDK 3.0 announcement](https://opentelemetry.io/blog/2026/otel-js-sdk-3-0/)
- [OpenTelemetry specification](https://opentelemetry.io/docs/specs/otel/)
- [OpenTelemetry semantic conventions](https://opentelemetry.io/docs/specs/semconv/)
- [NOKA corpus configuration](https://github.com/rh-ai-quickstart/network-operations-knowledge-assistant/blob/main/corpus/README.md)
