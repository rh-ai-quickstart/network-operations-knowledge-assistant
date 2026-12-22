# OpenTelemetry and the Open Telco AI embedding model

## OpenTelemetry for observability

OpenTelemetry (OTel) provides a vendor-neutral way to instrument services and collect and export traces, metrics, and logs. A NOC can use those signals to locate slow downstream calls, investigate rising error rates, and correlate application logs with a failed request.

## What does “Are you using OTel 2.0?” mean for NOKA?

When “2.0” refers to an embedding-model version, the question is about Open Telco AI, a telecom model family that also uses the name OTel. NOKA defaults to `farbodtavakkoli/OTel-Embedding-109M` for indexing and retrieving corpus documents. To identify the embedding model a deployment actually uses, check its configured model ID rather than assuming it uses a 2.0 release.

For questions about whether a service emits OpenTelemetry signals, check that service's instrumentation and exporter configuration. The embedding model ID describes document retrieval and says nothing about which services export telemetry.

Sources

- [What is OpenTelemetry?](https://opentelemetry.io/docs/what-is-opentelemetry/)
- [Open Telco AI OTel-Embedding-109M model card](https://huggingface.co/farbodtavakkoli/OTel-Embedding-109M)
- [NOKA corpus configuration](https://github.com/rh-ai-quickstart/network-operations-knowledge-assistant/blob/main/corpus/README.md)
