---
title: "How to Send OpenTelemetry Traces from an LLM App to a Tracing Backend"
description: "Send OpenTelemetry traces from an LLM app to a tracing backend: point the OTLP exporter at it, route through a Collector if needed, and verify the traces arrive."
slug: otel-for-llm
tags:
  [
    how to send opentelemetry traces from an llm app,
    opentelemetry llm tracing,
    otlp tracing backend,
    opentelemetry collector llm,
    otel for llm,
    otel integration with LLM,
    opentelemetry genai semantic conventions,
    opentelemetry for llm,
    mlflow opentelemetry,
  ]
date: 2026-12-09
image: https://csuxjmfbwmkxiegfpljm.supabase.co/storage/v1/object/public/blog-images/organization-30814/1789188635809_Abstract-LLM-traces-in-operations-suite.jpeg
---

![Abstract LLM traces in operations suite](https://csuxjmfbwmkxiegfpljm.supabase.co/storage/v1/object/public/blog-images/organization-30814/1789188635809_Abstract-LLM-traces-in-operations-suite.jpeg)

To send OpenTelemetry traces from an LLM app to a tracing backend, point the app's OTLP trace exporter at the backend's OTLP endpoint. If the backend does not accept your exporter's protocol, or you want one place to route, process, and fan out data, send to an OpenTelemetry Collector first and let the Collector forward the traces. Then check that the spans arrive with the model, token, and message attributes you expect.

This page shows both routes with MLflow as the backend, and then the reverse: exporting traces out of MLflow to another OpenTelemetry backend. The OTLP steps are the same for any backend that accepts OTLP. MLflow is an open-source project of the Linux Foundation, and the authors of this page maintain it, so the examples use it. The MLflow settings below come from the MLflow docs listed in the sources.

---

> **TL;DR:**
>
> - Direct route: set `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT` to the backend. For MLflow that is `http://<server>/v1/traces`, plus an `x-mlflow-experiment-id` header.
> - Collector route: receive OTLP on 4317 (gRPC) or 4318 (HTTP) and forward with the `otlphttp` exporter. Use it when your app exports over gRPC, because the MLflow Server accepts OTLP over HTTP only.
> - MLflow ingests OTLP traces in MLflow 3.6.0 and above. The server needs a SQL backend store.
> - Use the OpenTelemetry GenAI semantic conventions (`gen_ai.*`) so any compliant backend can read model, token, and message data.
> - To send traces out of MLflow instead, set the OTLP endpoint before the first trace. Add `MLFLOW_TRACE_ENABLE_OTLP_DUAL_EXPORT=true` to also keep them in MLflow.

---

## Table of Contents

- [What are the ways to send OpenTelemetry traces to a tracing backend?](#what-are-the-ways-to-send-opentelemetry-traces-to-a-tracing-backend)
- [How do you send traces directly to MLflow?](#how-do-you-send-traces-directly-to-mlflow)
- [How do you send traces through an OpenTelemetry Collector?](#how-do-you-send-traces-through-an-opentelemetry-collector)
- [Which GenAI attributes should the spans carry?](#which-genai-attributes-should-the-spans-carry)
- [How do you export traces from MLflow to another backend?](#how-do-you-export-traces-from-mlflow-to-another-backend)
- [How do you check that traces arrive?](#how-do-you-check-that-traces-arrive)
- [Which route should you pick?](#which-route-should-you-pick)
- [Sources](#sources)
- [FAQ](#faq)

## What are the ways to send OpenTelemetry traces to a tracing backend?

There are three parts to every setup. Something creates spans for each model call, retrieval, and tool call. An OTLP exporter sends those spans over the network. A backend stores and shows them. OTLP is the vendor-neutral wire protocol, so the same spans can go to any backend that accepts it.

```text
LLM app + OTel SDK ──OTLP──▶ tracing backend            (direct)
LLM app + OTel SDK ──OTLP──▶ Collector ──OTLP──▶ backend (via Collector)
```

The direct route has fewer parts. The Collector route adds one process, and in return it can change protocols, batch spans, and send the same data to more than one place. Both are covered below.

## How do you send traces directly to MLflow?

MLflow Server exposes an OTLP endpoint at `/v1/traces`. It accepts traces from any language with an OpenTelemetry SDK, such as Java, Go, or Rust. Three requirements apply:

- MLflow 3.6.0 or later.
- A server started with a SQL-based backend store. The MLflow docs start one with a SQLite store using `mlflow server`.
- OTLP over HTTP. The server does not support OTLP over gRPC yet.

Start the server, then set two environment variables in your application. The header tells MLflow which experiment should hold the traces.

```bash
mlflow server

export OTEL_EXPORTER_OTLP_TRACES_ENDPOINT=http://localhost:5000/v1/traces
export OTEL_EXPORTER_OTLP_TRACES_HEADERS=x-mlflow-experiment-id=123
```

The same `OTEL_EXPORTER_OTLP_*` variables work for any OTLP backend, though the path and header names differ per backend. Replace `123` with your experiment ID. OpenTelemetry SDKs read these variables as part of the standard [OTLP exporter configuration](https://opentelemetry.io/docs/languages/sdk-configuration/otlp-exporter/), so no MLflow code is needed in the app. If your app already uses OpenTelemetry instrumentation, the exporter picks up the variables and the spans appear in the experiment.

To shrink the payload, set `OTEL_EXPORTER_OTLP_TRACES_COMPRESSION` to `gzip` or `deflate`. The MLflow endpoint accepts compressed requests since MLflow 3.7.0 and supports no other encoding.

Python apps can also use the MLflow Tracing SDK. It is built on the OpenTelemetry SDK, and one line of auto-tracing covers popular LLM and agent frameworks.

```python
import mlflow
from openai import OpenAI

mlflow.openai.autolog()

client = OpenAI()
response = client.responses.create(model="gpt-5", input="Hello, world!")
```

## How do you send traces through an OpenTelemetry Collector?

Use a Collector when your app exports over gRPC, when you want batching or processing before data leaves your network, or when several backends need the same traces. The Collector receives OTLP on the standard ports, 4317 for gRPC and 4318 for HTTP, and forwards over HTTP to MLflow with the `otlphttp` exporter.

```bash
export MLFLOW_TRACKING_URI=http://localhost:5000
export MLFLOW_EXPERIMENT_ID=123
```

```yaml
# opentelemetry-collector.yaml
receivers:
  otlp:
    protocols:
      grpc:
        endpoint: 0.0.0.0:4317
      http:
        endpoint: 0.0.0.0:4318

exporters:
  otlphttp:
    endpoint: ${MLFLOW_TRACKING_URI}
    headers:
      x-mlflow-experiment-id: ${MLFLOW_EXPERIMENT_ID}

service:
  pipelines:
    traces:
      receivers: [otlp]
      processors: [batch]
      exporters: [otlphttp]
```

```bash
docker run -d --name opentelemetry-collector \
  -p 4317:4317 \
  -p 4318:4318 \
  -v $(pwd)/opentelemetry-collector.yaml:/etc/otel/collector/config.yaml \
  otel/opentelemetry-collector
```

Then point your app at the Collector instead of MLflow, for example `OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4318`. To compress the hop to MLflow, add `compression: gzip` to the `otlphttp` exporter.

## Which GenAI attributes should the spans carry?

The [OpenTelemetry GenAI semantic conventions](https://opentelemetry.io/docs/specs/semconv/gen-ai/gen-ai-spans/) define standard names for AI telemetry, such as the operation, model, provider, token counts, and messages. When spans use these names, a compliant backend can show them without a custom mapping. MLflow recognizes traces that use these attributes and shows them with span types, token counts, model info, and structured inputs and outputs. It also translates attributes from several other instrumentation libraries, including Traceloop / OpenLLMetry, OpenInference, and Vercel AI SDK.

The table shows how MLflow's own attributes map to the standard names when MLflow exports traces.

| MLflow attribute         | GenAI semantic convention attribute                        |
| ------------------------ | ---------------------------------------------------------- |
| `mlflow.spanType`        | `gen_ai.operation.name`                                    |
| `mlflow.llm.model`       | `gen_ai.request.model`                                     |
| `mlflow.llm.provider`    | `gen_ai.provider.name`                                     |
| `mlflow.chat.tokenUsage` | `gen_ai.usage.input_tokens` / `gen_ai.usage.output_tokens` |
| `mlflow.spanInputs`      | `gen_ai.input.messages`                                    |
| `mlflow.spanOutputs`     | `gen_ai.output.messages`                                   |

The message attributes hold prompt and response text. Decide what your backend should store before you turn them on, and redact sensitive content before it leaves the app or the Collector.

## How do you export traces from MLflow to another backend?

The flow also runs the other way. Traces created by the MLflow SDK follow the OpenTelemetry trace spec, so you can send them to Datadog, Grafana, Jaeger, and other OTLP-compatible platforms. Set the endpoint **before the first trace starts**:

```bash
pip install opentelemetry-exporter-otlp
```

```python
import os
import mlflow

os.environ["OTEL_EXPORTER_OTLP_TRACES_ENDPOINT"] = "http://localhost:4318/v1/traces"
os.environ["OTEL_SERVICE_NAME"] = "your-service-name"

with mlflow.start_span(name="foo") as span:
    span.set_inputs({"a": 1})
    span.set_outputs({"b": 2})
```

Three settings change the behavior:

- **Dual export.** By default, once an OTLP endpoint is set, traces go only to that endpoint. Set `MLFLOW_TRACE_ENABLE_OTLP_DUAL_EXPORT=true` to also send them to the MLflow Tracking Server.
- **Protocol and headers.** MLflow uses the standard OTLP exporter, so options such as `OTEL_EXPORTER_OTLP_TRACES_PROTOCOL` (for example `http/protobuf`) and `OTEL_EXPORTER_OTLP_TRACES_HEADERS` work.
- **GenAI format.** By default, exported traces use MLflow's `mlflow.*` attributes. Set `MLFLOW_ENABLE_OTEL_GENAI_SEMCONV=true` (MLflow 3.11 and above) to export `gen_ai.*` attributes instead.

MLflow can also export a `mlflow.trace.span.duration` histogram metric when you set `OTEL_EXPORTER_OTLP_METRICS_ENDPOINT`. The MLflow docs link to setup guides for Datadog, New Relic, SigNoz, Splunk, Grafana, Jaeger, Dynatrace, and others. For the Grafana side in detail, see [LLM Observability Tools That Work With Grafana (and OpenTelemetry)](https://mlflow.org/articles/llm-observability-tools-grafana-opentelemetry).

## How do you check that traces arrive?

Send one request through your app, then open the MLflow UI and look in the experiment you named in the header. A working setup shows a trace with its span tree, inputs, outputs, and token usage. If nothing appears, check these first:

1. **Protocol.** The MLflow Server accepts OTLP over HTTP only. A gRPC exporter pointed at it will not work, and the failure can look like a network error, so check the protocol first. Use the Collector, or switch the exporter to HTTP.
2. **Endpoint path.** The direct endpoint ends in `/v1/traces`.
3. **Header.** The `x-mlflow-experiment-id` header names an experiment that exists on that server.
4. **Server.** The server runs MLflow 3.6.0 or later with a SQL backend store.
5. **Timing, for export.** When you export from MLflow, the endpoint variable is set before the first trace starts.

## Which route should you pick?

| Situation                                      | Route                                        |
| ---------------------------------------------- | -------------------------------------------- |
| App uses an OTel SDK with OTLP over HTTP       | Direct to `/v1/traces`                       |
| App exports over gRPC                          | Collector with an `otlphttp` exporter        |
| You need batching or one fan-out point         | Collector                                    |
| Python app, and you want one-line auto-tracing | MLflow Tracing SDK                           |
| Traces must reach MLflow and another backend   | Dual export, or a Collector with two exports |

For the full MLflow reference, see the [OpenTelemetry LLM tracing guide](https://mlflow.org/opentelemetry-llm-tracing/) and the [MLflow OpenTelemetry docs](https://mlflow.org/docs/latest/genai/tracing/opentelemetry/). For the background on why MLflow supports OTLP, read [Full OpenTelemetry Support in MLflow Tracing](https://mlflow.org/blog/opentelemetry-tracing-support).

## Sources

Every MLflow setting on this page comes from these pages.

- [OpenTelemetry Integration (MLflow docs)](https://mlflow.org/docs/latest/genai/tracing/opentelemetry/)
- [Collect OpenTelemetry Traces into MLflow (MLflow docs)](https://mlflow.org/docs/latest/genai/tracing/opentelemetry/ingest/)
- [Export MLflow Traces/Metrics via OTLP (MLflow docs)](https://mlflow.org/docs/latest/genai/tracing/opentelemetry/export/)
- [OpenTelemetry GenAI Semantic Conventions (MLflow docs)](https://mlflow.org/docs/latest/genai/tracing/opentelemetry/genai-semconv/)
- [Attribute Mapping Reference (MLflow docs)](https://mlflow.org/docs/latest/genai/tracing/opentelemetry/attribute-mapping/)
- [OpenTelemetry GenAI spans specification](https://opentelemetry.io/docs/specs/semconv/gen-ai/gen-ai-spans/)
- [OTLP exporter configuration (OpenTelemetry)](https://opentelemetry.io/docs/languages/sdk-configuration/otlp-exporter/)

## FAQ

### How do I send OpenTelemetry traces from an LLM app to a tracing backend?

Set the OTLP trace endpoint in your app, usually with `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT`, to the backend's OTLP endpoint, or to an OpenTelemetry Collector that forwards to it. For MLflow the endpoint is `http://<server>/v1/traces`, and you add an `x-mlflow-experiment-id` header.

### Does MLflow accept OpenTelemetry traces?

Yes, in MLflow 3.6.0 and above. The MLflow Server exposes an OTLP endpoint at `/v1/traces` and needs a SQL-based backend store. It accepts OTLP over HTTP only, so route gRPC exporters through a Collector.

### Do I need an OpenTelemetry Collector?

No. An app that exports OTLP over HTTP can send straight to MLflow. A Collector helps when your app exports over gRPC, when you want to batch or process spans first, or when several backends need the same traces.

### Can I send traces to MLflow and another backend at the same time?

Yes. From the MLflow SDK, set `MLFLOW_TRACE_ENABLE_OTLP_DUAL_EXPORT=true` together with an OTLP endpoint, and traces go to both. With any OTel SDK, a Collector can export the same traces to two destinations.

### Can I trace apps written in Java, Go, or Rust?

Yes. Any language with an OpenTelemetry SDK can send OTLP traces to the MLflow endpoint. The MLflow docs cover tracing SDKs for Python and for JavaScript or TypeScript, and the OTLP endpoint covers every other language.

### Do traces use the GenAI semantic conventions?

MLflow reads `gen_ai.*` attributes on ingest. On export, it uses its own `mlflow.*` attributes by default. Set `MLFLOW_ENABLE_OTEL_GENAI_SEMCONV=true` (MLflow 3.11 and above) to export `gen_ai.*` attributes.

## Recommended

- [OpenTelemetry LLM Tracing with MLflow](https://mlflow.org/opentelemetry-llm-tracing/)
- [LLM & Agent Observability](https://mlflow.org/genai/observability)
- [Agent & LLM Engineering](https://mlflow.org/genai)
