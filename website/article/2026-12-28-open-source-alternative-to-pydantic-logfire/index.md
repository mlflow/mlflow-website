---
title: "Open-Source Alternative to Pydantic Logfire for LLM and Agent Observability"
description: "Looking for an open-source alternative to Pydantic Logfire for AI agents? How Logfire and MLflow compare on license, self-hosting, pricing, OpenTelemetry, evals, and Pydantic AI tracing."
slug: open-source-alternative-to-pydantic-logfire
tags:
  [
    Pydantic Logfire alternative,
    open source Logfire alternative,
    Pydantic AI tracing,
    LLM observability,
    self-hosted LLM observability,
    OpenTelemetry LLM tracing,
  ]
date: 2026-12-28
---

If you want an open-source alternative to Pydantic Logfire for tracing and evaluating LLM apps and agents, MLflow is a direct fit: it is Apache-2.0, self-hosted, accepts OpenTelemetry traces, and traces Pydantic AI with one call. Langfuse (MIT core) and Arize Phoenix (Elastic License 2.0) are other options. Logfire's SDK is MIT licensed, but its README says "the Logfire platform (the UI and backend) is closed source," and self-hosting it needs an Enterprise license.

Logfire is more than an LLM tool. It is a full observability platform for logs, metrics, and traces across your whole app, with LLM and agent views, evals, and prompt management on top. MLflow is narrower in one direction (no general app or infrastructure monitoring) and broader in another (experiment tracking and a model registry). This page compares the two for LLM and agent work, using Logfire's pricing page, docs, and GitHub repository, all checked on 2026-12-28.

Disclosure: this page was written by MLflow maintainers. We kept the criteria the same for both tools and say where MLflow falls short.

## TL;DR

- **Pydantic Logfire:** closed-source platform with an MIT SDK. Billed per record (a log, span, or metric): Personal is free for 10M records a month, Team is $49 a month, Growth is $249 a month, and overage is $2 per million records. Self-hosting is on Enterprise.
- **MLflow:** Apache-2.0, hosted by the Linux Foundation, free to self-host, with tracing, LLM-as-a-judge evaluation, datasets, human feedback, and a prompt registry.
- **Both speak OpenTelemetry.** Logfire's docs say its SDK can "export to any backend that supports OpenTelemetry," and MLflow accepts OTLP traces at `/v1/traces`.
- **Pydantic AI:** Logfire comes from the Pydantic team, and MLflow traces Pydantic AI with `mlflow.pydantic_ai.autolog()`.

## How does Logfire compare with MLflow?

|                           | Pydantic Logfire                                                                                                                                        | MLflow                                                                   |
| ------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------ |
| License                   | Platform closed source; SDK MIT                                                                                                                         | Apache-2.0                                                               |
| Self-hosting              | Enterprise plan, Helm chart on your Kubernetes                                                                                                          | Free: `mlflow server` plus a SQL database and artifact storage           |
| Free tier                 | Personal: 10M records a month, 1 seat, 30-day retention                                                                                                 | Free to self-host                                                        |
| Paid tiers                | Team $49 a month (5 seats); Growth $249 a month (unlimited seats, up to 90 days)                                                                        | Not applicable                                                           |
| What the bill grows by    | Records past 10M a month ($2 per million), extra Team seats ($25 each)                                                                                  | Your own infrastructure                                                  |
| OpenTelemetry             | OTLP over HTTP and gRPC on the [managed platform](https://pydantic.dev/docs/logfire/guides/alternative-clients/); SDK can export to other OTel backends | OTLP over HTTP at `/v1/traces` (3.6.0 and later)                         |
| LLM evaluation            | Datasets, experiments, code and LLM-as-a-judge scorers, human review, live evals                                                                        | Built-in LLM judges, custom scorers, evaluation datasets, human feedback |
| Prompt management         | Prompt management and a prompt playground                                                                                                               | Prompt registry                                                          |
| General app observability | Logs, metrics, traces for the whole stack, dashboards, alerts                                                                                           | Not covered; MLflow focuses on AI and ML workloads                       |
| GitHub stars (2026-12-28) | about 4.6k (SDK)                                                                                                                                        | about 30.6k                                                              |

Prices are from the [Logfire pricing page](https://pydantic.dev/pricing) on 2026-12-28. The page defines a record as "one log, span, or metric sent to Logfire" and says scores have no per-score charge.

## Pydantic Logfire: what it does well

Logfire covers the whole application, not only the LLM calls. Its [home page](https://pydantic.dev/logfire) lists native SDKs for Python, TypeScript, and Rust, and its [LLM docs](https://pydantic.dev/docs/logfire/observe/llms/) say "any instrumentation that emits the OpenTelemetry gen_ai.\* conventions lands in the LLMs and agent views correctly." For LLM work it has a full eval suite: the FAQ describes building "datasets from production traces," running experiments against a baseline, scoring "with code assertions, LLM-as-a-judge rubrics, or human review," and running live evals on production traffic. [Prompt management](https://pydantic.dev/docs/logfire/prompt-management/) lets you version prompts and promote them "without redeploying your application."

**Where it falls short for self-hosters:** the platform is closed source, and the [self-hosted deployment](https://pydantic.dev/docs/logfire/deploy/self-hosted-deployment/overview/) is "included in the Enterprise plan." Retention is 30 days on Personal and Team and up to 90 days on Growth.

## MLflow: the open-source option for LLM and agent work

MLflow is an Apache-2.0 platform for agents, LLMs, and ML models, hosted by the [Linux Foundation](https://mlflow.org/). MLflow Tracing "is fully compatible with OpenTelemetry and natively supports GenAI Semantic Conventions for export and ingestion" ([tracing docs](https://mlflow.org/docs/latest/genai/tracing/)), and its [Pydantic AI integration](https://mlflow.org/docs/latest/genai/tracing/integrations/listing/pydantic_ai/) captures nested traces for agent runs:

```python
import mlflow

mlflow.set_tracking_uri("http://localhost:5000")  # started with `mlflow server --port 5000`
mlflow.set_experiment("logfire-alternative")
mlflow.pydantic_ai.autolog()
```

If you already instrument with OpenTelemetry, Logfire's [alternative backends guide](https://pydantic.dev/docs/logfire/guides/alternative-backends/) shows how to point the SDK at another backend with `OTEL_EXPORTER_OTLP_ENDPOINT` and `send_to_logfire=False`. MLflow's tracking server accepts OTLP traces at `/v1/traces`, with the experiment ID in an `x-mlflow-experiment-id` header ([ingest docs](https://mlflow.org/docs/latest/genai/tracing/opentelemetry/ingest/)). The same server runs [evaluation](https://mlflow.org/docs/latest/genai/eval-monitor/) with built-in LLM judges and keeps a [prompt registry](https://mlflow.org/docs/latest/genai/prompt-registry/).

**Where MLflow falls short:** it is not a general observability platform. It won't replace Logfire's logs, metrics, and dashboards for your web app, database, and infrastructure. You also operate the server yourself.

## Which should you choose?

- **You want one hosted tool for app logs, metrics, and LLM traces:** Logfire.
- **You want LLM and agent traces and evals on your own infrastructure under an open-source license:** MLflow. Langfuse and Arize Phoenix also self-host; see our [Langfuse alternative](/langfuse-alternative) and [Arize Phoenix alternative](/arize-phoenix-alternative) pages.
- **You want both:** keep Logfire or another OpenTelemetry backend for app monitoring, and send agent traces to MLflow, which also keeps your evals, prompts, and experiments.

## FAQ

### Is Pydantic Logfire open source?

The SDK is, under the MIT license. The platform is not: the Logfire README says "the Logfire platform (the UI and backend) is closed source" and that you can self-host it by buying an enterprise license.

### Can I self-host Logfire?

Only on the Enterprise plan. Logfire's docs say self-hosted Logfire is included in the Enterprise plan and is deployed with a Helm chart in your Kubernetes environment. MLflow, Langfuse, and Arize Phoenix can be self-hosted for free.

### How much does Logfire cost?

On 2026-12-28, Personal is free with 10M records a month, Team is $49 a month with 10M records and 5 seats, and Growth is $249 a month with unlimited seats. Overage on Team and Growth is $2 per million records, and Enterprise is custom.

### Can I use the Logfire SDK with MLflow?

Logfire's docs say the SDK "can export to any backend that supports OpenTelemetry," using `OTEL_EXPORTER_OTLP_ENDPOINT` and `send_to_logfire=False`. MLflow accepts OTLP traces at `/v1/traces`, so you can point the exporter at an MLflow server. For Pydantic AI, `mlflow.pydantic_ai.autolog()` is the simpler path.

### Does MLflow replace Logfire for general application monitoring?

No. MLflow focuses on AI and ML workloads: LLM and agent tracing, evaluation, prompts, experiments, and models. For logs and metrics across your web services and infrastructure, keep a general observability tool.

## Next step

Run `pip install mlflow` and `mlflow server --port 5000`, add `mlflow.pydantic_ai.autolog()` to a Pydantic AI agent, and compare the trace view with Logfire's. The [agent tracing guide](/agent-tracing) covers the setup.
