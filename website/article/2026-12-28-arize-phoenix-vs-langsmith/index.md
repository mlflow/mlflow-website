---
title: "Arize Phoenix vs LangSmith (and MLflow): Self-Hosted or Managed LLM Tracing?"
description: "Arize Phoenix and LangSmith compared for LLM and agent tracing and evaluation: licenses, self-hosting, OpenTelemetry, pricing, retention, and where MLflow fits."
slug: arize-phoenix-vs-langsmith
tags:
  [
    Arize Phoenix vs LangSmith,
    LLM tracing,
    LLM observability tools,
    self-hosted LLM observability,
    OpenTelemetry LLM tracing,
    LangChain tracing,
  ]
date: 2026-12-28
---

Pick Arize Phoenix if you want to run tracing yourself, for free, starting from one `pip install`. Pick LangSmith if your agents are built on LangChain or LangGraph and you want a managed service with per-seat pricing. If you need an OSI-approved license for a self-hosted server, neither fits exactly, and MLflow (Apache-2.0) is the option to compare.

The split here is clear: Phoenix is a self-hosted tool with a managed sibling, Arize AX, while LangSmith is a managed platform whose self-hosted form is an Enterprise add-on. This page compares the two using each vendor's repository, docs, and pricing page, checked on 2026-12-28.

Disclosure: this page was written by MLflow maintainers, and MLflow is the third tool in this comparison. We kept the criteria the same for every tool and say where MLflow falls short.

## TL;DR

- **Arize Phoenix:** source-available under the Elastic License 2.0, free to self-host with no feature gates, SQLite by default. Arize AX is the managed product, from free to $50 a month on self-serve plans.
- **LangSmith:** a proprietary platform with MIT-licensed SDKs. Developer is free for one seat, Plus is $39 per seat a month, and self-hosting needs Enterprise.
- **MLflow:** Apache-2.0, hosted by the Linux Foundation, self-hosted, and covers tracing, evaluation, and the model lifecycle.
- All three accept OpenTelemetry traces. Phoenix and MLflow can trace LangChain apps too.

## How do Arize Phoenix and LangSmith compare?

|                         | Arize Phoenix                                                             | LangSmith                                                        | MLflow                                                         |
| ----------------------- | ------------------------------------------------------------------------- | ---------------------------------------------------------------- | -------------------------------------------------------------- |
| License                 | Elastic License 2.0 (source-available)                                    | Proprietary platform; SDKs MIT                                   | Apache-2.0                                                     |
| Self-hosting            | Free, no feature gates: pip, Docker, Docker Compose, Kubernetes with Helm | Enterprise add-on on your Kubernetes cluster                     | Free: `mlflow server` plus a SQL database and artifact storage |
| Storage                 | SQLite by default; PostgreSQL 14 or later supported                       | PostgreSQL, Redis or Valkey, ClickHouse or SmithDB, blob storage | A SQL database plus artifact storage                           |
| Managed free tier       | Arize AX Free: 25k spans a month, 1 GB, 15 days                           | Developer: 1 seat, 5k base traces a month, 14 days               | No managed tier from the project                               |
| First paid managed tier | Arize AX Pro: $50 a month, 50k spans, 10 GB, 30 days                      | Plus: $39 per seat a month, 10k base traces                      | Not applicable                                                 |
| Seats                   | Unlimited users on all AX plans                                           | Every invited user is a seat                                     | No seats                                                       |
| OpenTelemetry ingest    | OTLP over HTTP at `/v1/traces` and gRPC; OpenInference instrumentation    | OTLP at your LangSmith API URL plus `/otel`                      | OTLP at `/v1/traces` (3.6.0 and later)                         |

Prices are list prices on each vendor's pricing page on 2026-12-28. An Arize span and a LangSmith base trace are different measures, since one trace contains many spans.

## 1. Arize Phoenix: best for self-hosted tracing from day one

Phoenix's [README](https://github.com/Arize-ai/phoenix) says it is "built on OpenTelemetry and is vendor, language, and framework agnostic," with framework instrumentation from OpenInference for Python, TypeScript, Java, and Go.

**Getting started:** `pip install arize-phoenix` and `phoenix serve` start a UI on port 6006 with an OTLP endpoint at `http://localhost:6006/v1/traces` ([terminal docs](https://arize.com/docs/phoenix/self-hosting/deployment-options/terminal)). The [self-hosting docs](https://arize.com/docs/phoenix/self-hosting) say Phoenix "is free to self-host with no feature limitations," and list Docker, Kubernetes, and one-click templates for several clouds.

**License:** Phoenix "is licensed under the terms of the Elastic License 2.0 (ELv2)." The [LICENSE](https://github.com/Arize-ai/phoenix/blob/main/LICENSE) forbids offering it to third parties "as a hosted or managed service," and allows internal use.

**Managed option:** [Arize AX](https://arize.com/pricing/) is free for 25k spans a month with 15-day retention, and Pro is $50 a month for 50k spans and 30 days, with unlimited users. AX Enterprise offers "SaaS or Self-Hosted."

**Where it falls short:** ELv2 is not OSI-approved. Phoenix's experiments are evaluation runs over datasets. It does not provide a model registry or general ML experiment tracking.

**Best for:** teams that want free self-hosted tracing and evals without a sales call. See our [Arize Phoenix alternative](/arize-phoenix-alternative) page for more.

## 2. LangSmith: best for a managed LangChain workflow

LangSmith is LangChain's managed platform for tracing, evals, datasets, annotation queues, and a Prompt Hub and Playground ([pricing page](https://www.langchain.com/pricing)). Its [OpenTelemetry guide](https://docs.langchain.com/langsmith/trace-with-opentelemetry) covers apps outside LangChain.

**Pricing:** Developer is $0 per seat with one seat and up to 5k base traces a month. Plus is $39 per seat a month with up to 10k base traces. Base traces keep 14 days, and extended traces keep 180 days for an extra fee.

**Self-hosting:** The [self-hosting docs](https://docs.langchain.com/langsmith/self-hosted) call it "an add-on to the Enterprise plan." It runs on Kubernetes with PostgreSQL, Redis or Valkey, ClickHouse (or SmithDB on 0.17 and later), and blob storage.

**Where it falls short:** No self-hosting without Enterprise, and per-seat billing grows with team size.

**Best for:** LangChain and LangGraph teams that want the vendor to run the platform. See our [LangSmith alternative](/langsmith-alternative) page for more.

## 3. MLflow: Apache-2.0 and self-hosted

MLflow is an Apache-2.0 platform for agents, LLMs, and ML models, hosted by the Linux Foundation. MLflow Tracing "is fully compatible with OpenTelemetry" ([tracing docs](https://mlflow.org/docs/latest/genai/tracing/)) and traces LangChain and LangGraph with one call:

```python
import mlflow

mlflow.set_tracking_uri("http://localhost:5000")  # started with `mlflow server --port 5000`
mlflow.set_experiment("phoenix-vs-langsmith-trial")
mlflow.langchain.autolog()
```

The server also runs [evaluation](https://mlflow.org/docs/latest/genai/eval-monitor/) with built-in LLM judges and keeps a [prompt registry](https://mlflow.org/docs/latest/genai/prompt-registry/).

**Where it falls short:** You operate it. MLflow is broader than Phoenix or LangSmith, so they can move faster on a narrow tracing feature.

**Best for:** teams that need an OSI-approved license on a self-hosted server, or that already use MLflow for models.

## Which one fits your team?

- **A LangGraph team of eight that wants zero ops.** LangSmith Plus is $312 a month for eight seats before overage. Arize AX Pro is $50 a month with unlimited users but caps included spans at 50k.
- **A security-conscious team that wants traces on its own servers today.** Phoenix and MLflow both self-host for free. LangSmith needs Enterprise.
- **A legal team with an OSI-only policy.** Phoenix's ELv2 does not meet an OSI-only policy. MLflow's Apache-2.0 will.

The $312 figure is eight seats at LangSmith's listed $39 per seat, with no overage.

## Which one should you pick?

- **Free self-hosted tracing, and ELv2 is acceptable:** Arize Phoenix.
- **Managed service for LangChain or LangGraph:** LangSmith.
- **Self-hosted with an Apache-2.0 license, plus experiment tracking:** MLflow.

## FAQ

### Is Arize Phoenix a free alternative to LangSmith?

Yes, for self-hosting. Phoenix is free to self-host with no feature gates, while LangSmith's self-hosted deployment is an Enterprise add-on. Phoenix is licensed under ELv2, which is source-available rather than OSI-approved open source.

### Does Arize Phoenix work with LangChain?

Yes. Phoenix uses OpenInference instrumentors for frameworks and model providers, and accepts any OpenTelemetry traces. MLflow also traces LangChain with `mlflow.langchain.autolog()`.

### Can I self-host LangSmith?

Only on Enterprise. LangSmith's docs describe self-hosting as an Enterprise add-on that runs on your Kubernetes cluster.

### How do Phoenix and LangSmith price their managed tiers?

Arize AX, the managed sibling of Phoenix, is free for 25k spans a month and $50 a month on Pro for 50k spans, with unlimited users. LangSmith charges $39 per seat a month on Plus, with 10k base traces included.

### Which has longer trace retention?

On managed self-serve plans, Arize AX Pro keeps 30 days and LangSmith keeps base traces for 14 days, or 180 days for extended traces at extra cost. Self-hosted Phoenix and MLflow keep data as long as your database does.

## Next step

To compare MLflow with Phoenix or LangSmith, run `pip install mlflow` and `mlflow server --port 5000`, add `mlflow.langchain.autolog()`, and run the same agent against each. Our [agent tracing guide](/agent-tracing) covers the setup.
