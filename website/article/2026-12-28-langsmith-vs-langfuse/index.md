---
title: "LangSmith vs Langfuse (and MLflow): Open Source, Pricing, and Self-Hosting Compared"
description: "LangSmith and Langfuse compared for LLM tracing, evaluation, and prompt management: licenses, self-hosting, per-seat vs per-unit pricing, OpenTelemetry, and where MLflow fits."
slug: langsmith-vs-langfuse
tags:
  [
    LangSmith vs Langfuse,
    open source LangSmith alternative,
    LLM observability tools,
    LLM tracing,
    self-hosted LLM observability,
    prompt management,
  ]
date: 2026-12-28
---

Pick LangSmith if you build on LangChain or LangGraph and want a managed service. Pick Langfuse if you want the same kind of product with an MIT-licensed core that you can self-host for free. If you want an Apache-2.0 server that also covers experiment tracking and a model registry, MLflow is the third option.

The two products overlap a lot: tracing, datasets, LLM-as-judge evals, annotation queues, and prompt management. They differ in license, in who can run the backend, and in what you pay for: LangSmith bills seats and traces, Langfuse bills units with unlimited users from its Core plan up. This page compares them using each vendor's pricing page, docs, and repositories, checked on 2026-12-28.

Disclosure: this page was written by MLflow maintainers, and MLflow is the third tool in this comparison. We kept the criteria the same for every tool and say where MLflow falls short.

## TL;DR

- **LangSmith:** a proprietary platform with MIT-licensed SDKs. Self-hosting is an Enterprise add-on. Billing is per seat plus traces, and base traces are kept 14 days.
- **Langfuse:** MIT licensed except for its `ee` folders, and free to self-host. Cloud billing is per unit (traces, observations, and scores), with unlimited users from Core up. ClickHouse acquired Langfuse in January 2026.
- **MLflow:** Apache-2.0, hosted by the Linux Foundation, free to self-host, and broader in scope than either.
- All three accept OpenTelemetry traces.

## How do LangSmith and Langfuse compare?

|                       | LangSmith                                               | Langfuse                                                            | MLflow                                                         |
| --------------------- | ------------------------------------------------------- | ------------------------------------------------------------------- | -------------------------------------------------------------- |
| License               | Proprietary platform; SDKs MIT                          | MIT, except `ee` folders                                            | Apache-2.0                                                     |
| Self-hosting          | Enterprise add-on on your Kubernetes cluster            | Free: Docker Compose, or Helm on Kubernetes, AWS, Azure, GCP        | Free: `mlflow server` plus a SQL database and artifact storage |
| Free cloud tier       | Developer: $0, 1 seat, 5k base traces a month           | Hobby: $0, 50k units a month, 30 days, 2 users                      | No managed tier from the project                               |
| First paid cloud tier | Plus: $39 per seat a month, 10k base traces             | Core: $29 a month, 100k units, 90 days, unlimited users             | Not applicable                                                 |
| Retention             | Base traces 14 days; extended traces 180 days for a fee | 30 days (Hobby), 90 days (Core), 3 years (Pro and Enterprise)       | As long as you keep the data                                   |
| OpenTelemetry ingest  | OTLP at your LangSmith API URL plus `/otel`             | OTLP over HTTP at `/api/public/otel`                                | OTLP at `/v1/traces` (3.6.0 and later)                         |
| Prompt management     | Prompt Hub and Playground                               | Prompt management with versioning, release labels, and a playground | Prompt registry                                                |
| Human review          | Annotation queue                                        | Annotation queues                                                   | Human feedback on traces                                       |

Prices are list prices on each vendor's pricing page on 2026-12-28. A LangSmith base trace and a Langfuse unit are different measures, since Langfuse counts "each trace, observation, score, and facet result" as one unit.

## 1. LangSmith: best for LangChain-native teams

LangSmith is built by the LangChain team, and it is built for LangChain and LangGraph apps. It also works outside LangChain: its [OpenTelemetry guide](https://docs.langchain.com/langsmith/trace-with-opentelemetry) says LangSmith "receives spans at its OTLP endpoint and displays them as traces."

**Pricing:** The [pricing page](https://www.langchain.com/pricing) lists Developer at $0 per seat (one seat, up to 5k base traces a month) and Plus at $39 per seat a month (up to 10k base traces). Enterprise is custom. Base traces keep 14 days, and you can upgrade them to extended traces with 180 days for an extra fee. Every invited user counts as a seat.

**Self-hosting:** The [self-hosting docs](https://docs.langchain.com/langsmith/self-hosted) describe "an add-on to the Enterprise plan" that runs in your Kubernetes cluster, with PostgreSQL, Redis or Valkey, ClickHouse (or SmithDB on 0.17 and later), and blob storage.

**Where it falls short:** You cannot run the backend yourself without an Enterprise contract, and seat pricing adds up for teams where many people only read traces.

**Best for:** LangChain and LangGraph teams that want a managed service and are fine paying per seat. For a one-to-one view, see our [LangSmith alternative](/langsmith-alternative) page.

## 2. Langfuse: an open-source option with the same product shape

Langfuse covers most of the same ground as LangSmith: tracing, datasets, experiments, LLM-as-judge evaluators, annotation queues, and prompt management with versioning and a playground ([pricing feature table](https://langfuse.com/pricing)). The difference is that you can run all of the core yourself.

**License and ownership:** The [repository](https://github.com/langfuse/langfuse) is "MIT licensed, except for the `ee` folders." In January 2026 [Langfuse joined ClickHouse](https://langfuse.com/blog/joining-clickhouse), and the post says "there are no planned changes to licensing."

**Self-hosting:** The [self-hosting docs](https://langfuse.com/self-hosting) cover Docker Compose for single-VM use and Helm on Kubernetes, AWS, Azure, or GCP for production. A production deployment needs PostgreSQL, ClickHouse, Redis or Valkey, and S3-compatible blob storage.

**Pricing:** On [Langfuse Cloud](https://langfuse.com/pricing), Hobby is free with 50k units a month and 30 days of data access. Core is $29 a month with 100k units and 90 days, and Pro is $199 a month with 3 years of data access. Overage starts at $8 per 100k units and falls at higher volume. Core and up include unlimited users.

**Where it falls short:** Four backing services is real operational work. Some features sit in the `ee` folders under a separate license, so check before you count on MIT for everything.

**Best for:** teams that want a LangSmith-like product, unlimited users, and the option to self-host. For a longer view, see our [Langfuse alternative](/langfuse-alternative) page.

## 3. MLflow: Apache-2.0 tracing, evaluation, and the model lifecycle

MLflow is an Apache-2.0 platform for agents, LLMs, and ML models, hosted by the Linux Foundation. Its [tracing docs](https://mlflow.org/docs/latest/genai/tracing/) say MLflow Tracing "is fully compatible with OpenTelemetry," and its LangChain integration traces chains and graphs with one call:

```python
import mlflow

mlflow.set_tracking_uri("http://localhost:5000")  # started with `mlflow server --port 5000`
mlflow.set_experiment("langsmith-vs-langfuse-trial")
mlflow.langchain.autolog()
```

The same server runs [evaluation](https://mlflow.org/docs/latest/genai/eval-monitor/) with built-in LLM judges, stores datasets, collects [human feedback](https://mlflow.org/docs/latest/genai/assessments/feedback/), and keeps a [prompt registry](https://mlflow.org/docs/latest/genai/prompt-registry/).

**Where it falls short:** MLflow is a broader project, so LangSmith and Langfuse can ship narrow LLM features faster. Self-hosting means you own upgrades and access control.

**Best for:** teams that want one Apache-2.0 server for traces, evaluation, and experiment tracking.

## Which one fits your team?

- **A five-person startup on LangGraph.** LangSmith Plus is $39 per seat, so five seats cost $195 a month before trace overage. Langfuse Core is $29 a month with unlimited users and 100k units. Units and traces differ, so price your volume on both.
- **A company that must keep traces in its network.** LangSmith needs an Enterprise contract for that. Langfuse and MLflow can be self-hosted today at no license cost.
- **A team that already uses MLflow for models.** Agent traces land next to the runs and models they relate to, with no second system to run.

The $195 figure is five seats at LangSmith's listed $39 per seat, with no overage.

## Which one should you pick?

- **LangChain or LangGraph, managed service, seat pricing is fine:** LangSmith.
- **A LangSmith-like product you can self-host, with unlimited users:** Langfuse.
- **Apache-2.0, plus experiment tracking and a model registry:** MLflow.

## FAQ

### Is Langfuse an open-source alternative to LangSmith?

Yes. Langfuse covers tracing, evaluation, datasets, annotation queues, and prompt management, and its repository is MIT licensed except for the `ee` folders. LangSmith's platform is proprietary, and only its SDKs are MIT. MLflow is another open-source alternative, under Apache-2.0.

### Can I self-host LangSmith?

Only on the Enterprise plan. LangSmith's docs describe self-hosting as an Enterprise add-on that runs in your Kubernetes cluster. Langfuse and MLflow can be self-hosted for free.

### Is LangSmith or Langfuse cheaper?

For teams with more than a few people, Langfuse Cloud usually costs less to start, because Core is $29 a month with unlimited users while LangSmith Plus is $39 per seat. At high trace volume, overage on both matters more than the base price, so model your own numbers.

### Does Langfuse work with LangChain?

Yes. Langfuse has a LangChain integration and also accepts OpenTelemetry traces. MLflow traces LangChain and LangGraph with `mlflow.langchain.autolog()`.

### Did ClickHouse buying Langfuse change its license?

No. The January 2026 announcement says Langfuse "stays open source and self-hostable" and that there are no planned changes to licensing.

## Next step

To see MLflow next to LangSmith or Langfuse, run `pip install mlflow` and `mlflow server --port 5000`, add `mlflow.langchain.autolog()`, and compare the trace views. Our [LLM tracing guide](/llm-tracing) covers the setup.
