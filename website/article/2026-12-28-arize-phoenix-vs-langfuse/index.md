---
title: "Arize Phoenix vs Langfuse (and MLflow): Which LLM Observability Tool Should You Self-Host?"
description: "Arize Phoenix and Langfuse compared for self-hosted LLM and agent observability: licenses, infrastructure, OpenTelemetry, pricing, and where MLflow fits as a third option."
slug: arize-phoenix-vs-langfuse
tags:
  [
    Arize Phoenix vs Langfuse,
    self-hosted LLM observability,
    open source LLM observability,
    LLM tracing,
    OpenTelemetry LLM tracing,
    LLM evaluation,
  ]
date: 2026-12-28
---

Pick Arize Phoenix if you want to start tracing on a laptop with one `pip install` and can accept the Elastic License 2.0. Pick Langfuse if you want an MIT-licensed core and are ready to run PostgreSQL, ClickHouse, Redis, and blob storage in production. If you also want an Apache-2.0 license and experiment tracking in the same server, MLflow is the third option worth a look.

Both Phoenix and Langfuse are free to self-host, and both take OpenTelemetry traces. The real differences are the license text, how much infrastructure a production deployment needs, and what the managed tiers cost if you stop self-hosting. This page compares the two on those points, using each project's own repository, docs, and pricing page, all checked on 2026-12-28.

Disclosure: this page was written by MLflow maintainers, and MLflow is the third tool in this comparison. We kept the criteria the same for every tool and say where MLflow falls short.

## TL;DR

- **Arize Phoenix:** source-available under the Elastic License 2.0 (ELv2), free to self-host with no feature gates, and runs on SQLite by default. The managed product, Arize AX, is a separate offering.
- **Langfuse:** MIT licensed except for its `ee` folders. A production self-host needs PostgreSQL, ClickHouse, Redis or Valkey, and S3-compatible storage. ClickHouse acquired Langfuse in January 2026 and said there are no planned licensing changes.
- **MLflow:** Apache-2.0, hosted by the Linux Foundation, and covers tracing, evaluation, prompt management, and the classic ML lifecycle in one server.
- All three accept OTLP traces over HTTP.

## How do Arize Phoenix and Langfuse compare?

|                           | Arize Phoenix                                                                    | Langfuse                                                                      | MLflow                                                                   |
| ------------------------- | -------------------------------------------------------------------------------- | ----------------------------------------------------------------------------- | ------------------------------------------------------------------------ |
| License                   | Elastic License 2.0 (source-available, not OSI-approved)                         | MIT, except `ee` folders                                                      | Apache-2.0                                                               |
| Minimum self-host         | `pip install arize-phoenix`, then `phoenix serve` (SQLite by default)            | Docker Compose on a single VM                                                 | `pip install mlflow`, then `mlflow server` (SQLite works for a trial)    |
| Production storage        | PostgreSQL 14 or later (optional; SQLite with a persistent disk also works)      | PostgreSQL, ClickHouse, Redis or Valkey, S3-compatible blob storage           | A SQL database plus artifact storage                                     |
| OpenTelemetry ingest      | OTLP over HTTP at `/v1/traces`, plus gRPC; instrumentation through OpenInference | OTLP over HTTP at `/api/public/otel`; gRPC not supported yet                  | OTLP over HTTP at `/v1/traces` (MLflow 3.6.0 and later)                  |
| Managed free tier         | Arize AX Free: 25k spans a month, 1 GB, 15-day retention                         | Hobby: 50k units a month, 30 days of data access, 2 users                     | No managed tier from the project                                         |
| First paid managed tier   | Arize AX Pro: $50 a month, 50k spans, 10 GB, 30-day retention                    | Core: $29 a month, 100k units, 90 days, unlimited users                       | Not applicable                                                           |
| Evaluation                | LLM-as-a-judge evaluators, datasets, experiments, playground, annotations        | LLM-as-judge evaluators, datasets, experiments, annotation queues, playground | Built-in LLM judges, custom scorers, evaluation datasets, human feedback |
| GitHub stars (2026-12-28) | about 12.8k                                                                      | about 39.1k                                                                   | about 30.6k                                                              |

Prices are list prices on each vendor's pricing page on 2026-12-28. An Arize span and a Langfuse unit are different measures: Langfuse counts "each trace, observation, score, and facet result" as one unit. Price your own volume on each.

## 1. Arize Phoenix: best for starting on a laptop

Phoenix is Arize's open-source tracing and evaluation tool. Its [README](https://github.com/Arize-ai/phoenix) says it "is built on OpenTelemetry and is vendor, language, and framework agnostic," with instrumentation for Python, TypeScript, Java, and Go coming from the separate OpenInference project.

**Getting started:** `pip install arize-phoenix` and `phoenix serve` start the UI on port 6006 and an OTLP endpoint at `http://localhost:6006/v1/traces` ([terminal deployment docs](https://arize.com/docs/phoenix/self-hosting/deployment-options/terminal)). The [quickstart](https://arize.com/docs/phoenix/get-started/get-started-tracing) notes that "a local Phoenix needs no API key." SQLite is the default store, and PostgreSQL 14 or later is supported when you need a shared server ([Docker docs](https://arize.com/docs/phoenix/self-hosting/deployment-options/docker)).

**License:** The README says Phoenix "is licensed under the terms of the Elastic License 2.0 (ELv2)." Arize's [license page](https://arize.com/docs/phoenix/self-hosting/license) adds that self-hosting "on your own infrastructure or in your cloud account is free and fully permitted. There are no feature gates." ELv2 does restrict one thing: you "may not provide the software to third parties as a hosted or managed service" ([LICENSE](https://github.com/Arize-ai/phoenix/blob/main/LICENSE)).

**Where it falls short:** ELv2 is not an OSI-approved license, so legal teams with an OSI-only policy will flag it. Phoenix also focuses on tracing, evaluation, and prompt iteration, so you need another tool for general ML experiment tracking or a model registry.

**Best for:** individual developers and small teams who want traces on screen in minutes and may move to a managed tier later. For a longer one-to-one view, see our [Arize Phoenix alternative](/arize-phoenix-alternative) page.

## 2. Langfuse: best for a permissive core license and a full product

Langfuse's [repository](https://github.com/langfuse/langfuse) says it "is MIT licensed, except for the `ee` folders." Its [self-hosting docs](https://langfuse.com/self-hosting) say "some add-on features require a license key."

**Infrastructure:** Docker Compose covers "local use and small single-VM deployments." Production runs on Kubernetes with Helm, or on AWS, Azure, or GCP. The [architecture](https://langfuse.com/self-hosting) uses PostgreSQL for transactional data, ClickHouse for observability data, Redis or Valkey as a cache and job queue, and S3-compatible storage for events and attachments. The Helm chart can reuse data stores you already run.

**OpenTelemetry:** Langfuse "can receive traces on the `/api/public/otel` (OTLP) endpoint" and supports OTLP over HTTP with JSON or protobuf. Its [OpenTelemetry docs](https://langfuse.com/integrations/native/opentelemetry) also say "gRPC is not supported yet."

**Ownership:** In January 2026, [Langfuse joined ClickHouse](https://langfuse.com/blog/joining-clickhouse). The post says "Langfuse stays open source and self-hostable" and "there are no planned changes to licensing."

**Where it falls short:** Four backing services is more to operate than a single database, especially for a small team. The `ee` features are not MIT, so check which ones you need before you count on the permissive license.

**Best for:** teams that want a dedicated LLM engineering product with prompt management and annotation queues, and that already run, or are willing to run, ClickHouse. For a longer view, see our [Langfuse alternative](/langfuse-alternative) page.

## 3. MLflow: the Apache-2.0 option with a broader scope

MLflow is an open-source platform for agents, LLMs, and ML models, hosted by the Linux Foundation. Its [tracing docs](https://mlflow.org/docs/latest/genai/tracing/) say MLflow Tracing "is fully compatible with OpenTelemetry and natively supports GenAI Semantic Conventions for export and ingestion." The tracking server accepts OTLP traces at `/v1/traces` from MLflow 3.6.0, with the experiment ID in an `x-mlflow-experiment-id` header ([ingest docs](https://mlflow.org/docs/latest/genai/tracing/opentelemetry/ingest/)).

```python
import mlflow

mlflow.set_tracking_uri("http://localhost:5000")  # started with `mlflow server --port 5000`
mlflow.set_experiment("phoenix-vs-langfuse-trial")
mlflow.openai.autolog()
```

The same server runs [evaluation](https://mlflow.org/docs/latest/genai/eval-monitor/) with built-in LLM-as-a-judge scorers, stores [evaluation datasets](https://mlflow.org/docs/latest/genai/datasets/), and keeps a [prompt registry](https://mlflow.org/docs/latest/genai/prompt-registry/).

**Where it falls short:** MLflow is a broader project than Phoenix or Langfuse, so a tracing-only tool can move faster on a narrow feature. Self-hosting means you own upgrades and access control. Fine-grained permissions for shared resources arrived only in [MLflow 3.17.0](https://github.com/mlflow/mlflow/releases/tag/v3.17.0) (2026-10-07).

**Best for:** teams that want an Apache-2.0 license and one server for traces, evaluation, and the model lifecycle.

## Which should you self-host?

Three situations show how the choice plays out.

- **A solo developer debugging an agent this afternoon.** Phoenix starts with one `pip install`, one command, and no API key. MLflow is similar with `mlflow server`. Langfuse's Docker Compose setup takes longer, because it starts several services.
- **A platform team serving many internal users.** Langfuse's Helm chart and its ClickHouse-backed design are built for scale, at the cost of four services to run. Phoenix on PostgreSQL is lighter. MLflow needs a SQL database and artifact storage.
- **A company with an OSI-only license policy.** Phoenix's ELv2 does not meet an OSI-only policy. Langfuse's MIT core and MLflow's Apache-2.0 license will, as long as you avoid Langfuse's `ee` features.

## Which one should you pick?

- **Fastest local start, and ELv2 is acceptable:** Arize Phoenix.
- **Permissive core license, a full LLM product, and you can run ClickHouse:** Langfuse.
- **Apache-2.0, and you also track experiments or register models:** MLflow.

Run the same agent against two of them for a week. Storage growth and the time you spend operating the stack will tell you more than a feature table.

## FAQ

### Is Arize Phoenix open source?

Phoenix's code is public and free to self-host, but it is licensed under the Elastic License 2.0, which is not an OSI-approved open-source license. ELv2 blocks offering Phoenix to third parties as a hosted or managed service. Using it inside your own company is allowed.

### Is Langfuse still open source after the ClickHouse acquisition?

Yes. Langfuse's announcement says it "stays open source and self-hostable" and that there are no planned licensing changes. The repository is MIT licensed except for its `ee` folders.

### Which is easier to self-host, Phoenix or Langfuse?

Phoenix. It runs as one process on SQLite by default, and PostgreSQL is optional. A production Langfuse deployment needs PostgreSQL, ClickHouse, Redis or Valkey, and blob storage.

### Do Arize Phoenix and Langfuse support OpenTelemetry?

Both do. Phoenix takes OTLP over HTTP at `/v1/traces` and over gRPC, with OpenInference for instrumentation. Langfuse takes OTLP over HTTP at `/api/public/otel` but does not support gRPC yet. MLflow also accepts OTLP over HTTP.

### How much do Phoenix and Langfuse cost?

Both are free to self-host. On the managed side, Arize AX Pro is $50 a month for 50k spans with 30-day retention, and Langfuse Core is $29 a month for 100k units with 90 days of data access, as listed on 2026-12-28.

## Next step

To try MLflow next to the tool you use today, run `pip install mlflow` and `mlflow server --port 5000`, add `mlflow.openai.autolog()` to your app, and compare the trace views. Our [LLM tracing guide](/llm-tracing) walks through the setup, and [Braintrust vs LangSmith vs Langfuse](/articles/braintrust-vs-langsmith-vs-langfuse-agent-observability) covers the managed options.
