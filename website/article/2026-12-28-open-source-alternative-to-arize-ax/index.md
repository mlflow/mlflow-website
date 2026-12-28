---
title: "Open-Source Alternative to Arize AX: Self-Hosted LLM Observability with MLflow"
description: "Looking for an open-source alternative to Arize AX? How Arize AX, Arize Phoenix, and MLflow differ on license, self-hosting, pricing, retention, and LLM tracing and evaluation."
slug: open-source-alternative-to-arize-ax
tags:
  [
    Arize AX alternative,
    open source Arize alternative,
    Arize Phoenix,
    LLM observability,
    self-hosted LLM observability,
    LLM evaluation,
  ]
date: 2026-12-28
---

If you want an open-source alternative to Arize AX, you have two real choices: Arize's own Phoenix, which is free to self-host under the Elastic License 2.0, or MLflow, which is Apache-2.0 and hosted by the Linux Foundation. Langfuse (MIT core) is a third. Arize AX itself is a managed platform: free for 25k spans a month, $50 a month on Pro, and self-hosted only on Enterprise.

Arize sells two products that are easy to mix up. Arize AX is the commercial platform for tracing, evals, monitoring, and classic ML observability. Phoenix is the open-source tool for tracing and evaluation that shares AX's OpenTelemetry and OpenInference instrumentation. This page explains the difference and compares AX with the open-source options, using Arize's pricing page, docs, and GitHub repository, all checked on 2026-12-28.

Disclosure: this page was written by MLflow maintainers. We kept the criteria the same for every tool and say where MLflow falls short.

## TL;DR

- **Arize AX:** managed. Free has 25k spans, 1 GB, and 15-day retention a month; Pro is $50 a month for 50k spans, 10 GB, and 30 days; Enterprise is custom and adds self-hosting. Users are unlimited on every plan.
- **Arize Phoenix:** Arize's open-source tool, licensed under ELv2. Its [license page](https://arize.com/docs/phoenix/self-hosting/license) says self-hosting "is free and fully permitted. There are no feature gates." It focuses on tracing, evaluation, datasets, experiments, and prompts. Signal issue grouping, managed agents, and classic ML dashboards are AX features.
- **MLflow:** Apache-2.0, self-hosted, and covers tracing, LLM-as-a-judge evaluation, datasets, human feedback, a prompt registry, and the classic ML lifecycle.
- Your existing OpenTelemetry or OpenInference instrumentation keeps working if you move: all three accept OTLP traces.

## Arize AX vs Arize Phoenix: what is the difference?

|                 | Arize AX                                          | Arize Phoenix                          |
| --------------- | ------------------------------------------------- | -------------------------------------- |
| What it is      | Managed AI engineering and observability platform | Tracing and evaluation tool (ELv2)     |
| License         | Commercial                                        | Elastic License 2.0 (source-available) |
| Where it runs   | SaaS; self-hosted on Enterprise                   | Your laptop, server, or cloud          |
| Price           | Free, $50 a month (Pro), or custom (Enterprise)   | Free                                   |
| Instrumentation | OpenTelemetry and OpenInference                   | OpenTelemetry and OpenInference        |

The [pricing page](https://arize.com/pricing) lists Phoenix as "open-source observability and evals" and says "stay local, stay open, and move to Arize AX only when you need it."

## How does Arize AX compare with the open-source options?

|              | Arize AX                                                               | Arize Phoenix                                         | MLflow                                                         |
| ------------ | ---------------------------------------------------------------------- | ----------------------------------------------------- | -------------------------------------------------------------- |
| License      | Commercial                                                             | ELv2                                                  | Apache-2.0                                                     |
| Self-hosting | Enterprise only                                                        | Free, no feature gates                                | Free                                                           |
| Free tier    | 25k spans, 1 GB, 15-day retention a month                              | Free to self-host                                     | Free to self-host                                              |
| Paid tier    | Pro: $50 a month, 50k spans, 10 GB, 30 days                            | Not applicable                                        | Not applicable                                                 |
| Tracing      | Prebuilt tracing for 30+ frameworks, OpenTelemetry                     | OpenTelemetry and OpenInference, OTLP at `/v1/traces` | Autologging for many frameworks, OTLP at `/v1/traces` (3.6.0+) |
| Evaluation   | LLM-as-a-judge, code evals, human review, datasets, experiments, CI/CD | Evaluators, datasets, experiments, playground         | Built-in LLM judges, custom scorers, datasets, human feedback  |
| Monitoring   | Continuous monitoring, dashboards, Slack alerts, Signal issue grouping | Tracing UI and evals; we found no Signal feature      | Production monitoring with scorers on traces                   |
| Classic ML   | Drift and performance dashboards                                       | None found in Phoenix docs                            | Experiment tracking and model registry                         |

Prices and limits are from the [Arize pricing page](https://arize.com/pricing) on 2026-12-28. AX features are from the [Arize AX docs](https://arize.com/docs/ax) and its [tracing setup guide](https://arize.com/docs/ax/instrument/set-up-tracing).

## Arize AX: what it does well

AX bundles a lot into one managed product. Its docs list "prebuilt tracing for 30+ frameworks," evals built from LLM-as-a-judge or code, human review, datasets, experiments with CI/CD, dashboards, and continuous monitoring with Slack alerting. Signal groups recurring failures into ranked issues (10 a month on Free, 25 on Pro). AX also covers classic ML monitoring, with drift and performance dashboards. Users are unlimited, so you don't pay per seat.

**Where it falls short for self-hosters:** you can only run AX in your own environment on Enterprise. The self-serve plans keep data for 15 or 30 days and cap included spans at 25k or 50k a month.

## Arize Phoenix: the open-source path from the same vendor

Phoenix's [README](https://github.com/Arize-ai/phoenix) says it "is built on OpenTelemetry and is vendor, language, and framework agnostic." `pip install arize-phoenix` and `phoenix serve` give you a UI on port 6006 and an OTLP endpoint at `http://localhost:6006/v1/traces` ([terminal docs](https://arize.com/docs/phoenix/self-hosting/deployment-options/terminal)). The [license page](https://arize.com/docs/phoenix/self-hosting/license) says self-hosting "is free and fully permitted. There are no feature gates."

**Where it falls short:** ELv2 is not OSI-approved ([Elastic's ELv2 announcement](https://www.elastic.co/blog/elastic-license-v2) does not claim OSI approval). It bars offering Phoenix to third parties as a hosted or managed service that gives users access to any substantial set of its features. We found no Signal or classic ML dashboard feature in Phoenix's README, license page, or pricing entry; both are listed only under AX. For a longer comparison with MLflow, see our [Arize Phoenix alternative](/arize-phoenix-alternative) page.

## MLflow: the Apache-2.0 option

MLflow is an Apache-2.0 platform for agents, LLMs, and ML models, hosted by the [Linux Foundation](https://mlflow.org/). MLflow Tracing "is fully compatible with OpenTelemetry and natively supports GenAI Semantic Conventions for export and ingestion" ([tracing docs](https://mlflow.org/docs/latest/genai/tracing/)), and the tracking server accepts OTLP at `/v1/traces` from 3.6.0 ([ingest docs](https://mlflow.org/docs/latest/genai/tracing/opentelemetry/ingest/)). Apps already instrumented with OpenTelemetry can point their exporter at MLflow:

```bash
export OTEL_EXPORTER_OTLP_TRACES_ENDPOINT=http://localhost:5000/v1/traces
export OTEL_EXPORTER_OTLP_TRACES_HEADERS=x-mlflow-experiment-id=123
```

The same server runs [evaluation](https://mlflow.org/docs/latest/genai/eval-monitor/) with built-in LLM judges, and it can also run [Arize Phoenix evaluators as scorers](https://mlflow.org/docs/latest/genai/eval-monitor/scorers/third-party/). Like AX, MLflow covers classic ML as well, through experiment tracking and the model registry.

**Where MLflow falls short:** you operate it yourself. It has no counterpart to AX's managed agents or Signal issue grouping, and AX's drift dashboards for production ML models go further than what MLflow offers.

## Which should you choose?

- **You want the vendor to run everything, and 30 days of retention is enough:** Arize AX Pro.
- **You want Arize's tracing and evals for free on your own infrastructure, and ELv2 is acceptable:** Arize Phoenix.
- **You need an OSI-approved license, or one server for GenAI and classic ML experiments:** MLflow.
- **You want an MIT-core LLM product with prompt management and annotation queues:** Langfuse; see our [Langfuse alternative](/langfuse-alternative) page.

## FAQ

### Is Arize AX open source?

No. Arize AX is a commercial managed platform, with self-hosting on Enterprise. Arize's open-source product is Phoenix, which is licensed under the Elastic License 2.0 and is free to self-host.

### What is the difference between Arize AX and Arize Phoenix?

AX is Arize's managed platform, with monitoring, Signal issue grouping, managed agents, and classic ML dashboards. Phoenix is the open-source tool for tracing, evaluation, datasets, and experiments that you run yourself. Both use OpenTelemetry and OpenInference instrumentation.

### How much does Arize AX cost?

AX Free is $0 with 25k spans, 1 GB, and 15-day retention a month. AX Pro is $50 a month with 50k spans, 10 GB, and 30-day retention. Enterprise is custom, as listed on 2026-12-28.

### Can I move from Arize AX to MLflow without re-instrumenting?

Often yes for traces sent over OTLP. AX and Phoenix use OpenTelemetry and OpenInference, and MLflow accepts OTLP traces at `/v1/traces`, so you can point your OTLP exporter at an MLflow server. OpenInference attributes are not documented as mapping to MLflow span fields, so test a trace before you switch. Evals and dashboards need to be rebuilt in MLflow.

### Which open-source alternative to Arize AX fits best?

Arize Phoenix is the closest match if ELv2 is acceptable. MLflow is the Apache-2.0 option and also covers classic ML experiment tracking. Langfuse is an MIT-core option focused on LLM apps.

## Next step

Run `pip install mlflow` and `mlflow server --port 5000`, point your OTLP exporter at `http://localhost:5000/v1/traces`, and compare the trace view with AX. The [OpenTelemetry LLM tracing guide](/opentelemetry-llm-tracing) covers the setup.
