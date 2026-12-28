---
title: "LangSmith vs Braintrust (and MLflow): Pricing, Deployment, and Evaluation Compared"
description: "LangSmith and Braintrust compared for LLM tracing and evaluation: how each bills, where your data can live, OpenTelemetry support, and when an open-source option like MLflow fits better."
slug: langsmith-vs-braintrust
tags:
  [
    LangSmith vs Braintrust,
    LLM evaluation platforms,
    LLM observability tools,
    agent evaluation,
    OpenTelemetry LLM tracing,
    open source LLM observability,
  ]
date: 2026-12-28
---

Pick LangSmith if your agents run on LangChain or LangGraph and you are fine paying per seat. Pick Braintrust if evaluation and scoring are the center of your workflow and you would rather pay for data and scores than for seats. If you need the whole stack under an open-source license on your own infrastructure, neither fits well, and MLflow is the option to look at.

LangSmith and Braintrust are both managed platforms with open-source SDKs. They differ most in how the bill grows, how long traces are kept, and what you must sign to keep data in your own cloud. This page compares them on those points, using each vendor's pricing page, docs, and SDK repositories, checked on 2026-12-28.

Disclosure: this page was written by MLflow maintainers, and MLflow is the third tool in this comparison. We kept the criteria the same for every tool and say where MLflow falls short.

## TL;DR

- **LangSmith:** billed per seat plus traces. Base traces are kept 14 days, extended traces 180 days. Self-hosted and hybrid deployments are Enterprise options.
- **Braintrust:** billed on processed data and scores, with unlimited users on its self-serve plans. Retention is 14 days on Starter and 30 days on Pro. Its deployment docs compare SaaS with bring your own cloud (BYOC).
- **MLflow:** Apache-2.0 and self-hosted, so the bill is your own infrastructure. You also run it yourself.
- Both LangSmith and Braintrust publish open-source SDKs (MIT and Apache-2.0) but no open-source license for the platform.

## How do LangSmith and Braintrust compare?

|                        | LangSmith                                               | Braintrust                                                           | MLflow                                                        |
| ---------------------- | ------------------------------------------------------- | -------------------------------------------------------------------- | ------------------------------------------------------------- |
| Platform license       | Proprietary; SDKs MIT                                   | Proprietary; SDKs Apache-2.0                                         | Apache-2.0                                                    |
| Free tier              | Developer: $0, 1 seat, 5k base traces a month           | Starter: $0, 1 GB processed data, 10k scores, unlimited users        | Free to self-host                                             |
| First paid tier        | Plus: $39 per seat a month, 10k base traces             | Pro: $249 a month, 5 GB, 50k scores                                  | Not applicable                                                |
| What the bill grows by | Seats and traces                                        | Processed GB and scores                                              | Your own infrastructure                                       |
| Retention              | Base traces 14 days; extended traces 180 days for a fee | 14 days (Starter), 30 days (Pro, extendable at $0.50 per GB a month) | As long as you keep the data                                  |
| Data in your own cloud | Enterprise: self-hosted or hybrid                       | Enterprise: on-prem or hosted; docs compare SaaS and BYOC            | Always, since you run it                                      |
| OpenTelemetry ingest   | OTLP at your LangSmith API URL plus `/otel`             | OTLP at `https://api.braintrust.dev/otel/v1/traces`                  | OTLP at `/v1/traces` on the tracking server (3.6.0 and later) |
| Human review           | Annotation queues                                       | Human review                                                         | Human feedback on traces                                      |

Prices are list prices on each vendor's pricing page on 2026-12-28. Overage differs too: Braintrust Pro adds $3 per GB and $1.50 per 1k scores, and LangSmith charges pay-as-you-go once a plan's included base traces run out (5k on Developer, 10k on Plus).

## 1. LangSmith: best for LangChain and LangGraph teams

LangSmith is LangChain's platform for tracing, evaluation, and prompt work. Its [pricing page](https://www.langchain.com/pricing) lists tracing, monitoring, online and offline evals, dataset collection, an annotation queue for human feedback, and a Prompt Hub and Playground.

**Pricing:** Developer is $0 per seat with one seat and up to 5k base traces a month. Plus is $39 per seat a month with up to 10k base traces. Enterprise is custom. The pricing FAQ says base traces "have a shorter retention period of 14 days," and extended traces keep 180 days for an extra fee. Every invited user counts as a seat.

**Deployment:** Enterprise adds "self-hosted and hybrid deployment options." The [self-hosting docs](https://docs.langchain.com/langsmith/self-hosted) call it "an add-on to the Enterprise plan" that runs in your own Kubernetes cluster, backed by PostgreSQL, Redis or Valkey, ClickHouse, and blob storage. Version 0.17 and later can replace ClickHouse with SmithDB on new installs.

**OpenTelemetry:** LangSmith "receives spans at its OTLP endpoint and displays them as traces," so agents outside LangChain can send traces too ([OpenTelemetry guide](https://docs.langchain.com/langsmith/trace-with-opentelemetry)). The SDKs are MIT licensed in the [langsmith-sdk](https://github.com/langchain-ai/langsmith-sdk) repository.

**Where it falls short:** Per-seat pricing gets expensive for wide teams where most people only read traces, and 14-day base retention is short for regressions that surface weeks later. Keeping data in your own network requires an Enterprise contract.

**Best for:** teams already on LangChain or LangGraph who want a managed service. For a one-to-one view, see our [LangSmith alternative](/langsmith-alternative) page.

## 2. Braintrust: best for score-driven evaluation

Braintrust describes its product as a loop that connects "production traces, human feedback, test datasets, experiments, quality scores, prompt iteration, model routing, and deployment controls" ([llms.txt](https://www.braintrust.dev/llms.txt)). A scorer in Braintrust is "a rule, model, or human review step that judges whether an output is good."

**Pricing:** The [pricing page](https://www.braintrust.dev/pricing) lists Starter at $0 with 1 GB of processed data, 10k scores, and 14-day retention. Pro is $249 a month with 5 GB, 50k scores, and 30-day retention, extendable at $0.50 per GB a month. Both plans include unlimited users, projects, datasets, playgrounds, and experiments.

**Deployment:** Enterprise includes "on-prem or hosted deployment for high volume or privacy-sensitive data." Braintrust's docs index lists a [deployment options](https://docs.braintrust.dev/admin/deployment) page that compares SaaS and BYOC deployments.

**OpenTelemetry:** The [JavaScript SDK's OpenTelemetry integration](https://github.com/braintrustdata/braintrust-sdk-javascript/tree/main/integrations/otel-js) sends spans to `https://api.braintrust.dev/otel/v1/traces` by default. The [JavaScript](https://github.com/braintrustdata/braintrust-sdk-javascript) and [Python](https://github.com/braintrustdata/braintrust-sdk-python) SDKs are Apache-2.0.

**Where it falls short:** 14 or 30 days of retention on the self-serve plans is short if you compare against last quarter's behavior. Data residency means an Enterprise conversation.

**Best for:** teams that treat evals as the main workflow and want many people in the tool without paying per seat. For a longer view, see our [Braintrust alternative](/braintrust-alternative) page.

## 3. MLflow: when you need it all under an open-source license

MLflow is an Apache-2.0 platform for agents, LLMs, and ML models, hosted by the Linux Foundation. MLflow Tracing "is fully compatible with OpenTelemetry and natively supports GenAI Semantic Conventions for export and ingestion" ([tracing docs](https://mlflow.org/docs/latest/genai/tracing/)), and the [evaluation docs](https://mlflow.org/docs/latest/genai/eval-monitor/) cover built-in LLM-as-a-judge scorers, evaluation datasets, human feedback, and production monitoring.

```python
import mlflow

mlflow.set_tracking_uri("http://localhost:5000")  # started with `mlflow server --port 5000`
mlflow.set_experiment("langsmith-vs-braintrust-trial")
mlflow.langchain.autolog()
```

**Where it falls short:** You operate it: upgrades, storage, backups, and access control are yours. Managed products ship polish faster on narrow features such as evaluation dashboards.

**Best for:** teams whose traces must stay in their own network and who want no per-seat or per-GB bill.

## Which one fits your team?

- **A 10-person team that mostly reads traces.** LangSmith Plus at $39 per seat is $390 a month before trace overage. Braintrust Pro is $249 a month with unlimited users, metered on data and scores instead. Your own volume decides which is cheaper.
- **An eval-heavy team running thousands of scored test cases a week.** Scores are a metered line on Braintrust (10k on Starter, 50k on Pro), so estimate your score count first. LangSmith bills per seat plus base traces, so count seats as well as traces.
- **A regulated company.** Both vendors offer in-your-cloud deployment on Enterprise only. MLflow runs anywhere you can run a Python server and a database.

The $390 figure is 10 seats at LangSmith's listed $39 per seat, with no overage.

## Which one should you pick?

- **You build on LangChain or LangGraph and want a managed service:** LangSmith.
- **Evaluation and scoring are your main workflow, and many people need access:** Braintrust.
- **Data must stay in your network, and you want an open-source license for the whole stack:** MLflow.

## FAQ

### Is LangSmith or Braintrust open source?

Neither platform is open source. LangSmith's SDKs are MIT licensed and Braintrust's SDKs are Apache-2.0, but the backends that store and display traces are proprietary. MLflow, Langfuse, and Arize Phoenix are the self-hostable alternatives with public code.

### Which is cheaper, LangSmith or Braintrust?

It depends on team size and volume. LangSmith charges $39 per seat a month on Plus, while Braintrust Pro starts at $249 a month with unlimited users and meters processed data and scores. Seat count drives the LangSmith bill, and data and score volume drive the Braintrust bill, so price your own numbers on both.

### Can I self-host LangSmith or Braintrust?

Only on Enterprise plans. LangSmith offers self-hosted and hybrid deployments as an Enterprise add-on, and Braintrust lists on-prem or hosted deployment on Enterprise and documents BYOC.

### Do LangSmith and Braintrust support OpenTelemetry?

Yes. LangSmith takes OTLP spans at its API URL plus `/otel`, and Braintrust's SDK sends OTLP traces to `https://api.braintrust.dev/otel/v1/traces`. MLflow also accepts OTLP traces on its tracking server.

### How long do LangSmith and Braintrust keep traces?

LangSmith keeps base traces for 14 days and extended traces for 180 days. Braintrust keeps data 14 days on Starter and 30 days on Pro, with paid extension. Braintrust's Enterprise plan includes custom data retention and export. LangSmith's pricing page does not list Enterprise retention terms, so confirm them with LangSmith.

## Next step

To compare MLflow with either platform, run `pip install mlflow` and `mlflow server --port 5000`, add autologging for your framework, and send the same agent's traces to both. See the [LLM evaluation guide](/llm-evaluation) for scoring traces, and [Braintrust vs LangSmith vs Langfuse](/articles/braintrust-vs-langsmith-vs-langfuse-agent-observability) for the three-way view.
