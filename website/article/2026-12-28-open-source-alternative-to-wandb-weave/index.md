---
title: "Open-Source Alternative to W&B Weave: Self-Hosted LLM Tracing and Evaluation with MLflow"
description: "Looking for an open-source alternative to Weights & Biases Weave? How Weave and MLflow compare on license, hosting, pricing, OpenTelemetry, and LLM tracing and evaluation, plus what CoreWeave Agent Lens means for Weave users."
slug: open-source-alternative-to-wandb-weave
tags:
  [
    W&B Weave alternative,
    Weights & Biases Weave alternative,
    open source LLM tracing,
    LLM evaluation,
    self-hosted LLM observability,
    OpenTelemetry LLM tracing,
  ]
date: 2026-12-28
---

If you want an open-source alternative to Weights & Biases Weave that you can run yourself, MLflow is the closest fit: it is Apache-2.0, hosted by the Linux Foundation, and covers both LLM tracing and evaluation and the experiment tracking many W&B users rely on. Langfuse (MIT core) and Arize Phoenix (Elastic License 2.0) are other self-hostable options. Weave's SDK is open source, but the backend that stores and displays your traces is not: it runs on W&B's cloud, or on your own infrastructure as a [self-managed instance](https://docs.coreweave.com/products/wandb/weave/guides/platform/weave-self-managed) that needs a Weave-enabled W&B license.

Weave is also in a transition. CoreWeave has acquired Weights & Biases, W&B pricing now lives on the CoreWeave Forge pricing page, and CoreWeave's docs describe CoreWeave Agent Lens as "the successor to Weights & Biases Weave." This page compares Weave with MLflow using CoreWeave's docs and pricing page and the Weave GitHub repository, all checked on 2026-12-28.

Disclosure: this page was written by MLflow maintainers. We kept the criteria the same for both tools and say where MLflow falls short.

## TL;DR

- **W&B Weave:** the [wandb/weave](https://github.com/wandb/weave) SDK is Apache-2.0. The backend is commercial. In W&B's cloud it is billed by data ingestion: Free includes 1 GB a month, and Pro starts at $60 a month with 1.5 GB, then $0.10 per MB. Self-managed instances need a Weave-enabled license.
- **CoreWeave Agent Lens** is described as Weave's successor. Per the docs, both services already receive your agent tracing data, "so there is nothing to migrate."
- **MLflow:** Apache-2.0, self-hosted, with tracing, LLM-as-a-judge evaluation, datasets, human feedback, a prompt registry, and classic experiment tracking. There is no ingestion bill, because you run it.
- Both accept OpenTelemetry traces.

## How does W&B Weave compare with MLflow?

|                           | W&B Weave                                                                           | MLflow                                                                   |
| ------------------------- | ----------------------------------------------------------------------------------- | ------------------------------------------------------------------------ |
| License                   | SDK Apache-2.0; commercial backend                                                  | Apache-2.0                                                               |
| Where your traces live    | W&B cloud, dedicated cloud, or self-managed with a license                          | Your own server and database                                             |
| Free tier                 | 1 GB a month of Weave data ingestion, up to 5 model seats                           | Free to self-host                                                        |
| Paid tier                 | Pro from $60 a month: 1.5 GB ingestion, then $0.10 per MB; teams under 50 employees | Not applicable                                                           |
| Enterprise                | Custom; additional ingestion $0.20 per MB                                           | Not applicable                                                           |
| OpenTelemetry             | OTLP endpoint for OTel-instrumented agents                                          | OTLP ingest at `/v1/traces` (3.6.0 and later)                            |
| Evaluation                | LLM judges and custom scorers, evaluation comparisons                               | Built-in LLM judges, custom scorers, evaluation datasets, human feedback |
| Experiment tracking       | W&B Models (separate product)                                                       | Built into the same server                                               |
| GitHub stars (2026-12-28) | about 1.2k (wandb/weave)                                                            | about 30.6k (mlflow/mlflow)                                              |

Prices are from the [CoreWeave Forge pricing page](https://www.coreweave.com/forge-pricing) on 2026-12-28. The page says Pro "is designed for early-stage teams and organizations with fewer than 50 employees."

## W&B Weave: what it does well

Weave's [docs](https://docs.coreweave.com/products/wandb/weave) describe tracing an app's "LLM calls and arbitrary functions to trace, version, and collect feedback," and evaluating responses "using LLM judges and custom scorers." OTel-instrumented agents can send traces to Weave's OTLP endpoint with "no Weave SDK installation required." The [Weave product page](https://wandb.ai/site/weave/) adds guardrails with pre-built scorers, monitoring signals, and Slack and webhook automations. If your team already lives in W&B for model training, Weave puts LLM traces in the same account.

**Where it falls short for self-hosters:** Weave's [deployment docs](https://docs.coreweave.com/products/wandb/weave/guides/platform) list multi-tenant cloud, dedicated cloud, and self-managed instances. The self-managed path needs the W&B platform already running, ClickHouse, an S3-compatible bucket, and a Weave-enabled license from W&B Support, so it is a commercial arrangement rather than a free self-host. Data ingestion is metered per MB beyond the included 1 GB or 1.5 GB a month. The product name and docs are also moving to CoreWeave Agent Lens, so check which product you are signing up for.

## MLflow: the open-source option

MLflow is an Apache-2.0 platform for agents, LLMs, and ML models, hosted by the [Linux Foundation](https://mlflow.org/). MLflow Tracing "is fully compatible with OpenTelemetry and natively supports GenAI Semantic Conventions for export and ingestion" ([tracing docs](https://mlflow.org/docs/latest/genai/tracing/)). Its [evaluation docs](https://mlflow.org/docs/latest/genai/eval-monitor/) cover built-in LLM-as-a-judge scorers, custom judges, evaluation datasets, human feedback, and production monitoring.

```python
import mlflow

mlflow.set_tracking_uri("http://localhost:5000")  # started with `mlflow server --port 5000`
mlflow.set_experiment("weave-alternative")
mlflow.openai.autolog()

@mlflow.trace
def answer(question: str) -> str:
    ...
```

The `@mlflow.trace` decorator plays the same role as Weave's ops for tracing your own functions. Because experiment tracking and the model registry live in the same server, fine-tuning runs and agent traces sit side by side, which is the main reason W&B users look at MLflow.

**Where MLflow falls short:** you operate the server, storage, and upgrades. W&B's hosted UI and its team features come ready to use, while a self-hosted MLflow needs you to set up authentication and access control.

## Which should you choose?

- **You want a hosted service and already pay for W&B Models:** Weave, or Agent Lens as it takes over.
- **Traces must stay on your own infrastructure, or you want no ingestion bill:** MLflow. Langfuse and Arize Phoenix also self-host; see our [Langfuse alternative](/langfuse-alternative) and [Arize Phoenix alternative](/arize-phoenix-alternative) pages.
- **You want one open-source server for experiment tracking and LLM tracing:** MLflow.

## FAQ

### Is W&B Weave open source?

The Weave SDK in the wandb/weave repository is Apache-2.0. The backend that stores and displays traces is commercial. Weave's docs list multi-tenant cloud, dedicated cloud, and self-managed deployments, and the self-managed setup needs a Weave-enabled W&B license. MLflow, Langfuse, and Arize Phoenix can be self-hosted without a license.

### What is CoreWeave Agent Lens?

CoreWeave's docs call Agent Lens "the successor to Weights & Biases Weave." They say Weave's agent tracing workflows are available in Agent Lens, and that both services already receive your agent tracing data, so there is nothing to migrate.

### How much does W&B Weave cost?

On the CoreWeave Forge pricing page on 2026-12-28, Free includes 1 GB a month of Weave data ingestion. Pro starts at $60 a month with 1.5 GB, then $0.10 per MB, and Enterprise is custom with additional ingestion at $0.20 per MB.

### Can I send OpenTelemetry traces to MLflow instead of Weave?

Yes. MLflow's tracking server accepts OTLP traces at `/v1/traces` from version 3.6.0, with the experiment ID in an `x-mlflow-experiment-id` header. Point your OTLP exporter at the MLflow server.

### Is MLflow a good alternative to Weights & Biases?

For teams that want to self-host, yes. MLflow covers experiment tracking, a model registry, LLM tracing, and evaluation under Apache-2.0. W&B offers a more polished hosted experience, so the trade is control and cost against convenience.

## Next step

Run `pip install mlflow` and `mlflow server --port 5000`, add `mlflow.openai.autolog()` or `@mlflow.trace` to your code, and compare the trace view with Weave. The [LLM tracing guide](/llm-tracing) covers the setup.
