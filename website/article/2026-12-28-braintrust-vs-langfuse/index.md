---
title: "Braintrust vs Langfuse (and MLflow): Hosted Evals or Open-Source Tracing?"
description: "Braintrust and Langfuse compared for LLM evaluation and observability: licenses, self-hosting, retention, pricing models, OpenTelemetry, and where MLflow fits as an Apache-2.0 option."
slug: braintrust-vs-langfuse
tags:
  [
    Braintrust vs Langfuse,
    LLM evaluation platforms,
    open source LLM observability,
    self-hosted LLM observability,
    LLM tracing,
    OpenTelemetry LLM tracing,
  ]
date: 2026-12-28
---

Pick Braintrust if you want a hosted product built around scoring and experiments, and you are fine with a vendor running the platform. Pick Langfuse if you want to self-host for free under an MIT core license, or keep traces for longer than 30 days on a self-serve plan. If you want an Apache-2.0 server that also tracks experiments and models, MLflow is the third option.

Both tools trace LLM apps, run LLM-as-a-judge evaluations, manage prompts, and route traces to human reviewers. The deeper split is ownership: Langfuse's core is open source and you can run it yourself, while Braintrust is a managed platform with open-source SDKs. This page compares the two using each vendor's pricing page, docs, and repositories, checked on 2026-12-28.

Disclosure: this page was written by MLflow maintainers, and MLflow is the third tool in this comparison. We kept the criteria the same for every tool and say where MLflow falls short.

## TL;DR

- **Braintrust:** managed, billed on processed data and scores with unlimited users, and keeps 14 days (Starter) or 30 days (Pro) of data. In-your-cloud deployment is an Enterprise option.
- **Langfuse:** MIT licensed except for its `ee` folders, free to self-host, and keeps 30 days, 90 days, or 3 years of data on its cloud plans. ClickHouse acquired Langfuse in January 2026.
- **MLflow:** Apache-2.0 and self-hosted, with tracing, evaluation, a prompt registry, and the classic ML lifecycle in one server.
- All three take OpenTelemetry traces.

## How do Braintrust and Langfuse compare?

|                        | Braintrust                                                         | Langfuse                                                          | MLflow                                                         |
| ---------------------- | ------------------------------------------------------------------ | ----------------------------------------------------------------- | -------------------------------------------------------------- |
| License                | Proprietary platform; SDKs Apache-2.0                              | MIT, except `ee` folders                                          | Apache-2.0                                                     |
| Self-hosting           | Enterprise: on-prem or hosted; docs compare SaaS and BYOC          | Free: Docker Compose, or Helm on Kubernetes, AWS, Azure, GCP      | Free: `mlflow server` plus a SQL database and artifact storage |
| Free tier              | Starter: $0, 1 GB processed data, 10k scores, 14 days              | Hobby: $0, 50k units, 30 days, 2 users                            | Free to self-host                                              |
| First paid tier        | Pro: $249 a month, 5 GB, 50k scores, 30 days                       | Core: $29 a month, 100k units, 90 days, unlimited users           | Not applicable                                                 |
| Next tier              | Enterprise: custom                                                 | Pro: $199 a month, 3 years of data access                         | Not applicable                                                 |
| What the bill grows by | Processed GB and scores                                            | Units (traces, observations, scores)                              | Your own infrastructure                                        |
| OpenTelemetry ingest   | OTLP at `https://api.braintrust.dev/otel/v1/traces`                | OTLP over HTTP at `/api/public/otel`                              | OTLP at `/v1/traces` (3.6.0 and later)                         |
| Evaluation             | Scorers (rules, models, or human review), experiments, playgrounds | LLM-as-judge evaluators, datasets, experiments, annotation queues | Built-in LLM judges, custom scorers, datasets, human feedback  |

Prices are list prices on each vendor's pricing page on 2026-12-28. Processed GB, scores, and Langfuse units are different measures, so price your own volume on each.

## 1. Braintrust: best for a hosted, score-centered workflow

Braintrust organizes its product around a loop of traces, datasets, experiments, scores, and prompt iteration. Its [llms.txt](https://www.braintrust.dev/llms.txt) defines a scorer as "a rule, model, or human review step that judges whether an output is good," and lists human review, playgrounds for comparing prompts and models side by side, and prompt deployment.

**Pricing:** The [pricing page](https://www.braintrust.dev/pricing) lists Starter at $0 with 1 GB of processed data, 10k scores, and 14-day retention, and Pro at $249 a month with 5 GB, 50k scores, and 30-day retention. Pro retention extends at $0.50 per GB a month. Both plans have unlimited users.

**Deployment and license:** Enterprise adds "on-prem or hosted deployment," and the docs list a [deployment options](https://docs.braintrust.dev/admin/deployment) page that compares SaaS and BYOC. The [JavaScript](https://github.com/braintrustdata/braintrust-sdk-javascript) and [Python](https://github.com/braintrustdata/braintrust-sdk-python) SDKs are Apache-2.0. We found no open-source license for the platform.

**Where it falls short:** The self-serve plans keep data for 14 or 30 days. Running it in your own cloud needs an Enterprise contract.

**Best for:** teams where evaluation is the main job and many people need access without seat fees. See also our [Braintrust alternative](/braintrust-alternative) page.

## 2. Langfuse: best for open-source tracing you can run yourself

Langfuse's [repository](https://github.com/langfuse/langfuse) is "MIT licensed, except for the `ee` folders." In January 2026 [Langfuse joined ClickHouse](https://langfuse.com/blog/joining-clickhouse), and the post says Langfuse "stays open source and self-hostable."

**Self-hosting:** The [self-hosting docs](https://langfuse.com/self-hosting) cover Docker Compose for local and single-VM use, and Helm, AWS, Azure, or GCP for production. Production needs PostgreSQL, ClickHouse, Redis or Valkey, and S3-compatible blob storage.

**Evaluation:** The [pricing feature table](https://langfuse.com/pricing) lists LLM-as-judge evaluators, datasets, experiments from the SDK or UI, human annotation queues, and prompt management with a playground.

**Pricing:** Hobby is free with 50k units and 30 days of data access, Core is $29 a month with 100k units and 90 days, and Pro is $199 a month with 3 years. Overage starts at $8 per 100k units.

**Where it falls short:** A production self-host means operating four services, ClickHouse included. Some features live in the `ee` folders under a separate license.

**Best for:** teams that want an open-source core, longer retention on cheaper plans, and the option to move from cloud to self-hosted. See also our [Langfuse alternative](/langfuse-alternative) page.

## 3. MLflow: Apache-2.0 evaluation and tracing in one server

MLflow is an Apache-2.0 platform for agents, LLMs, and ML models, hosted by the Linux Foundation. Its [evaluation docs](https://mlflow.org/docs/latest/genai/eval-monitor/) say "MLflow offers various built-in LLM-as-a-Judge scorers to help automate the process, as well as a flexible toolset to build your own LLM judges." Tracing is [compatible with OpenTelemetry](https://mlflow.org/docs/latest/genai/tracing/) for export and ingestion.

```python
import mlflow

mlflow.set_tracking_uri("http://localhost:5000")  # started with `mlflow server --port 5000`
mlflow.set_experiment("braintrust-vs-langfuse-trial")
mlflow.openai.autolog()
```

**Where it falls short:** You run the server, storage, and upgrades yourself. A focused eval product can be quicker to set up for a team that only does evals.

**Best for:** teams that want evaluation and tracing under an open-source license, next to experiment tracking and a model registry.

## Which one fits your team?

- **An eval-first team with a large group of reviewers.** Braintrust's unlimited users and score-based pricing fit this well. Check whether 30 days of retention on Pro is enough.
- **A team that must keep traces in its own network.** Langfuse and MLflow can be self-hosted today with no contract. Braintrust needs Enterprise.
- **A startup watching cost.** Langfuse Core is $29 a month with 90 days of data access, and Braintrust Starter is free with 1 GB and 14 days. Both have a free tier, so test with your own volume.

## Which one should you pick?

- **Hosted evaluation with scores at the center, and a vendor-run platform is fine:** Braintrust.
- **Open-source core, self-hosting, or longer retention on a small budget:** Langfuse.
- **Apache-2.0, plus experiment tracking and a model registry:** MLflow.

## FAQ

### Is Braintrust open source?

No. Braintrust's JavaScript and Python SDKs are Apache-2.0, but we found no open-source license for the platform. Langfuse (MIT core) and MLflow (Apache-2.0) are open-source options you can self-host.

### Can I self-host Braintrust like Langfuse?

Not on the self-serve plans. Braintrust lists on-prem or hosted deployment on Enterprise and documents SaaS and BYOC options. Langfuse can be self-hosted for free with Docker Compose or Helm.

### Which keeps traces longer, Braintrust or Langfuse?

On self-serve plans, Langfuse. Braintrust keeps data 14 days on Starter and 30 days on Pro, with paid extension. Langfuse keeps 30 days on Hobby, 90 days on Core, and 3 years on Pro.

### Do Braintrust and Langfuse support OpenTelemetry?

Yes. Braintrust's SDK sends OTLP traces to `https://api.braintrust.dev/otel/v1/traces`, and Langfuse accepts OTLP over HTTP at `/api/public/otel`. MLflow also accepts OTLP traces.

### Which is better for LLM evaluation?

Both run LLM-as-a-judge evaluations, datasets, experiments, and human review. Braintrust makes scores its billing and workflow unit, while Langfuse pairs evals with self-hosting and longer retention. MLflow adds built-in judges inside an open-source server.

## Next step

To try MLflow, run `pip install mlflow` and `mlflow server --port 5000`, add `mlflow.openai.autolog()`, and score a few traces with a built-in judge. The [LLM evaluation guide](/llm-evaluation) walks through it.
