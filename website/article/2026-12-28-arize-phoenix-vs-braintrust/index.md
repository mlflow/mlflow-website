---
title: "Arize Phoenix vs Braintrust (and MLflow): LLM Evaluation and Tracing Compared"
description: "Arize Phoenix and Braintrust compared for LLM evaluation and tracing: licenses, self-hosting, pricing, retention, OpenTelemetry, and where MLflow fits as an Apache-2.0 option."
slug: arize-phoenix-vs-braintrust
tags:
  [
    Arize Phoenix vs Braintrust,
    LLM evaluation platforms,
    LLM tracing,
    self-hosted LLM observability,
    OpenTelemetry LLM tracing,
    agent evaluation,
  ]
date: 2026-12-28
---

Pick Arize Phoenix if you want to run evaluations and tracing on your own machine or servers for free. Pick Braintrust if you want a managed platform where scores, experiments, and human review are the core workflow, and you are happy for the vendor to host it. If you need self-hosting under an OSI-approved license, MLflow (Apache-2.0) is the third option.

Phoenix and Braintrust both cover datasets, experiments, LLM-as-a-judge scoring, and a playground for prompts. One runs on your laptop in a minute and the other runs in Braintrust's cloud, and that shapes everything from cost to retention. This page compares them using each vendor's repository, docs, and pricing page, checked on 2026-12-28.

Disclosure: this page was written by MLflow maintainers, and MLflow is the third tool in this comparison. We kept the criteria the same for every tool and say where MLflow falls short.

## TL;DR

- **Arize Phoenix:** source-available under the Elastic License 2.0, free to self-host with no feature gates. Arize AX is the managed product.
- **Braintrust:** a managed platform with Apache-2.0 SDKs, billed on processed data and scores with unlimited users. Retention is 14 or 30 days on the self-serve plans.
- **MLflow:** Apache-2.0, self-hosted, with built-in LLM judges, tracing, and the model lifecycle in one server.
- All three accept OpenTelemetry traces.

## How do Arize Phoenix and Braintrust compare?

|                         | Arize Phoenix                                              | Braintrust                                                      | MLflow                                                         |
| ----------------------- | ---------------------------------------------------------- | --------------------------------------------------------------- | -------------------------------------------------------------- |
| License                 | Elastic License 2.0 (source-available)                     | Proprietary platform; SDKs Apache-2.0                           | Apache-2.0                                                     |
| Self-hosting            | Free, no feature gates                                     | Enterprise: on-prem or hosted; docs compare SaaS and BYOC       | Free: `mlflow server` plus a SQL database and artifact storage |
| Managed free tier       | Arize AX Free: 25k spans a month, 1 GB, 15 days            | Starter: $0, 1 GB processed data, 10k scores, 14 days           | No managed tier from the project                               |
| First paid managed tier | Arize AX Pro: $50 a month, 50k spans, 10 GB, 30 days       | Pro: $249 a month, 5 GB, 50k scores, 30 days                    | Not applicable                                                 |
| Users                   | Unlimited on all AX plans                                  | Unlimited on Starter and Pro                                    | No seats                                                       |
| OpenTelemetry ingest    | OTLP over HTTP at `/v1/traces` and gRPC                    | OTLP at `https://api.braintrust.dev/otel/v1/traces`             | OTLP at `/v1/traces` (3.6.0 and later)                         |
| Evaluation              | Evaluators, datasets, experiments, playground, annotations | Scorers (rules, models, human review), experiments, playgrounds | Built-in LLM judges, custom scorers, datasets, human feedback  |

Prices are list prices on each vendor's pricing page on 2026-12-28. Arize meters spans and ingestion, and Braintrust meters processed data and scores, so price your own volume on each.

## 1. Arize Phoenix: best for free, local evaluation and tracing

Phoenix's [README](https://github.com/Arize-ai/phoenix) says it is "built on OpenTelemetry and is vendor, language, and framework agnostic." Its [evaluation docs](https://arize.com/docs/phoenix/evaluation/llm-evals) cover evaluators that run on playground experiments against a dataset, and SDK evaluators that run "in scripts, notebooks, and CI."

**Getting started:** `pip install arize-phoenix` and `phoenix serve` start a UI on port 6006 and an OTLP endpoint at `http://localhost:6006/v1/traces` ([terminal docs](https://arize.com/docs/phoenix/self-hosting/deployment-options/terminal)). SQLite is the default store, and PostgreSQL 14 or later is supported.

**License:** Phoenix "is licensed under the terms of the Elastic License 2.0 (ELv2)," and Arize's [license page](https://arize.com/docs/phoenix/self-hosting/license) says self-hosting "is free and fully permitted. There are no feature gates." ELv2 forbids offering Phoenix to others as a managed service.

**Where it falls short:** ELv2 is not OSI-approved. Running Phoenix for a whole company means you operate the server and its database.

**Best for:** teams that want evals in notebooks and CI with no vendor account. See our [Arize Phoenix alternative](/arize-phoenix-alternative) page for more.

## 2. Braintrust: best for a hosted eval workflow at team scale

Braintrust's [llms.txt](https://www.braintrust.dev/llms.txt) describes a loop of "production traces, human feedback, test datasets, experiments, quality scores, prompt iteration, model routing, and deployment controls," and defines a scorer as "a rule, model, or human review step that judges whether an output is good."

**Pricing:** The [pricing page](https://www.braintrust.dev/pricing) lists Starter at $0 with 1 GB of processed data, 10k scores, and 14-day retention. Pro is $249 a month with 5 GB, 50k scores, and 30-day retention, extendable at $0.50 per GB a month. Users are unlimited on both.

**Deployment:** Enterprise offers "on-prem or hosted deployment," and the docs list a [deployment options](https://docs.braintrust.dev/admin/deployment) page comparing SaaS and BYOC. The [JavaScript](https://github.com/braintrustdata/braintrust-sdk-javascript) and [Python](https://github.com/braintrustdata/braintrust-sdk-python) SDKs are Apache-2.0.

**Where it falls short:** Short retention on the self-serve plans, scores are metered, and you cannot run the platform yourself below Enterprise.

**Best for:** teams that want a polished hosted eval workflow for many collaborators. See our [Braintrust alternative](/braintrust-alternative) page for more.

## 3. MLflow: Apache-2.0 evaluation you run yourself

MLflow is an Apache-2.0 platform for agents, LLMs, and ML models, hosted by the Linux Foundation. Its [evaluation docs](https://mlflow.org/docs/latest/genai/eval-monitor/) describe built-in LLM-as-a-judge scorers, custom judges, [evaluation datasets](https://mlflow.org/docs/latest/genai/datasets/), and human feedback. Tracing is [compatible with OpenTelemetry](https://mlflow.org/docs/latest/genai/tracing/).

```python
import mlflow

mlflow.set_tracking_uri("http://localhost:5000")  # started with `mlflow server --port 5000`
mlflow.set_experiment("phoenix-vs-braintrust-trial")
mlflow.openai.autolog()
```

**Where it falls short:** You operate the server. Hosted eval products can be faster to roll out to non-engineers.

**Best for:** teams that want evals and traces on their own infrastructure under an OSI-approved license, next to experiment tracking.

## Which one fits your team?

- **A researcher iterating on prompts in a notebook.** Phoenix or MLflow, both free and local.
- **A product team where PMs and domain experts review outputs.** Braintrust's hosted human review and unlimited users fit well. Budget for scores and check retention.
- **A team that must keep data in-house with an OSI license.** MLflow. Phoenix self-hosts but is ELv2, and Braintrust needs Enterprise.

## Which one should you pick?

- **Free, self-hosted evals and tracing, and ELv2 is acceptable:** Arize Phoenix.
- **Hosted, score-centered workflow for a large team:** Braintrust.
- **Self-hosted with Apache-2.0, plus experiment tracking and a model registry:** MLflow.

## FAQ

### Is Arize Phoenix a free alternative to Braintrust?

For self-hosting, yes. Phoenix is free to self-host with no feature gates, while Braintrust is a managed platform with a free Starter plan of 1 GB and 10k scores. Phoenix is ELv2, which is source-available rather than OSI-approved.

### Which is better for LLM evaluation, Phoenix or Braintrust?

Both cover datasets, experiments, LLM-as-a-judge scoring, and a prompt playground. Phoenix runs locally and in CI for free, while Braintrust is hosted and built around scores and human review for teams. MLflow offers built-in judges in an Apache-2.0 server.

### Can I self-host Braintrust?

Not on Starter or Pro. Braintrust lists on-prem or hosted deployment on Enterprise and documents SaaS and BYOC options.

### Do Phoenix and Braintrust support OpenTelemetry?

Yes. Phoenix accepts OTLP over HTTP at `/v1/traces` and over gRPC, and Braintrust's SDK sends OTLP traces to `https://api.braintrust.dev/otel/v1/traces`. MLflow also accepts OTLP traces.

### How do the managed prices compare?

Arize AX Pro is $50 a month with 50k spans and 30-day retention. Braintrust Pro is $249 a month with 5 GB of processed data, 50k scores, and 30-day retention. Both have unlimited users, as listed on 2026-12-28.

## Next step

To try MLflow, run `pip install mlflow` and `mlflow server --port 5000`, add autologging for your framework, and score a set of traces with a built-in judge. The [LLM evaluation guide](/llm-evaluation) shows how.
