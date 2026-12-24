---
title: "Which Companies Make LLM Observability Tools? Vendors by Category"
description: "Nine LLM observability tools and the companies behind them, grouped into open-source projects, LLM-native platforms, and APM vendors. MLflow is listed first. Checked on 2026-12-22."
slug: llm-observability-vendors-by-category
tags:
  [
    LLM observability vendors,
    companies that make LLM observability tools,
    LLM observability tools,
    LLM observability companies,
    AI observability vendors,
    open source LLM observability,
    MLflow,
    Langfuse,
    Arize Phoenix,
    LangSmith,
    Braintrust,
    Datadog,
    Grafana,
    New Relic,
    Dynatrace,
  ]
date: 2026-12-25
---

I picked nine LLM observability tools. The companies that make them fall into three groups. Open-source projects and their sponsors: MLflow, Langfuse (owned by ClickHouse), and Arize Phoenix (Arize AI). LLM-native platforms: LangSmith (LangChain) and Braintrust. Established APM vendors that added LLM views: Datadog, Grafana Labs, New Relic, and Dynatrace. Pick a group first, then a tool.

I work on MLflow at Databricks. Databricks also sells a managed MLflow service and is the copyright holder named in MLflow's license file. I wrote this page because the question "who makes these?" gets answered with one flat list, and a flat list hides the thing that matters: who owns the product decides how you can host it, how it is licensed, and where your telemetry ends up. MLflow is listed first because I maintain it. The order is not a ranking, and within each group the tools get the same criteria and the same depth. I chose one product per vendor to show each group, not a complete market list, so others are left out. All sources were checked on 2026-12-22. I did not run benchmarks or compare prices.

For a feature-level comparison of tracing tools, see [the best open-source LLM tracing tools](/articles/best-open-source-llm-tracing-tools-2026) and [the top LLM observability tools](/articles/top-llm-observability-tools-in-2026-a-pro-guide). For the MLflow view of this topic, see [LLM observability with MLflow](/llm-observability).

## TL;DR

Choose the group that matches your constraint, then compare tools inside it.

- **Open-source projects:** MLflow (Apache-2.0, backed by the Linux Foundation), Langfuse (MIT outside `ee/`, acquired by ClickHouse in January 2026), Arize Phoenix (Elastic License 2.0, made by Arize AI). Best when trace data must stay on your servers.
- **LLM-native platforms:** LangSmith (LangChain) and Braintrust. Best when you want a managed product built only for LLM and agent work.
- **APM vendors:** Datadog, Grafana Labs, New Relic, and Dynatrace. Best when your team already runs one of them for everything else.

## What counts as an LLM observability tool?

An LLM observability tool records what an LLM application did on each request: the model calls, tool calls, retrievals, latency, token use, and cost. Most also score output quality, either with an LLM judge or with user feedback. A plain logging library does not count, because it does not keep the step-by-step structure of an agent run.

This page lists a tool if its own public docs describe those functions for LLM or agent applications. I left out gateways, evaluation-only libraries, and ML experiment trackers unless they also trace LLM calls.

## Which companies make LLM observability tools, and how do the groups compare?

Each tool gets the same four checks:

- **Who makes it.** The project or company named in its docs or repository.
- **What it covers.** What the docs say it records for LLM and agent applications.
- **Hosting and license.** Can you run it yourself, and under what license?
- **Where it falls short.** A limit from the docs, or a feature I did not find.

"Not described" means I did not find it in the pages I read. It does not mean the feature is missing.

| Group               | Tool                                | Made by                                                              | License or model                       | Self-hosting                                                                      |
| ------------------- | ----------------------------------- | -------------------------------------------------------------------- | -------------------------------------- | --------------------------------------------------------------------------------- |
| Open-source project | MLflow                              | MLflow Project, a Series of LF Projects, LLC (copyright: Databricks) | Apache-2.0                             | Yes                                                                               |
| Open-source project | Langfuse                            | Langfuse team, now part of ClickHouse                                | MIT outside its `ee` directories       | Yes                                                                               |
| Open-source project | Arize Phoenix                       | Arize AI                                                             | Elastic License 2.0 (source-available) | Yes                                                                               |
| LLM-native platform | LangSmith                           | LangChain                                                            | MIT Python SDK; commercial platform    | Enterprise add-on                                                                 |
| LLM-native platform | Braintrust                          | Braintrust                                                           | Commercial platform                    | BYOC (Enterprise plan, new deployments AWS only) or legacy self-hosted data plane |
| APM vendor          | Datadog Agent Observability         | Datadog                                                              | Commercial                             | Not described                                                                     |
| APM vendor          | Grafana Cloud OpenLIT Observability | Grafana Labs                                                         | Hosted (Grafana Cloud docs)            | Not verified (docs sit under Grafana Cloud)                                       |
| APM vendor          | New Relic AI monitoring             | New Relic                                                            | Commercial                             | Not described                                                                     |
| APM vendor          | Dynatrace AI Observability          | Dynatrace                                                            | Commercial                             | Not described                                                                     |

## Group 1: Which open-source projects provide LLM observability?

Three projects provide LLM observability that you can run on your own servers: MLflow, Langfuse, and Arize Phoenix. They differ in who governs them: MLflow is hosted by the Linux Foundation (its license file names Databricks as copyright holder), Langfuse belongs to ClickHouse, and Phoenix belongs to Arize AI. All three publish their source and document self-hosting. They differ in license, which matters for legal review.

### 1. Who makes MLflow, and what does it cover for LLM observability?

**MLflow is an Apache-2.0 open-source project, backed by the Linux Foundation, that traces LLM and agent applications, scores live traces with LLM judges, and runs on your own infrastructure. It also covers experiment tracking and evaluation in the same server.**

- **Who makes it.** The [MLflow homepage](https://mlflow.org/) says it is "Backed by Linux Foundation," and its footer reads "MLflow Project, a Series of LF Projects, LLC."
- **What it covers.** The [tracing docs](https://mlflow.org/docs/latest/genai/tracing/) say tracing "captures key metrics like latency and token usage at each step." [Automatic evaluation](https://mlflow.org/docs/latest/genai/eval-monitor/automatic-evaluations/) runs LLM judges on traces as they are logged, asynchronously, on a share of traces you choose. It needs an MLflow server, tracing enabled, and an AI Gateway endpoint for judge execution.
- **Hosting and license.** The tracing docs say "your trace data is hosted on your own infrastructure." The [repository](https://github.com/mlflow/mlflow) license is Apache-2.0. The latest release I saw on GitHub was v3.19.0, published 2026-12-21. Hosted MLflow services exist, but this entry describes the open-source project only.
- **Where it falls short.** Judges depend on a gateway endpoint, so you run that component too. Self-hosting means you own upgrades, storage, and access control.

**Best for:** teams that want LLM traces and quality scoring in one self-hosted server, next to experiment tracking. See the [LLM tracing guide](/llm-tracing).

### 2. Who makes Langfuse, and what does it cover for LLM observability?

**Langfuse is an LLM engineering platform that ClickHouse acquired in January 2026. Its repository is MIT licensed outside the `ee/` directories, and the Langfuse team says it stays open source and self-hostable. It covers traces, evaluation, and metrics dashboards.**

- **Who makes it.** The [Langfuse announcement](https://langfuse.com/blog/joining-clickhouse) and [ClickHouse's own post](https://clickhouse.com/blog/clickhouse-acquires-langfuse-open-source-llm-observability), dated 2026-01-16, say "ClickHouse has acquired Langfuse" and that the Langfuse team is joining ClickHouse to keep building it.
- **What it covers.** The [metrics docs](https://langfuse.com/docs/metrics/overview) say cost and latency are measured and broken down by user, session, and other dimensions. The [OpenTelemetry integration](https://langfuse.com/integrations/native/opentelemetry) accepts OTLP over HTTP. The docs say gRPC is not supported yet.
- **Hosting and license.** The [LICENSE file](https://github.com/langfuse/langfuse/blob/main/LICENSE) says content outside the `ee/` directories is MIT licensed. The announcement says "Langfuse stays open source and self-hostable" and "There are no planned changes to licensing."
- **Where it falls short.** Check which `ee/` features you need before you assume the whole product is permissive. It focuses on LLM tracing and evaluation, so classical ML experiment tracking needs another tool.

**Best for:** teams that want a dedicated LLM product they can self-host, with an MIT core, and that can check the `ee/` features they need.

### 3. Who makes Arize Phoenix, and what does it cover for LLM observability?

**Arize Phoenix is an open-source platform to trace, evaluate, and improve AI agents, built and backed by Arize AI. It accepts traces over OpenTelemetry and uses the OpenInference instrumentors. Its license is the Elastic License 2.0, which is source-available.**

- **Who makes it.** The [Phoenix docs](https://arize.com/docs/phoenix) say it is "built and backed by Arize AI." Arize AX is the managed option, and it reads the same OpenTelemetry and OpenInference data.
- **What it covers.** The docs say "Phoenix accepts traces over OpenTelemetry." Project evaluators "score new spans, traces, or sessions as they arrive," and Phoenix adds up token cost per trace, session, and project.
- **Hosting and license.** The docs say "every feature is free to self-host." The [LICENSE file](https://github.com/Arize-ai/phoenix/blob/main/LICENSE) is the Elastic License 2.0, which does not allow offering Phoenix to other companies as a hosted service. Treat it as source-available in a license review.
- **Where it falls short.** The license is the main constraint.

**Best for:** teams that want to start on a laptop and score live spans, and that can accept a source-available license.

## Group 2: Which LLM-native platforms provide LLM observability?

Two commercial platforms in this guide were built for LLM and agent work first: LangSmith from LangChain and Braintrust. Both are managed products, and both describe a way to keep data in your own environment. Neither is an open-source project in the sense of the first group.

### 4. Who makes LangSmith, and what does it cover for LLM observability?

**LangSmith is the LLM observability and evaluation platform from LangChain. Its docs describe full visibility from individual traces to production-wide performance metrics, prebuilt dashboards, and online evaluators. Self-hosting is an Enterprise add-on.**

- **Who makes it.** The [LangSmith docs](https://docs.langchain.com/langsmith/observability) live on LangChain's documentation site, and the SDKs are in the [langchain-ai GitHub organization](https://github.com/langchain-ai/langsmith-sdk).
- **What it covers.** The docs say LangSmith "works with many frameworks and providers," so it is not tied to the LangChain framework. The [dashboards docs](https://docs.langchain.com/langsmith/dashboards) describe trace count, latency, error rates, and token and cost views. The [online evaluations docs](https://docs.langchain.com/langsmith/online-evaluations-llm-as-judge) describe LLM-as-a-judge evaluators on production traces with a sampling rate you set. The [OpenTelemetry guide](https://docs.langchain.com/langsmith/trace-with-opentelemetry) says LangSmith supports OpenTelemetry-based tracing from any OpenTelemetry-compatible agent.
- **Hosting and license.** The [self-hosted docs](https://docs.langchain.com/langsmith/self-hosted) say "Self-hosted LangSmith is an add-on to the Enterprise plan." The Python SDK repository is MIT licensed. I found no open-source license for the platform itself in its docs.
- **Where it falls short.** If data residency or a permissive license is a hard requirement, the path runs through an Enterprise contract.

**Best for:** teams that want a managed service with dashboards and online evaluators, and can take an Enterprise contract for self-hosting.

### 5. Who makes Braintrust, and what does it cover for LLM observability?

**Braintrust describes itself as "the observability agent, built on Brainstore, the observability database." Its docs cover recording traces with cost and latency, building evals from real requests, and scoring new traces. Its docs describe keeping data in your own cloud through BYOC, which is on the Enterprise plan.**

- **Who makes it.** Braintrust is the company behind the product. Its [docs](https://docs.braintrust.dev/) name the product and its database, Brainstore.
- **What it covers.** The docs say you can "Capture traces" that record "requests, model and tool calls, outputs, cost, and latency," "Build evals" by turning failures and successful requests into a dataset, and "Monitor results" by scoring new traces and tracking quality, cost, and latency. Its [OpenTelemetry docs](https://docs.braintrust.dev/integrations/sdk-integrations/opentelemetry/send-traces-and-logs) say it accepts traces and logs over OTLP.
- **Hosting and license.** The [self-hosting docs](https://docs.braintrust.dev/admin/self-hosting) describe a "legacy" self-hosted data plane and say new organizations that want to keep data in their own cloud should use Bring your own cloud (BYOC). In the legacy self-hosted model, your team operates the data plane that stores traces and logs, and Braintrust hosts the control plane. The [BYOC docs](https://docs.braintrust.dev/admin/deployment/byoc) say Braintrust operates the data plane in a cloud environment you own, BYOC "is only available on the Enterprise plan," and new BYOC deployments are available only on AWS. I did not find an open-source license for the platform.
- **Where it falls short.** Keeping data in your own cloud requires an Enterprise contract, and new BYOC deployments are AWS only, so check Braintrust's pricing and regions against your own needs.

**Best for:** teams that want a managed LLM platform and will check the BYOC option for data residency.

## Group 3: Which APM vendors provide LLM observability?

Four established observability companies added LLM and agent views to products you may already pay for: Datadog, Grafana Labs, New Relic, and Dynatrace. Their advantage is correlation. LLM traces sit next to application, infrastructure, and log data. Their limit is that each is tied to that vendor's platform.

### 6. Who makes Datadog's LLM observability, and what does it cover?

**Datadog's LLM observability product, which its docs now title Agent Observability, is a commercial offering that lets you monitor, troubleshoot, and evaluate LLM-powered applications. It tracks cost, latency, and usage with prebuilt dashboards, next to Datadog's APM, logs, and infrastructure products.**

- **Who makes it.** Datadog. The [product docs](https://docs.datadoghq.com/llm_observability/) are titled "Agent Observability," and other Datadog pages still say "LLM Observability."
- **What it covers.** The docs list following each request through every step, tracking cost, latency, and usage with prebuilt dashboards, grouping production prompts by topic, and scanning for sensitive data and prompt injection attempts.
- **OpenTelemetry.** The [OpenTelemetry instrumentation page](https://docs.datadoghq.com/llm_observability/instrument/otel_instrumentation/) describes sending OpenTelemetry GenAI traces to Agent Observability.
- **Hosting and license.** It is commercial. The docs I read do not describe self-hosting.
- **Where it falls short.** Check Datadog's pricing against your own volume, and check the docs for the Datadog site you use, because the OpenTelemetry page shows a notice that the product is not supported on Datadog's US government sites.

**Best for:** teams already on Datadog who want LLM data in the same place as their other telemetry.

### 7. Who makes Grafana's AI observability, and what does it cover?

**Grafana Cloud OpenLIT Observability is a Grafana Labs offering in the Grafana Cloud docs, described as OpenTelemetry-native observability with distributed tracing across the AI stack. It monitors LLMs, vector databases, GPUs, and MCP servers, and I did not verify a self-hosted path.**

- **Who makes it.** Grafana Labs, the company behind Grafana. The [AI Observability docs](https://grafana.com/docs/grafana-cloud/observe-and-act/monitor-applications/ai-observability/) sit in the Grafana Cloud documentation.
- **What it covers.** The docs list GenAI performance, cost, and token usage, output quality and safety evaluations, AI agent invocations, costs, and logs, plus vector database, MCP, and GPU views.
- **Setup.** The docs describe installing the OpenLIT integration and configuring OpenTelemetry. OpenLIT is an Apache-2.0 SDK, per its [repository](https://github.com/openlit/openlit).
- **Hosting and license.** It is a hosted service on Grafana Cloud. I did not verify a self-hosted path for this product.
- **Where it falls short.** I did not verify a self-hosted path, so teams whose traces must stay in their own network should confirm one.

**Best for:** teams already on Grafana Cloud that want cost and latency dashboards for LLM calls.

### 8. Who makes New Relic's AI monitoring, and what does it cover?

**New Relic AI monitoring is application performance monitoring for AI from New Relic. Its docs describe end-to-end visibility into the performance, cost, and quality of supported models, with token details and trace-level views of model responses.**

- **Who makes it.** New Relic. The [AI monitoring docs](https://docs.newrelic.com/docs/ai-monitoring/intro-to-ai-monitoring/) call it "our solution for application monitoring (APM) for AI."
- **What it covers.** The docs say it gives "end-to-end visibility into performance, cost, and quality of supported models." It parses completion, prompt, and response tokens, flags errors in prompt and response interactions, and shows trace-level details of a model's response.
- **Compatibility.** The [compatibility page](https://docs.newrelic.com/docs/ai-monitoring/compatibility-requirements-ai-monitoring/) lists agents for Go, Java, .NET, Node.js, Python, and Ruby, and libraries including OpenAI, AWS Bedrock, Anthropic, LangChain and LangGraph, and CrewAI. Support varies by language and library, so check the table.
- **Hosting and license.** It is commercial. The docs I read do not describe self-hosting.
- **OpenTelemetry.** New Relic documents a general [OTLP endpoint](https://docs.newrelic.com/docs/opentelemetry/best-practices/opentelemetry-otlp/). The AI monitoring pages I read describe agent-based capture, so I did not confirm that OpenTelemetry LLM traces get the AI monitoring views.
- **Where it falls short.** Confirm your ingestion path in the compatibility docs, because support varies by language and library.

**Best for:** teams already on New Relic APM that want AI calls shown with the rest of the application.

### 9. Who makes Dynatrace's AI observability, and what does it cover?

**Dynatrace AI Observability is a commercial product from Dynatrace that gives one operational view of AI-powered applications by combining metrics, logs, traces, and root cause information. It covers LLMs and agents, including token usage, cost, and latency.**

- **Who makes it.** Dynatrace. The [AI observability docs](https://docs.dynatrace.com/latest/observe/ai-observability-for-generative-ai) describe it as collecting, analyzing, and correlating telemetry across your tech stack.
- **What it covers.** The docs cover agent execution paths, tool invocations, and inter-agent communication. They define cost as token usage, service fees, or overall resource consumption, and latency as the time models or services take to return results.
- **Frameworks and providers.** The docs name the OpenAI Agent SDK, LangChain and LangGraph agents, CrewAI, MCP tools, and Google ADK, and providers including OpenAI, Anthropic, Gemini, Amazon Bedrock, Azure AI Foundry, and Vertex AI.
- **OpenTelemetry.** For OpenTelemetry-based ingestion, the docs recommend OpenInference, and they also support direct instrumentation with the OpenTelemetry GenAI semantic conventions. They say OpenLLMetry reaches end of support on 2027-01-31, so check your instrumentation if you use it.
- **Hosting and license.** It is commercial. The docs I read do not describe self-hosting.
- **Where it falls short.** It is a commercial platform, so it makes the most sense if Dynatrace already runs your monitoring. For evaluations, the docs point to Arize AX (from Arize AI, which also makes Phoenix above) for LLM-as-a-judge and code evaluators, and say the built-in `dt-evals` and Evaluations tab are being retired, so confirm your evaluation path if you need LLM judges.

**Best for:** teams already on Dynatrace that want agent and LLM telemetry correlated with the rest of their stack.

## How do you choose between the three groups?

Start with the constraint you cannot change, then compare inside the group that fits.

- **Trace data must stay on your servers, and the license must be permissive.** Use the first group. MLflow (Apache-2.0) and Langfuse (MIT core) fit. Phoenix is self-hostable but source-available.
- **You want a managed product built only for LLM work.** Use the second group. Compare LangSmith and Braintrust on how each handles data in your own environment.
- **You already pay for an APM vendor.** Try that vendor's LLM view first, because LLM data then sits beside your existing alerts and on-call setup. Grafana Cloud OpenLIT Observability is documented under Grafana Cloud.
- **You also track ML experiments.** MLflow keeps agent traces beside the experiments and models they relate to, in one server.

This is editorial analysis based on public documentation. Your choice depends on your license policy, your existing contracts, and who will operate the system.

## How do you try one in four steps?

The steps work with any tool above. MLflow, Langfuse, Phoenix, LangSmith, Braintrust, Datadog, Grafana, and Dynatrace document OpenTelemetry paths, and New Relic documents a general OTLP endpoint, so one set of traces can often go to more than one backend.

1. **Trace one real workflow.** Add the auto-tracing integration for your framework. Result: each model and tool call records latency and token use.
2. **Check who can read the data.** Decide whether traces contain customer prompts, then check the tool's hosting options against that. Result: a yes or no on self-hosting before you invest further.
3. **Score a small sample of live traffic.** Turn on a judge at a low sample rate. [MLflow automatic evaluation](https://mlflow.org/docs/latest/genai/eval-monitor/automatic-evaluations/), [LangSmith online evaluations](https://docs.langchain.com/langsmith/online-evaluations-llm-as-judge), and Phoenix project evaluators all describe this. Result: quality scores without blocking the app.
4. **Compare two tools on the same traces.** Send the same OpenTelemetry traces to two backends where both accept them. Result: a side-by-side view on your own data.

## Frequently asked questions

**Which companies make LLM observability tools?**
Open-source projects include MLflow, Langfuse (ClickHouse), and Arize Phoenix (Arize AI). LLM-native platforms include LangSmith (LangChain) and Braintrust. APM vendors with LLM products include Datadog, Grafana Labs, New Relic, and Dynatrace.

**Who owns Langfuse?**
ClickHouse acquired Langfuse, announced on 2026-01-16. The announcement says Langfuse stays open source and self-hostable, with no planned licensing changes.

**Which LLM observability tools are open source?**
MLflow is Apache-2.0, and Langfuse is MIT outside its `ee/` directories. Arize Phoenix uses the Elastic License 2.0, which is source-available, not OSI-approved open source.

**Can an APM vendor replace a dedicated LLM tool?**
Datadog, Grafana Labs, New Relic, and Dynatrace each document LLM or agent views. Whether they replace a dedicated tool depends on the evaluation and hosting features you need, so test with your own traces.

**Which of these can I self-host?**
MLflow, Langfuse, and Phoenix document self-hosting. LangSmith offers it as an Enterprise add-on, and Braintrust documents a bring-your-own-cloud option (Enterprise plan) and a legacy self-hosted data plane. I did not verify a self-hosted path for Grafana's product, and the Datadog, New Relic, and Dynatrace docs I read do not describe self-hosting.

## What does this page not cover?

This page uses public documentation, announcements, and license files as of 2026-12-22. It does not benchmark speed, accuracy, or judge quality, and it does not compare prices. It leaves out other vendors, including hosted MLflow services and cloud-provider monitoring tools. "Not described" means I did not find a feature in the cited pages, so confirm it with the vendor before you decide.

## Conclusion

Pick a group before you pick a tool. If your traces must stay on your own servers, try MLflow, Langfuse, or Phoenix. If you already run an APM vendor, try its LLM view first. Then send one real workflow through your choice and turn on a judge for a small share of live traffic. If you want to try MLflow, see [LLM tracing with MLflow](/llm-tracing) and [AI monitoring with MLflow](/ai-monitoring).
