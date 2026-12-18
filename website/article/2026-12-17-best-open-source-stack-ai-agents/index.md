---
title: "Best Open-Source Stack for Evaluating and Monitoring AI Agents"
description: "Which open-source tools cover agent tracing, evaluation, and gateway routing? Five options compared on license, scope, and self-hosting, checked on 2026-12-15."
slug: best-open-source-stack-ai-agents
tags:
  [
    open source AI agent evaluation,
    AI agent monitoring,
    open source LLM observability,
    agent tracing tools,
    open source LLM gateway,
    OpenTelemetry AI agents,
    MLflow,
    Langfuse,
    Arize Phoenix,
    DeepEval,
    LiteLLM,
  ]
date: 2026-12-17
---

A complete open-source stack for AI agents has three layers: tracing to record each step, evaluation to score the results, and a gateway to route and meter model calls. MLflow covers all three in one Apache-2.0 project. Langfuse and Arize Phoenix cover tracing and evaluation, DeepEval is an evaluation library, and LiteLLM is a gateway. Choose by license, and by the layer you lack.

This page is for engineers who run agents in production and need to answer two questions: what did the agent do, and is it doing it well? It also helps teams that must keep trace data on their own infrastructure, or that must avoid licenses which limit hosting. It covers open-source tools only. Hosted-only products are out of scope. All sources were checked on 2026-12-15.

MLflow is a fit when one open-source project should cover traces, LLM judges, and gateway routing. Compared with running three separate projects, MLflow keeps all three on one server. The trade-off is that this server becomes a shared dependency for every layer, so plan its uptime before you depend on it.

## What does a monitoring stack for agents have to do?

An agent makes several model calls, tool calls, and retrievals for each user request. A final answer hides most of that work. When an answer is wrong, you need the intermediate steps to see where the agent failed.

Monitoring therefore needs three jobs done. Tracing records each step with its inputs, outputs, latency, and token use. Evaluation scores outputs or whole runs against criteria, either on a dataset before release or on live traffic after release. A gateway sits between your agent and the model providers, so it can log cost, route requests, and fail over when a provider is down.

Teams often start with one of these and skip the others. A tracing tool without evaluation shows you the failure but does not score it. An evaluation script without tracing cannot tell you which step caused the score to drop. A gateway without traces shows spend by model, but not by agent step.

## How do the layers fit together?

The three layers share one transport when you use OpenTelemetry. The agent sends traces to a tracing backend, and sends model calls through the gateway. Evaluators read traces from the backend, either as they arrive or in batch.

```text
Agent app ──► Gateway ──► Model providers
   │          (routing, cost, logs)
   │
   └─ OpenTelemetry traces ──► Tracing backend ──► Evaluators
                                                   (live sample or dataset run)
```

Not every tool covers every box. The table below shows what each tool covers, based on the vendor documentation and license files cited in each section.

## Which criteria should you use to compare these tools?

Each tool below gets the same five checks:

- **License.** Read the LICENSE file in the repository. Marketing pages do not always match it.
- **Layer coverage.** Does the tool trace, evaluate, or gateway model calls?
- **OpenTelemetry path.** Can it receive or export OTLP traces?
- **Self-hosting.** What does a self-hosted install need, and what does production need?
- **Paywalled parts.** Which features need a license key or a separate platform?

MLflow is listed first because the authors of this page maintain it. The order is not a ranking. Every tool gets the same criteria and the same depth.

| Tool          | License (from LICENSE file)            | Tracing                                                             | Evaluation                                                             | Gateway                                                | Self-hosting                                              |
| ------------- | -------------------------------------- | ------------------------------------------------------------------- | ---------------------------------------------------------------------- | ------------------------------------------------------ | --------------------------------------------------------- |
| MLflow        | Apache-2.0                             | OpenTelemetry-compatible, auto-tracing for several agent frameworks | Built-in and custom LLM judges, datasets, online judges on live traces | Provider endpoints, failover, budgets, usage logs      | Yes, trace data stays on your infrastructure              |
| Langfuse      | MIT outside `ee/` directories          | Accepts OTLP over HTTP                                              | LLM-as-a-judge on production traffic, datasets, experiments            | Not assessed on this page                              | Docker Compose for a single VM, Kubernetes for production |
| Arize Phoenix | Elastic License 2.0 (source-available) | Built on OpenTelemetry and OpenInference                            | Evaluators on new spans, experiments, tests in CI                      | Not assessed on this page                              | Container, SQLite or PostgreSQL                           |
| DeepEval      | Apache-2.0                             | Non-intrusive LLM tracing                                           | Pytest and Vitest plugins, agent trajectory metrics                    | Not in scope                                           | Library in your test runner                               |
| LiteLLM       | MIT outside `litellm/enterprise/`      | Logs and metrics to Langfuse, Datadog, OpenTelemetry, Prometheus    | Not assessed on this page                                              | Self-hosted OpenAI-compatible proxy with cost tracking | Self-hosted server                                        |

## What does MLflow cover, and where are its limits?

**MLflow** is an open-source platform for the ML and GenAI lifecycle. Its [homepage](https://mlflow.org/) describes experiment tracking, a model registry, and evaluation and monitoring for agents, LLMs, and ML models. Its [gateway docs](https://mlflow.org/docs/latest/genai/governance/ai-gateway/) cover routing and budgets.

- **License.** Apache-2.0, per the [MLflow repository](https://github.com/mlflow/mlflow).
- **Tracing.** The [tracing docs](https://mlflow.org/docs/latest/genai/tracing/) say MLflow is "fully OpenTelemetry-compatible" and "natively supports GenAI Semantic Conventions for export and ingestion." They name one-line auto-tracing for OpenAI, LangChain, DSPy, and Vercel AI, with LlamaIndex and Pydantic AI also listed as supported frameworks.
- **Evaluation.** The [evaluation docs](https://mlflow.org/docs/latest/genai/eval-monitor/) describe built-in LLM-as-a-judge scorers, a toolset for custom judges, and evaluation datasets with inputs and expectations.
- **Monitoring.** [Automatic evaluation](https://mlflow.org/docs/latest/genai/eval-monitor/automatic-evaluations/) runs judges on incoming traces asynchronously, so it does not block trace logging. You set a sample rate from 0 to 100 percent. It needs an MLflow server, tracing enabled, and an AI Gateway endpoint for LLM judge execution.
- **Gateway.** The [AI Gateway docs](https://mlflow.org/docs/latest/genai/governance/ai-gateway/) describe provider endpoints, traffic splitting for A/B tests, automatic failover chains, budget alerts and limits, and usage tracking for tokens and cost. The gateway code lives in the [Apache-2.0 repository](https://github.com/mlflow/mlflow/tree/master/mlflow/gateway). The gateway docs do not list tracing as a gateway feature. Tracing is a separate component.
- **Self-hosting.** The tracing docs say trace data is "hosted on your own infrastructure."
- **Trade-offs.** Online judges depend on the gateway, so you run both. The server is shared by all three layers, so an outage affects tracing, evaluation, and routing together.

If you already run MLflow for experiments, this is the lowest-friction path. You add tracing to your agent, then turn on a judge with a sample rate you can afford.

## What does Langfuse cover, and where are its limits?

**Langfuse** is an LLM engineering platform focused on traces and evaluation. It has a managed cloud and a self-hosted option.

- **License.** The [LICENSE file](https://github.com/langfuse/langfuse/blob/main/LICENSE) says content outside the `ee/` directories is MIT licensed. Code in those directories follows `ee/LICENSE`.
- **Tracing.** Langfuse [accepts OpenTelemetry traces](https://langfuse.com/integrations/native/opentelemetry) over OTLP at `/api/public/otel`, with HTTP/JSON and HTTP/protobuf. The docs say gRPC is not supported yet.
- **Evaluation.** The [evaluation overview](https://langfuse.com/docs/evaluation/overview) lists LLM-as-a-Judge, a path for evaluating production traffic, datasets built from production examples, and experiments that can run in CI/CD.
- **Gateway.** This page did not verify a gateway feature for Langfuse, so none is claimed here.
- **Self-hosting.** The [self-hosting page](https://langfuse.com/self-hosting) describes Docker Compose as suitable for a single VM, without high availability, scaling, or backups. For production it lists Kubernetes with Helm, plus AWS, Azure, and GCP guides. Render and Railway are community-supported.
- **Trade-offs.** The docs say some add-on features require a license key. The ones named are Organization Creators, the Instance Management API, and UI Customization. Check these before you plan around them.

## What does Arize Phoenix cover, and where are its limits?

**Arize Phoenix** is an observability and evaluation tool built on OpenTelemetry and the OpenInference instrumentation standard. Its license is the main question for most teams, so it comes first below.

- **License.** The [LICENSE file](https://github.com/Arize-ai/phoenix/blob/main/LICENSE) is the Elastic License 2.0 (ELv2). Phoenix's [documentation](https://arize.com/docs/phoenix) calls it "fully open source." The license file is the binding text. ELv2 limits providing the software to third parties as a hosted or managed service. It is source-available, not an OSI-approved open-source license. A team with an OSI-only policy should treat Phoenix as source-available.
- **Tracing.** The docs say Phoenix is built on OpenTelemetry and OpenInference, and that existing OpenTelemetry instrumentation can be kept.
- **Evaluation.** The docs say project evaluators "score new spans, traces, or sessions as they arrive." Experiments run an agent over a dataset and compare scores. Evaluations can also run as tests with pytest, Vitest, Jest, or Harbor, including in CI.
- **Gateway.** This page did not verify a gateway feature for Phoenix.
- **Self-hosting.** Phoenix runs as a container, stores data in SQLite or PostgreSQL, and can run on a laptop, in Docker, or on Kubernetes. The docs say every feature is free to self-host, and that Phoenix can run without internet access.
- **Trade-offs.** The license is the main constraint. Read the restriction against your use case before you build on it.

## What does DeepEval cover, and where are its limits?

**DeepEval** is an open-source evaluation framework. It is a library that runs inside your existing test runner.

- **License.** Apache-2.0, per the [DeepEval repository](https://github.com/confident-ai/deepeval).
- **Tracing.** The [getting-started guide](https://deepeval.com/docs/getting-started) says tracing is "non-intrusive" and "will not affect any part of your code." It instruments the agent so each step can be scored.
- **Evaluation.** The guide says DeepEval "plugs into Pytest" for Python and "plugs into Vitest" for TypeScript. It describes test cases, metrics, and a `deepeval test run` command. For agents, it covers whether the agent completed its task, scoring the complete trajectory, and component-level scoring of individual spans such as tool calls or retrievals.
- **Gateway.** Not in scope for DeepEval.
- **Self-hosting.** It is a library, so it runs wherever your tests run. The guide describes Confident AI as a separate, optional platform for viewing results and monitoring production traces.
- **Trade-offs.** Production monitoring in the docs points to the optional Confident AI platform, so plan for that path if you want dashboards without building them yourself.

## What does LiteLLM cover, and where are its limits?

**LiteLLM** is an open-source proxy that gives applications one endpoint for many model providers.

- **License.** The [LICENSE file](https://github.com/BerriAI/litellm/blob/main/LICENSE) says content outside the `litellm/enterprise/` directory is MIT licensed. The enterprise directory follows its own license.
- **Tracing.** The [proxy docs](https://docs.litellm.ai/docs/simple_proxy) say the gateway can send logs and metrics to Langfuse, Datadog, OpenTelemetry, and Prometheus. The page does not describe how these callbacks are configured, so check that setup in the docs before you rely on it.
- **Evaluation.** This page did not assess evaluation features for LiteLLM.
- **Gateway.** The docs describe a self-hosted server with one OpenAI-compatible endpoint for more than 100 providers. It adds virtual keys for access control, load balancing and fallbacks, guardrails, and an Admin UI. It records the cost of each request and shows spend by key, team, user, and tag.
- **Self-hosting.** The docs describe a self-hosted server. Any client that works with the OpenAI API can use it without code changes.
- **Trade-offs.** The docs group spend by key, team, user, and tag. Attributing cost to an agent step depends on the tags you set, and this page did not verify how that works with tracing.

## How does OpenTelemetry fit in?

OpenTelemetry is the transport layer, not a monitoring product. It defines how traces and attributes are sent. The GenAI conventions for model calls live in the [semantic conventions repository](https://github.com/open-telemetry/semantic-conventions), which is Apache-2.0 licensed. The [OpenTelemetry GenAI page](https://opentelemetry.io/docs/specs/semconv/gen-ai/) notes that these conventions moved to that repository.

Using OTLP keeps your options open. MLflow, Langfuse, and Phoenix each document an OpenTelemetry path, so you can change backends without rewriting instrumentation. The exception is transport: Langfuse does not accept gRPC yet, so check the transport your collector uses.

## How do you set up the stack step by step?

The steps below follow the order of the layers in the diagram. Each step names the feature it relies on, so you can check it in the docs linked above.

1. **Turn on tracing in the agent.** Add the auto-tracing integration for your framework. MLflow's docs show `mlflow.openai.autolog()` as the one-line example. Result: each model call and span is recorded with latency and token use.
2. **Route model calls through a gateway endpoint.** Point the agent at the MLflow AI Gateway or a LiteLLM proxy. Result: cost, failover, and request logs are kept in one place.
3. **Build a dataset from real agent runs.** Save representative runs as test cases. Langfuse documents datasets built from production examples, and MLflow stores evaluation datasets with inputs and expectations. Result: a fixed set you can rerun after each change.
4. **Run offline evaluations in CI.** Put DeepEval test cases under pytest, or run Phoenix evaluations as tests. Langfuse experiments can run in CI/CD. Result: a regression fails the build before release.
5. **Turn on a judge for live traffic.** Enable MLflow automatic evaluation with a low sample rate, or attach a Phoenix evaluator to new spans. Result: quality scores arrive without blocking the agent.
6. **Review low scores in the trace view.** Open the trace with the low score, find the failing step, and add that run to the dataset from step 3. Result: the next CI run covers the failure.

The sixth step is a loop. Each failure you fix becomes a test case, so the offline set grows with the agent.

## Which teams fit each stack?

Three team profiles cover most cases.

- **A platform team that runs several agents.** One open-source server for traces, judges, and gateway routing keeps operations small. MLflow fits this case, with the server-sharing trade-off described above.
- **A team with a strict license policy.** A permissive core fits better. Langfuse's MIT core, DeepEval's Apache-2.0 license, and LiteLLM's MIT core avoid the ELv2 restriction. Check the enterprise directories for any feature you need.
- **A team that must keep trace data on its own servers.** All three tracing options document self-hosting. Choose by license and by which evaluation features you need, not by hosting alone.

## Which stack should you pick?

There are three practical stacks. Pick the one whose license and layer coverage match your constraints.

1. **One open-source project.** Use MLflow for traces, judges, and gateway routing. You run one server. Online judges need a gateway endpoint, so the gateway is part of the monitoring path, not an option.
2. **Permissive core.** Use Langfuse for traces and production evaluation, DeepEval for pytest-based agent tests in CI, and LiteLLM for the gateway. Both Langfuse and LiteLLM have MIT cores, and DeepEval is Apache-2.0. You run three systems, and you must check the licensed enterprise directories for any feature you need.
3. **Tracing and evaluation in one ELv2 tool.** Use Phoenix when its features match your needs and its license fits your use. Phoenix covers tracing and evaluation, but this page did not verify a gateway for it, so you need a second tool for routing.

This is editorial analysis. Your choice depends on your team's license policy, the layers you already run, and who will operate the servers.

## What mistakes do teams make when they build this stack?

Five mistakes come up often. Each one shows up in the layer it affects.

- **Scoring only final answers.** A final-answer score does not show which tool call failed. Trace the tool calls and retrievals, and score the spans that matter.
- **Running every judge on every trace.** [MLflow automatic evaluation](https://mlflow.org/docs/latest/genai/eval-monitor/automatic-evaluations/) lets you set a sample rate from 0 to 100 percent. Start with a small percentage so judge cost stays predictable.
- **Assuming every backend accepts gRPC.** Langfuse accepts OTLP over HTTP only, and says gRPC is not supported yet. Check the exporter setting before you deploy.
- **Trusting the word "open source" without reading the license.** Phoenix's documentation and its LICENSE file describe the terms differently. The license file controls.
- **Skipping gateway logs.** Without a gateway, cost appears only in each provider's dashboard. LiteLLM records the cost of each request, and MLflow's gateway tracks endpoint usage, token consumption, and costs, so one log can show spend across providers.

## Frequently asked questions

**Is Arize Phoenix open source?**
Its documentation calls it fully open source, but its LICENSE file is the Elastic License 2.0. That license limits offering Phoenix to third parties as a hosted or managed service. Treat it as source-available in a license review.

**Can one tool cover tracing, evaluation, and a gateway?**
MLflow covers all three under Apache-2.0. Its online judges need an AI Gateway endpoint, so you must configure the gateway to use them.

**Does Langfuse accept OpenTelemetry traces?**
Yes. Langfuse accepts OTLP at `/api/public/otel` over HTTP/JSON or HTTP/protobuf. gRPC is not supported yet.

**Which tool runs agent evaluations in CI?**
DeepEval plugs into pytest and Vitest. Phoenix evaluations can run as tests with pytest, Vitest, Jest, or Harbor. Langfuse experiments can run in CI/CD.

**Does LiteLLM send data to Langfuse?**
The LiteLLM proxy docs say it can send logs and metrics to Langfuse, Datadog, OpenTelemetry, and Prometheus. This page did not verify the callback setup, so check the docs for your configuration.

## What does this page not cover?

This page checks public documentation and license files as of 2026-12-15. It does not benchmark the tools, so it makes no claim about speed, accuracy, or judge quality. It also does not verify gateway features for Langfuse, Phoenix, or DeepEval, and it does not assess evaluation features for LiteLLM. Those gaps are listed in each section, and each one is a place to check before you commit.

## Conclusion

Start with the layer you lack, not with the whole stack. If you have tracing but no judges, add one judge on a small sample of traces, as the [MLflow automatic evaluation docs](https://mlflow.org/docs/latest/genai/eval-monitor/automatic-evaluations/) describe. Add a gateway once you need cost and failover logged in one place. Next, read [how to evaluate an AI agent using production traces](/articles/evaluate-ai-agent-production-traces/) and run one judge on a sample of your own traces this week.

For more on agent evaluation methods, read [AI agent evaluations: a developer's practical guide](/articles/ai-agent-evaluations-a-developers-practical-guide/). For gateway choices, read [open-source LLM gateways](/articles/open-source-llm-gateway/). For tracing options, read [the best open-source LLM tracing tools](/articles/best-open-source-llm-tracing-tools-2026/), or see [agent tracing with MLflow](/agent-tracing) and [AI gateway](/ai-gateway).
