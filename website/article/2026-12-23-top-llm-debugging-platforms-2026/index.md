---
title: "Top LLM Debugging Platforms in 2026: MLflow, Langfuse, Phoenix, LangSmith, Braintrust"
description: "Five LLM debugging platforms compared on trace inspection, session replay, agent views, license, and self-hosting. Sources checked on 2026-12-22."
slug: top-llm-debugging-platforms-2026
tags:
  [
    LLM debugging platforms,
    debug LLM agents,
    LLM tracing,
    agent debugging,
    LLM observability,
    MLflow,
    Langfuse,
    Arize Phoenix,
    LangSmith,
    Braintrust,
  ]
date: 2026-12-23
---

An LLM debugging platform records each step of a run as a trace, so you can open a failed run and find the step that went wrong. MLflow, Langfuse, Arize Phoenix, LangSmith, and Braintrust all do this. They differ in license, in how they group multi-turn conversations, and in whether you can run them yourself.

This page is for engineers who have an agent that gives a wrong answer and need to find out why. It compares five platforms on the same checks (the table covers five of the six; failure search is described only for MLflow and Braintrust), using each project's own documentation and license file, all checked on 2026-12-22. It does not benchmark speed or accuracy.

Disclosure: the authors of this page maintain MLflow, so MLflow is listed first in every section and table. The order is not a ranking. Every platform is checked against the same criteria, and each section says where the platform falls short.

## What does an LLM debugging platform need to do?

A wrong answer from an agent rarely comes from the last step. A retrieval returns the wrong document, a tool call fails quietly, or an earlier turn in a conversation sets up a bad assumption. The final output hides all of that.

Debugging therefore comes down to six things, which are the checks used below:

1. **Trace inspection.** Can you open one run and see each model call, tool call, and retrieval with its inputs and outputs?
2. **Failure search.** Can you find the failing runs among thousands of good ones?
3. **Session view.** Can you follow a multi-turn conversation from start to end?
4. **Agent view.** Does the tool show the path an agent took, not only a flat list of calls?
5. **License.** What does the license file in the repository say?
6. **Self-hosting.** Can trace data stay on your own infrastructure?

## How do the five platforms compare?

| Platform      | Trace inspection                                       | Session view                                      | Agent view                                                                                       | License                                                                  | Self-hosting                                                                       |
| ------------- | ------------------------------------------------------ | ------------------------------------------------- | ------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------ | ---------------------------------------------------------------------------------- |
| MLflow        | Traces page with state, latency, and tokens            | Group and filter traces by session ID             | Span tree of the execution flow, with per-span latency                                           | Apache-2.0                                                               | Yes, trace data stays on your infrastructure                                       |
| Langfuse      | Each operation with timing, inputs, and outputs        | Replay a whole interaction by session ID          | Agent graph, drawn automatically from non-default observation types or the LangGraph integration | MIT outside `ee/` directories                                            | Yes. Kubernetes (Helm) for production; Docker Compose for testing                  |
| Arize Phoenix | Step-by-step trace of model, tool, and retrieval calls | Traces of one conversation grouped into a session | Not assessed on this page                                                                        | Elastic License 2.0 for Phoenix; Apache-2.0 for client and instrumentors | Yes, one container with SQLite or PostgreSQL                                       |
| LangSmith     | Messages, Turns, and Details views                     | Threads                                           | Studio, for graphs deployed on LangSmith or run through the Agent Server                         | Platform license not stated in its docs                                  | Enterprise add-on on your Kubernetes cluster                                       |
| Braintrust    | Searchable trace table with spans                      | Not assessed on this page                         | Not assessed on this page                                                                        | Platform license not stated in its docs                                  | Guides for existing self-hosted data planes; new organizations are pointed to BYOC |

Items marked "not assessed" were not found on the pages this article checked. They are gaps in this page, not claims that the feature is missing.

## 1. MLflow: which platform pairs open-source tracing with issue detection?

MLflow is an Apache-2.0 open-source platform, backed by the Linux Foundation, for agents, LLMs, and ML models. It records traces, groups them into sessions, lets you attach feedback, and can scan traces for recurring problems. The self-hosted issue scans need a SQL backend, background jobs, and a configured model.

**Evidence.** The [MLflow tracing docs](https://mlflow.org/docs/latest/genai/tracing/) say traces "provide deep insights into what happens beneath the abstractions of LLM and AI agent frameworks," and that you can view them in your IDE, a notebook, or the MLflow UI. The [trace table](https://mlflow.org/docs/latest/genai/tracing/observe-with-traces/ui/) shows request, response, session, user, token counts, execution time, and a state of `OK`, `ERROR`, or `IN_PROGRESS`. You can [search traces](https://mlflow.org/docs/latest/genai/tracing/search-traces/) by metadata, tags, execution time, and status with SQL-like filters. [Sessions](https://mlflow.org/docs/latest/genai/tracing/track-users-sessions/) are set with a `session_id` and a `user`. Those parameters are supported since MLflow 3.11.0; earlier versions set the `mlflow.trace.session` metadata key directly.

Version [3.19.0](/releases/3.19.0) (2026-12-21) added an experimental `mlflow.genai.detect_issues()` API that analyzes selected trace IDs or a sample of traces matching a filter, and a **Filter with AI** dialog that turns a request such as "show failed traces slower than five seconds" into structured filters once you configure an AI Gateway endpoint. The [AI Assistant docs](https://mlflow.org/docs/latest/genai/getting-started/try-assistant/) say the assistant can search your traces and help identify what happened.

```python
import mlflow

mlflow.set_tracking_uri("http://localhost:5000")  # started with `mlflow server`
mlflow.openai.autolog()

with mlflow.tracing.context(session_id="session-123", user="user-456"):
    ...  # your agent call; each trace carries the session and user
```

**Where it falls short.** MLflow is a broader project than a tracing-only tool, so you run a larger system. The 3.19.0 release notes say issue detection on a self-hosted server needs background jobs, a SQL backend, and a configured model. Evaluation datasets also need a [SQL-backed server](https://mlflow.org/docs/latest/genai/datasets/).

**Best for:** teams that want open-source tracing, session grouping, and automated issue scans next to experiment tracking, on infrastructure they control.

## 2. Langfuse: which platform replays a whole conversation and draws the agent graph?

Langfuse is an LLM engineering platform with tracing, sessions, and agent graphs. Its repository is MIT licensed outside the `ee/` directories, and you can [self-host it](https://langfuse.com/self-hosting) (Docker Compose for testing, Kubernetes with Helm for production) or use its cloud.

**Evidence.** The [Langfuse overview](https://langfuse.com/docs/observability/overview) says "debugging your application without any observability tool is more like guesswork," and says each trace captures LLM calls, retrieval steps, tool executions, and custom logic, with timing, inputs, outputs, and metadata. Its [sessions docs](https://langfuse.com/docs/observability/features/sessions) say you can "replay the entire interaction to debug or analyze the conversation," and that observations with the same `sessionId` are grouped together. Its [agent graph docs](https://langfuse.com/docs/observability/features/agent-graphs) describe "a visual representation of complex AI agent workflows," drawn automatically in two cases: with the LangGraph integration, or when a trace has an observation of any type except `span`, `event`, or `generation`.

**Where it falls short.** The [LICENSE file](https://github.com/langfuse/langfuse/blob/main/LICENSE) licenses the `ee/` directories separately, so check which features you need before you assume the whole product is MIT. Traces that use only `span`, `event`, and `generation` observations get no graph.

**Best for:** teams that want a tracing-first product with a permissive core license and a visual graph of agent workflows.

## 3. Arize Phoenix: which platform is one container with trace and session views?

Arize Phoenix is an observability tool that runs as a single container, per its docs. It records each run step by step and groups the traces of one conversation into a session.

**Evidence.** The [Phoenix docs](https://arize.com/docs/phoenix) say "a trace records one run of your agent step by step: model calls, retrievals, tool calls, and your own code," and "open a trace to find the step where a run went wrong, and where its time and tokens went." They say Phoenix groups the traces of one conversation into a session so you can follow a multi-turn conversation from start to end. The prompt playground runs prompt versions side by side over a dataset. For hosting, "Phoenix is one container," and it stores data in SQLite, or PostgreSQL for production.

**Where it falls short.** The [LICENSE file](https://github.com/Arize-ai/phoenix/blob/main/LICENSE) is the Elastic License 2.0, which is source-available rather than OSI-approved open source. The docs say the Phoenix client, OpenTelemetry packages, and OpenInference instrumentors use Apache-2.0. A team with an OSI-only policy should read the license against its use. This page did not verify an agent graph view for Phoenix.

**Best for:** teams that want a single-container self-hosted install and are fine with the Elastic License 2.0.

## 4. LangSmith: which platform debugs agent graphs in a dedicated IDE?

LangSmith is LangChain's observability and evaluation platform. It debugs agent graphs in Studio, and it also accepts traces from non-LangChain code through OpenTelemetry.

**Evidence.** The [LangSmith docs](https://docs.langchain.com/langsmith/observability) say "traces are the record of what your agents did in production. Use them to debug failures, monitor quality, and build the datasets you evaluate against." You inspect threads and runs in Messages, Turns, and Details views. The [Studio docs](https://docs.langchain.com/langsmith/studio) call Studio "a specialized agent IDE that enables visualization, interaction, and debugging of agentic systems," and list time travel for debugging agent state. Studio works for graphs deployed on LangSmith or run locally through the Agent Server. The [OpenTelemetry guide](https://docs.langchain.com/langsmith/trace-with-opentelemetry) covers tracing a non-LangChain agent.

**Where it falls short.** The [self-hosted docs](https://docs.langchain.com/langsmith/self-hosted) describe self-hosting as "an add-on to the Enterprise plan," so keeping trace data in your own environment requires an Enterprise plan. We found no open-source license for the platform in its docs. Check that your agent fits the Agent Server model before you rely on Studio.

**Best for:** teams already building on LangChain or LangGraph that want a managed debugging workflow.

## 5. Braintrust: which platform helps you find problems across production traces?

Braintrust is a hosted platform for tracing and evaluating LLM apps. For debugging, it adds Loop and Topics to a searchable trace table.

**Evidence.** The [Braintrust docs](https://docs.braintrust.dev/observe) say the Traces page "displays all traces from your application in a searchable, filterable table," and you can inspect trace inputs, outputs, and tool calls. Loop "answers questions about your production traces," so you can investigate "through natural language instead of writing queries." Topics "groups similar requests and problems across your production traces," and Patterns finds recurring problems.

**Where it falls short.** The [self-hosting guide](https://docs.braintrust.dev/admin/self-hosting) says its guides support organizations that already operate a self-hosted data plane, and points new organizations to Bring your own cloud (BYOC). We found no open-source license for the platform in its docs. This page did not verify a session view for Braintrust.

**Best for:** teams that want a hosted product with natural-language search over production traces and accept a vendor-managed control plane.

## Which platform should you pick?

Start from the constraint you cannot change.

1. **Traces must stay on your servers and the license must be open source.** MLflow (Apache-2.0) or Langfuse (MIT core). Pick MLflow if you also track experiments and want issue detection. Pick Langfuse if you want a tracing-first product and an agent graph from your traces.
2. **You want a single-container self-hosted install.** Phoenix runs as one container. Read the Elastic License 2.0 first.
3. **Your agents run on LangGraph and you want a managed service.** LangSmith, with Studio. For in-your-cloud hosting, LangSmith needs an Enterprise plan and Braintrust points new organizations to BYOC.
4. **You want to ask questions about production traces in plain language.** Braintrust, with Loop.

This is editorial analysis. Run the same failing agent through two platforms and compare how fast you find the bad step.

## Frequently asked questions

**What is an LLM debugging platform?**
It is a tool that records each model call, tool call, and retrieval in a run as a trace. You open a failed run, find the step that went wrong, and often group runs into sessions to follow a conversation.

**Which LLM debugging platforms are open source?**
MLflow is Apache-2.0. Langfuse is MIT outside its `ee/` directories. Arize Phoenix uses the Elastic License 2.0, which is source-available. We found no open-source license for the LangSmith or Braintrust platforms in their docs.

**Can I debug a multi-turn agent conversation?**
Yes. MLflow groups traces by session ID, Langfuse can replay a session, Phoenix groups a conversation into a session, and LangSmith inspects threads.

**Can I self-host an LLM debugging platform?**
MLflow, Langfuse, and Phoenix can be self-hosted. LangSmith self-hosting is an Enterprise add-on. Braintrust's self-hosting guides are for organizations that already run a self-hosted data plane, and new organizations are pointed to BYOC.

## What does this page not cover?

This page reads public documentation and license files as of 2026-12-22. It does not measure speed, accuracy, or cost, and it does not compare pricing. Features marked "not assessed" were not found on the pages checked, so verify them before you decide.

## Conclusion

Pick the platform whose license and hosting match your constraints, then test it on a real failure.

To try MLflow, run `mlflow server`, add `mlflow.openai.autolog()` to your agent, and open the Traces page. For setup, read the [LLM tracing guide](/llm-tracing) and [agent tracing with MLflow](/agent-tracing). For a wider tool list, read [top LLM observability tools in 2026](/articles/top-llm-observability-tools-in-2026-a-pro-guide/) and [best open-source LLM tracing tools](/articles/best-open-source-llm-tracing-tools-2026/). To turn a bad trace into a test, read [how to evaluate an AI agent using production traces](/articles/evaluate-ai-agent-production-traces/).
