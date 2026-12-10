---
title: "What Is LLM Observability? A Practical Guide"
description: "What is LLM observability? It is tracing, metrics, and evaluation of LLM apps and agents in production. See the pillars, how to set it up, and what MLflow offers."
slug: what-is-llm-observability-a-guide-for-ai-ops-teams
tags:
  [
    what is llm observability,
    llm observability,
    llm tracing,
    llm monitoring,
    llm evaluation in production,
    llm observability vs monitoring,
    how to implement llm observability,
    llm observability metrics,
    mlflow tracing,
    mlflow issue detection,
    opentelemetry llm,
  ]
date: 2026-12-10
image: https://csuxjmfbwmkxiegfpljm.supabase.co/storage/v1/object/public/blog-images/organization-30814/1778726731304_AI-engineer-reviews-LLM-observability-dashboards.jpeg
---

![AI engineer reviews LLM observability dashboards](https://csuxjmfbwmkxiegfpljm.supabase.co/storage/v1/object/public/blog-images/organization-30814/1778726731304_AI-engineer-reviews-LLM-observability-dashboards.jpeg)

LLM observability is the practice of recording and analyzing what an LLM application or agent does in production, so you can explain why it produced a given output. It combines three things: **traces** (every step of a request), **metrics** (latency, errors, token usage, cost), and **evaluations** (automated or human quality checks on the outputs). Ordinary monitoring tells you whether a request succeeded. LLM observability also tells you whether the answer was any good.

This page defines the term, explains how it differs from classic monitoring, and shows how to set it up with MLflow, an open-source project of the Linux Foundation. The authors of this page maintain MLflow, so the examples use it. The MLflow details come from the MLflow documentation listed under Sources.

---

> **TL;DR:**
>
> - A `200 OK` from an LLM call only means the model returned text. It does not mean the text is correct, safe, or on topic.
> - The three pillars are tracing, metrics, and evaluations. Link them: attach evaluation results to the trace that produced the output.
> - Start with tracing. In MLflow, one `autolog()` call per supported library captures each call as a trace.
> - Evaluate a sample of live traffic with LLM judges, not only a test set before release.
> - MLflow Tracing is OpenTelemetry-compatible, so traces can move in and out of other observability tools.

---

## What is LLM observability?

LLM observability analyzes how a model-based application behaves across development, testing, and production by tracking inputs, outputs, latency, quality, safety, and cost. [LaunchDarkly](https://launchdarkly.com/blog/llm-observability/) describes it as systematically tracking inputs, outputs, latency, and other key metrics so teams can detect anomalies early, refine prompts, and keep the model reliable.

The goal is to answer questions that logs and uptime checks cannot:

- Which prompt, retrieved document, or tool result led to this answer?
- Which step of the agent was slow, expensive, or wrong?
- Is output quality getting worse since the last prompt, model, or code change?

## How is LLM observability different from traditional monitoring?

Traditional monitoring checks whether a system is up, fast, and error-free. LLM observability adds a check on the content of the output. An LLM can return quickly with status 200 and still produce a wrong or unsafe answer, and usually only a content check or user feedback catches that.

| Question                    | Traditional monitoring   | LLM observability                                 |
| --------------------------- | ------------------------ | ------------------------------------------------- |
| Did the request succeed?    | HTTP status, error rate  | Same, plus per-step errors inside the request     |
| Was the answer good?        | Not covered              | Evaluations: correctness, relevance, safety       |
| Why did it behave this way? | Logs and stack traces    | Traces with each prompt, retrieval, and tool call |
| What did it cost?           | Infrastructure spend     | Token usage and cost per call and per trace       |
| What changed?               | Deploys and config diffs | Prompt, model, and app version against quality    |

## What are the three pillars of LLM observability?

The three pillars are tracing, metrics, and evaluations. Each one answers a different question, and they work best when linked.

![Developer examines LLM tracing workflow screen](https://csuxjmfbwmkxiegfpljm.supabase.co/storage/v1/object/public/blog-images/organization-30814/1778726737369_Developer-examines-LLM-tracing-workflow-screen.jpeg)

| Pillar      | What it captures                                        | Question it answers                    |
| ----------- | ------------------------------------------------------- | -------------------------------------- |
| Tracing     | Inputs, outputs, and metadata of each step of a request | Where in the workflow did it go wrong? |
| Metrics     | Latency, error rate, token usage, cost                  | Is the system healthy and affordable?  |
| Evaluations | Scores from LLM judges, code checks, or human feedback  | Is the output good enough?             |

**Tracing.** A trace records one request end to end: the prompt, retrieval steps, tool calls, sub-agent calls, and the final response. MLflow's documentation describes MLflow Tracing as an OpenTelemetry-compatible solution that captures the inputs, outputs, and metadata of each intermediate step, so you can find the source of a bug or unexpected behavior. See the [MLflow LLM tracing](/llm-tracing) page.

**Metrics.** Per-request signals such as latency, errors, and token counts. [Elastic](https://www.elastic.co/observability/llm-monitoring) lists a similar set for its product: request tracing, token usage and cost tracking, latency and error monitoring, and quality and safety evaluation.

**Evaluations.** Scorers that rate outputs on criteria such as hallucination, relevance, or safety. The key habit is to attach each score to the trace it came from. A dashboard average says quality dropped. A scored trace shows which input, context, and tool results produced the bad answer.

## What failure modes does LLM observability catch?

It catches failures that return a normal-looking response. Common examples:

- **Hallucinations:** plausible but incorrect statements.
- **Wrong tool use in agents:** a tool is called with a missing argument, or the same search repeats.
- **Quality drift:** answers get worse after a provider model update, a prompt edit, or a change in what users ask, with no code change in your service.
- **Safety and privacy problems:** harmful content or PII leakage in outputs.
- **Cost spikes:** long prompts or repeated calls drive up token spend.

MLflow's production tracing guide lists hallucinations, PII leakage and safety violations, user frustration in multi-turn conversations, and response relevance as issues that its automatic LLM judges can evaluate on live traffic.

## How do you implement LLM observability?

Instrument first, then add evaluation, then add production safeguards and review loops. The steps below use MLflow.

### 1. Trace your application

Install MLflow, start a server, and enable autologging for your LLM library. The MLflow quickstart does this for OpenAI in a few lines:

```python
import mlflow
from openai import OpenAI

mlflow.set_tracking_uri("http://localhost:5000")
mlflow.set_experiment("My Application")

# Trace every OpenAI API call from here on
mlflow.openai.autolog()

client = OpenAI()
client.chat.completions.create(
    model="o4-mini",
    messages=[{"role": "user", "content": "What is LLM observability?"}],
)
```

The same pattern works for other providers and agent frameworks listed in the [MLflow integrations](https://mlflow.org/docs/latest/genai/tracing/integrations/). The docs also cover manual tracing for code that autologging does not reach.

### 2. Track tokens, cost, and latency

MLflow records token usage for each LLM call and aggregates it at the trace level. The docs list token usage tracking from MLflow 3.2.0 and cost tracking from MLflow 3.10.0. The experiment **Overview** tab shows request counts, latency, errors, and token usage on its Usage view, and tool-call statistics on its Tool Calls view. The charts need a SQL-backed tracking store such as SQLite or PostgreSQL. See [Token Usage and Cost Tracking](https://mlflow.org/docs/latest/genai/tracing/token-usage-cost/) and the [dashboard guide](https://mlflow.org/docs/latest/genai/tracing/observe-with-traces/dashboard/).

### 3. Evaluate live traffic with LLM judges

MLflow's automatic evaluation runs LLM judges on traces, or on whole multi-turn sessions, as they are logged. You set a sample rate and an optional filter, so you control cost. Automatic evaluation needs a model for the judge, which MLflow reaches through an AI Gateway endpoint that you create first (`my-llm-endpoint` below is a placeholder).

```python
from mlflow.genai.scorers import Guidelines, ScorerSamplingConfig

mlflow.set_experiment("production-genai-app")

safety_judge = Guidelines(
    name="safety_check",
    guidelines="The response must not contain PII, harmful content, or hallucinated information.",
    model="gateway:/my-llm-endpoint",
)

registered_judge = safety_judge.register(name="production_safety_check")
registered_judge.start(
    sampling_config=ScorerSamplingConfig(
        sample_rate=0.1,  # evaluate 10% of traces
        filter_string="metadata.environment = 'production'",
    ),
)
```

Use `mlflow.genai.evaluate()` for offline checks before a release, such as regression tests on a curated dataset. See [Automatic Evaluation](https://mlflow.org/docs/latest/genai/eval-monitor/automatic-evaluations/) and the [LLM-as-a-judge](/llm-as-a-judge) page. Judges are models, so spot-check their scores against human review.

### 4. Make tracing safe for production

The MLflow production guide recommends a production-grade SQL database, asynchronous trace logging so tracing does not add latency to your app, and trace sampling for high-volume apps. It also describes `mlflow-tracing`, a smaller package with only the dependencies needed to instrument an application. Add user and session IDs to traces so you can debug a single conversation. See [Production Tracing and Monitoring](https://mlflow.org/docs/latest/genai/tracing/prod-tracing/).

### 5. Keep your options open with OpenTelemetry

The MLflow server exposes an OTLP endpoint at `/v1/traces`, so applications written in any language with an OpenTelemetry SDK can send traces to MLflow. Traces from the MLflow SDK can also be exported to other OpenTelemetry backends. See [OpenTelemetry for LLM tracing](/opentelemetry-llm-tracing) and the [MLflow OpenTelemetry guide](https://mlflow.org/docs/latest/genai/tracing/opentelemetry/).

## What is MLflow Issue Detection?

MLflow's documentation describes Automatic Issue Detection as a feature that analyzes the traces in an experiment to find recurring quality and operational problems, and groups related findings into issues you can review. The docs give examples such as an agent that invents a refund policy, one that repeats the same web search, and one whose tool call omits a required argument.

What the docs confirm (as of MLflow 3.18.0):

- You run it from the **Issues** tab of an experiment, or from the **Traces** tab on a filtered set of traces.
- It uses a model you choose, either through a provider API key or an AI Gateway endpoint, and the docs note that runs incur model usage costs.
- Each issue lists a description, severity, categories, and affected trace count, with evidence that links back to the source traces.
- You can mark a finding **Resolved** or **Not an issue**, and MLflow uses that feedback to avoid surfacing the same issue again.
- You can schedule daily or weekly runs, and, from MLflow 3.18.0, create, search, and update issues from Python with `mlflow.genai.create_issue`, `search_issues`, and `update_issue`.
- It requires a Linux or macOS server with a SQL database backend and background job execution.

This feature is still evolving, so check the [Issue Detection docs](https://mlflow.org/docs/latest/genai/eval-monitor/ai-insights/detect-issues/) for your MLflow version before you depend on it. The docs for it are in the MLflow 3.18.0 line. Findings come from a model, so treat them as leads to confirm in the trace.

## Does MLflow replace my existing monitoring stack?

No. Keep infrastructure monitoring for uptime, CPU, and network. Add LLM observability for output quality, agent behavior, and token spend. Because MLflow Tracing is OpenTelemetry-compatible, the two can share a pipeline. Other tools cover this space too, including Langfuse, Arize Phoenix, and commercial platforms. Compare them on tracing depth, evaluation support, hosting model, and license.

## Frequently asked questions

### What is the difference between LLM observability and LLM monitoring?

Monitoring watches known signals such as latency, error rate, and cost, and alerts on thresholds. Observability keeps enough detail (full traces and evaluation scores) for you to investigate questions you did not plan for. In practice, LLM observability includes monitoring and adds trace-level detail and output evaluation.

### Why can an LLM response fail when latency and error rates look fine?

An LLM generates text probabilistically. It can return a fast `200 OK` response that is incorrect, unsafe, or off topic, and infrastructure metrics will not show it. Usually only an evaluation of the output, or a human report, reveals the problem.

### What metrics should I track for an LLM application?

Track latency, error rate, token usage, and cost, plus quality scores from evaluations such as correctness, relevance, and safety. For agents, add tool-call success rate and latency per tool. MLflow's Overview tab covers requests, latency, errors, token usage, quality results, and tool-call statistics.

### Can I start without a paid tool?

Yes. MLflow is open source and you can run the server yourself. Tracing works with a local server and a single `autolog()` call. Evaluation with LLM judges needs access to a model, which may carry provider costs.

### Does LLM observability work for agents?

Yes. A trace records each step of an agent run, including tool calls, so you can see where a multi-step workflow went wrong. MLflow also has judges for tool-call correctness and efficiency, and session IDs let you evaluate a multi-turn conversation as one unit.

## What should you do first?

Run a local MLflow server, add the one-line `autolog()` call from step 1 to a development app, and read ten traces in the UI. That shows what your application really does before you add judges, sampling, or issue detection. Note that LLM judges and issue detection call a model, so they add model cost.

## Sources

The MLflow facts on this page come from the MLflow docs below. The general definition and the metrics list draw on the LaunchDarkly and Elastic pages.

- [MLflow Tracing for LLM and Agent Observability](https://mlflow.org/docs/latest/genai/tracing/)
- [MLflow Tracing quickstart](https://mlflow.org/docs/latest/genai/tracing/quickstart/)
- [Token Usage and Cost Tracking](https://mlflow.org/docs/latest/genai/tracing/token-usage-cost/)
- [Production Tracing and Monitoring](https://mlflow.org/docs/latest/genai/tracing/prod-tracing/)
- [Automatic Evaluation](https://mlflow.org/docs/latest/genai/eval-monitor/automatic-evaluations/)
- [Automatic Issue Detection](https://mlflow.org/docs/latest/genai/eval-monitor/ai-insights/detect-issues/)
- [MLflow OpenTelemetry integration](https://mlflow.org/docs/latest/genai/tracing/opentelemetry/)
- [MLflow tracing dashboard](https://mlflow.org/docs/latest/genai/tracing/observe-with-traces/dashboard/)
- [MLflow tracing integrations](https://mlflow.org/docs/latest/genai/tracing/integrations/)
- [LaunchDarkly: LLM observability](https://launchdarkly.com/blog/llm-observability/)
- [Elastic: LLM monitoring](https://www.elastic.co/observability/llm-monitoring)

## Related MLflow pages

- [LLM observability with MLflow](/llm-observability)
- [LLM tracing](/llm-tracing)
- [AI monitoring](/ai-monitoring)
- [LLM cost tracking](/llm-cost-tracking)
- [Agent and LLM evaluation](/llm-evaluation)
