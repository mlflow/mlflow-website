---
title: "What Is an AI Agent Evaluation Framework? Components and Options"
description: "An AI agent evaluation framework is the dataset, graders, harness, and reporting that score an agent's full run. See the components, the options, and how to start."
slug: ai-agent-evaluations-a-developers-practical-guide
tags:
  [
    what is an ai agent evaluation framework,
    ai agent evaluation framework,
    agent evaluation,
    agent evaluation components,
    agent evaluation harness,
    agent graders,
    how to evaluate ai agents,
    capability and regression evals,
    mlflow agent evaluation,
  ]
date: 2026-12-11
image: https://csuxjmfbwmkxiegfpljm.supabase.co/storage/v1/object/public/blog-images/organization-30814/1779354623872_Engineer-reviewing-agent-evaluation-dashboards.jpeg
---

![Engineer reviewing agent evaluation dashboards](https://csuxjmfbwmkxiegfpljm.supabase.co/storage/v1/object/public/blog-images/organization-30814/1779354623872_Engineer-reviewing-agent-evaluation-dashboards.jpeg)

An AI agent evaluation framework is the set of parts that lets you score an agent the same way every time: a set of tasks, graders that score each run, a harness that runs the tasks and records every step, and reporting that shows whether a change helped or hurt. It scores the whole run, including tool calls, not only the final answer. This page explains each part, lists your options, and shows a small working example.

**Last reviewed: December 11, 2026.**

---

> **TL;DR:**
>
> - An agent evaluation framework has five parts: tasks, graders, a harness, a record of every run (a trace), and results you can compare over time.
> - Use code-based graders for what you can check exactly, model-based graders for open-ended quality, and human review to calibrate the model-based ones. Anthropic describes this three-way split.
> - Keep two suites. Capability evals start with a low pass rate and give you something to improve. Regression evals should pass almost every time and catch backsliding.
> - Your options are an evaluation platform, a mix of libraries, or a harness you build yourself. We list MLflow first because we maintain it; the order is not a ranking.

---

## Table of Contents

- [What is an AI agent evaluation framework?](#what-is-an-ai-agent-evaluation-framework)
- [What are the components of an agent evaluation framework?](#what-are-the-components-of-an-agent-evaluation-framework)
- [What should the graders measure?](#what-should-the-graders-measure)
- [How do capability evals differ from regression evals?](#how-do-capability-evals-differ-from-regression-evals)
- [What are your options for an agent evaluation framework?](#what-are-your-options-for-an-agent-evaluation-framework)
- [What does a minimal framework look like in code?](#what-does-a-minimal-framework-look-like-in-code)
- [How do you keep the framework trustworthy?](#how-do-you-keep-the-framework-trustworthy)
- [Where do you start?](#where-do-you-start)
- [Sources](#sources)
- [FAQ](#faq)

## What is an AI agent evaluation framework?

An AI agent evaluation framework is a repeatable setup for testing an agent: it feeds the agent tasks, records what the agent does, grades the result, and reports scores you can compare across versions. The point is to replace "it felt better in my last five tries" with numbers from the same tasks and the same graders.

Agents need this more than plain models do. Anthropic defines an [evaluation harness](https://www.anthropic.com/research/demystifying-evals-for-ai-agents) as "the infrastructure that runs evals end-to-end," and notes that when you evaluate an agent, you are "evaluating the harness and the model working together." A model check looks at one response. An agent check looks at a run: which tools the agent called, with what arguments, in what order, and what state it left behind.

Two ideas shape everything that follows:

- **Score the outcome, not only the transcript.** Anthropic's example: a flight-booking agent may say "Your flight has been booked," but the outcome is whether a reservation exists in the database.
- **Run each task more than once.** Model output varies between runs, so Anthropic runs multiple trials per task to get more consistent results.

If you want the related question of how evaluation differs from monitoring, read [AI agent evaluation vs observability](/articles/ai-agent-evaluation-vs-observability/).

## What are the components of an agent evaluation framework?

Anthropic's guide gives a shared vocabulary that most frameworks follow. Each term maps to a part you need to pick or build.

| Component          | What it is                                                                                   | What you decide                                    |
| ------------------ | -------------------------------------------------------------------------------------------- | -------------------------------------------------- |
| Task               | One test with defined inputs and success criteria                                            | Where cases come from; what counts as a pass       |
| Trial              | One attempt at a task                                                                        | How many repeats per task                          |
| Grader             | Logic that scores one aspect of the agent's performance                                      | Code, model, or human; how scores combine          |
| Transcript (trace) | The complete record of a trial: outputs, tool calls, reasoning, intermediate results         | How you capture it and how long you keep it        |
| Outcome            | The final state of the environment at the end of the trial                                   | What to check beyond the agent's own final message |
| Harness            | The infrastructure that runs tasks, records every step, grades output, and aggregates scores | Build it or adopt one                              |
| Suite              | A collection of tasks that share a broad goal                                                | Capability suite, regression suite, or both        |

Source for every row: [Demystifying evals for AI agents](https://www.anthropic.com/research/demystifying-evals-for-ai-agents), Anthropic.

The transcript is the part teams skip most often. Without a recorded trace of each run, your graders only see the final answer. With one, they can check the path. [Tracing](https://mlflow.org/llm-tracing) is how most teams capture it.

## What should the graders measure?

Pick graders per question you want answered. Anthropic groups agent graders into three types, each with its own trade-off.

| Grader type | Examples                                                                           | Strengths                                   | Weaknesses                                                             |
| ----------- | ---------------------------------------------------------------------------------- | ------------------------------------------- | ---------------------------------------------------------------------- |
| Code-based  | String match, outcome checks, tool-call checks, turns taken, token usage           | Fast, cheap, objective, reproducible        | Brittle to valid variations; lacks nuance                              |
| Model-based | Rubric scoring, natural-language assertions, pairwise comparison, multi-judge vote | Flexible, scalable, handles open-ended work | Non-deterministic, costs more, needs calibration against human graders |
| Human       | Expert review, spot checks, inter-annotator agreement                              | Gold-standard quality                       | Expensive and slow                                                     |

Source: [Demystifying evals for AI agents](https://www.anthropic.com/research/demystifying-evals-for-ai-agents).

For agents, aim graders at four things:

1. **The outcome.** Did the task end in the right state?
2. **The tool calls.** Did the agent pick the right tool and pass correct arguments? Were calls redundant?
3. **The conversation.** For multi-turn agents, did it answer every question and keep what the user said earlier?
4. **Cost and speed.** Token use and turns taken are code-checkable from the transcript.

[Anthropic also separates](https://www.anthropic.com/research/demystifying-evals-for-ai-agents) two reliability metrics. pass@k is the chance of at least one correct answer in k attempts. pass^k is the chance that all k attempts succeed. Their example: an agent with a 75% per-trial success rate that runs 3 trials passes all three about 42% of the time. Use pass^k for customer-facing agents where users expect it to work every time.

## How do capability evals differ from regression evals?

[Capability evals](https://www.anthropic.com/research/demystifying-evals-for-ai-agents) ask what the agent can do well. They should start at a low pass rate, aimed at tasks the agent struggles with, so you have something to climb. Regression evals ask whether the agent still handles everything it used to, and should pass nearly 100% of the time. A drop there means something broke.

Keep them as separate suites with separate alerts. [Anthropic adds](https://www.anthropic.com/research/demystifying-evals-for-ai-agents) that capability evals with high pass rates can "graduate" into the regression suite. It also warns about saturation: an eval at 100% tracks regressions but gives no signal for improvement, so add harder tasks over time.

## What are your options for an agent evaluation framework?

You have three routes. The first option is our own project, so read the disclosure first.

**Disclosure:** the authors of this page maintain MLflow, so MLflow is listed first. The order is not a ranking.

1. **MLflow.** An open-source platform, Apache-2.0 licensed and backed by the Linux Foundation, that bundles the parts. Its [evaluation docs](https://mlflow.org/docs/latest/genai/eval-monitor/) cover running evaluations, judges and scorers, evaluation datasets, and CI/CD regression testing. It ships [built-in judges](https://mlflow.org/docs/latest/genai/eval-monitor/scorers/llm-judge/predefined/) including `ToolCallCorrectness` and `ToolCallEfficiency`, and session-level judges such as `ConversationCompleteness` and `UserFrustration`, which need session IDs on your traces. Fits when you want tracing, datasets, graders, and results in one server you can self-host. Less of a fit if you only need a handful of scripted checks: the LLM-based judges need a judge model configured, and the judges named here are marked experimental in the docs.
2. **Other platforms and libraries.** [Langfuse](https://github.com/langfuse/langfuse) describes itself as an open-source AI engineering platform with agent observability and evals. [Arize Phoenix](https://github.com/Arize-ai/phoenix) describes itself as AI observability and evaluation. [DeepEval](https://github.com/confident-ai/deepeval) is an Apache-2.0 LLM evaluation framework. Other platforms, such as LangSmith and Braintrust, also cover evaluation. Tools differ on licensing, hosting, and which graders they include, so check each tool's own docs for current features. Our [comparison of agent evaluation frameworks](/top-5-agent-evaluation-frameworks/) puts several side by side.
3. **A harness you build yourself.** Anthropic's guide shows what one must do: run tasks concurrently, record every step, grade outputs, and aggregate results. Fits when your environment is unusual, for example a custom sandbox. You own the maintenance, including dashboards and the history of past runs.

Questions that decide between them:

- Can it capture a full trace of each run, including tool calls?
- Does it support code-based, model-based, and human grading together?
- Can you replay the same dataset against two versions and compare?
- Can it run in CI and block a release on a metric?
- Where does the data live, and can you self-host?

This page is for developers who already have an agent, or are building one, and need to decide how to score it. If you only evaluate single-turn model output, a simpler check is enough.

## What does a minimal framework look like in code?

This example uses MLflow 3.18.0. It maps to the parts above: a dataset (tasks), a traced agent (so tool calls are recorded), a code-based grader, and `mlflow.genai.evaluate` as the harness. Install it with `pip install mlflow==3.18.0`. The agent here is a stub so the example runs without an API key.

```python
import mlflow
from mlflow.genai.scorers import scorer

# Tasks: inputs plus what a correct outcome looks like
dataset = [
    {"inputs": {"question": "Refund order 1042"}, "expectations": {"refund_issued": True}},
    {"inputs": {"question": "Cancel order 1043"}, "expectations": {"refund_issued": False}},
]


# The agent under test, traced so each tool call is recorded
@mlflow.trace(span_type="TOOL")
def issue_refund(order_id: str) -> str:
    return f"refunded {order_id}"


@mlflow.trace(span_type="AGENT")
def agent(question: str) -> str:
    if "Refund" in question:
        return issue_refund(question.split()[-1])
    return "cancelled"


# A code-based grader that checks the outcome
@scorer
def refund_matches(outputs, expectations) -> bool:
    return outputs.startswith("refunded") == expectations["refund_issued"]


results = mlflow.genai.evaluate(
    data=dataset,
    predict_fn=agent,
    scorers=[refund_matches],
)
print(results.metrics)  # {'refund_matches/mean': np.float64(1.0)}
```

Swap the stub for your real agent. To grade the path as well as the outcome, add the built-in judges `ToolCallCorrectness()` and `ToolCallEfficiency()` (both experimental) to `scorers`. They read the recorded trace, and they are LLM-based, so they need a judge model configured. For scoring traces you already have from production, follow [How to Evaluate an AI Agent Using Production Traces](/articles/evaluate-ai-agent-production-traces/).

## How do you keep the framework trustworthy?

A framework can give confident numbers that are wrong. Anthropic's guide points to these habits:

- **Read the transcripts.** Anthropic says you will not know whether graders work unless you read transcripts and grades from many trials.
- **Calibrate model-based graders against human review.** Model-based graders are non-deterministic and need calibration against human graders. Vague rubrics produce inconsistent judgments. See [LLM-as-a-judge in MLflow](https://mlflow.org/llm-as-a-judge) for how judges are defined and aligned with feedback.
- **Write unambiguous tasks.** Anthropic's test: two domain experts should independently reach the same pass/fail verdict on a task.
- **Turn real failures into tasks.** If you are in production, look at your bug tracker and support queue and convert user-reported failures into test cases.
- **Add evals to monitoring, not instead of it.** Anthropic lists production monitoring, user feedback, A/B testing, manual transcript review, and human evaluation alongside automated evals as parts of a complete picture.

## Where do you start?

Our advice: start with code-based graders, and add model-based judges only after you can read the transcripts and tell whether the judge is right.

Pick ten tasks you already check by hand before each release. Write what a correct outcome looks like for each, and run them with one code-based grader. Record a trace of each run. Once that works, add a model-based grader for the quality you cannot check exactly, and read its rationale on the lowest scores. Then move the tasks the agent always passes into a regression suite that runs on every change.

For the MLflow route, start from the [MLflow evaluation docs](https://mlflow.org/docs/latest/genai/eval-monitor/) and the [LLM and agent evaluation overview](https://mlflow.org/genai/evaluations).

## Sources

- [Demystifying evals for AI agents](https://www.anthropic.com/research/demystifying-evals-for-ai-agents), Anthropic. Source for the component definitions, grader types, eval suites, and reliability metrics.
- [Evaluating LLMs and Agents with MLflow](https://mlflow.org/docs/latest/genai/eval-monitor/), MLflow documentation.
- [Built-in LLM Judges](https://mlflow.org/docs/latest/genai/eval-monitor/scorers/llm-judge/predefined/), MLflow documentation. Source for the tool-call and multi-turn judges and their experimental status.
- [MLflow on GitHub](https://github.com/mlflow/mlflow) (Apache-2.0 license) and the [MLflow homepage](https://mlflow.org/) (Linux Foundation backing).
- The code example ran against [MLflow 3.18.0](https://github.com/mlflow/mlflow/releases/tag/v3.18.0).

## FAQ

### What is an AI agent evaluation framework?

It is a repeatable setup for scoring an AI agent. It has tasks, graders, a harness that runs the tasks and records every step, and reporting that lets you compare versions. It scores the whole run, including tool calls and the final state, not only the last answer.

### What are the components of an agent evaluation framework?

The main parts are tasks, trials, graders, transcripts or traces, outcomes, a harness, and suites of tasks. Anthropic's guide defines each of these terms.

### How is agent evaluation different from model evaluation?

A model evaluation checks a response. An agent evaluation checks a run: tool choice, arguments, order of steps, and the final state of the environment. Anthropic notes that when you evaluate an agent, you evaluate the harness and the model together.

### What types of graders should I use?

Use all three where they fit. Code-based graders are fast and reproducible for exact checks. Model-based graders handle open-ended quality but need calibration against human review. Human graders are the gold standard but are slow and expensive.

### What is the difference between capability evals and regression evals?

[Capability evals](https://www.anthropic.com/research/demystifying-evals-for-ai-agents) start at a low pass rate and show what the agent can improve on. Regression evals should pass nearly 100% of the time and signal that something broke when they drop.

### Do I need to build my own agent evaluation framework?

Not always. You can adopt a platform that bundles tracing, datasets, and graders, combine libraries, or build a harness. Build your own when your environment is unusual enough that existing tools do not fit.

### Does MLflow include an agent evaluation framework?

MLflow includes evaluation APIs, built-in and custom judges, evaluation datasets, and tracing in one open-source project. The tool-call and multi-turn judges are marked experimental in the docs, so check the docs for your version.

## Recommended

- [How to Evaluate an AI Agent Using Production Traces](/articles/evaluate-ai-agent-production-traces/)
- [AI Agent Evaluation vs Observability](/articles/ai-agent-evaluation-vs-observability/)
- [Top 5 Agent Evaluation Frameworks](/top-5-agent-evaluation-frameworks/)
- [Structuring AI Evaluation and Observability with MLflow: From Development to Production | MLflow](https://mlflow.org/blog/structured-ai-eval)
