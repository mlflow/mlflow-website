---
title: "How to Evaluate AI Agent Performance: Metrics, Methods and Tools"
description: "How to evaluate AI agent performance: the metrics that matter, code, LLM and human grading methods, and how MLflow, Langfuse, Phoenix and DeepEval compare."
slug: how-to-evaluate-ai-agent-performance
tags:
  [
    how to evaluate ai agent performance,
    ai agent evaluation metrics,
    agent evaluation methods,
    agent evaluation tools,
    pass^k,
    LLM-as-a-judge,
    tool call evaluation,
    MLflow,
    Langfuse,
    Arize Phoenix,
    DeepEval,
  ]
date: 2026-12-22
---

To evaluate AI agent performance, define a set of realistic tasks, run the agent on each task several times, and grade both the final outcome and the path the agent took. Use code checks where you can verify a result, LLM judges for quality that code cannot see, and human review to calibrate the judges.

**Last reviewed: December 22, 2026.**

This guide is for engineers who have built an agent and need to know whether it is good, and whether the latest change made it better or worse. It covers which metrics to track, which grading methods to use, a working example, and how four open-source tools compare. We wrote it because it is easy to describe what an agent does and much harder to show that a change made it better. It does not repeat the full benchmarking protocol in [Benchmarking AI Agent Performance](/articles/benchmarking-ai-agent-performance), and it assumes you have read none of our other pages.

The authors of this page maintain MLflow as part of their work at Databricks. It is a good fit when you want traces, code and LLM scorers, datasets, and human feedback in one Apache-2.0 open-source project. Compared with a test library alone, MLflow also stores every run and trace, so you can read why a score dropped. The trade-off is that you run an MLflow server for that storage, which is more setup than a pytest plugin.

## What does it mean to evaluate AI agent performance?

Evaluating an agent means measuring how reliably it completes real tasks, and how it behaves along the way. A single model answer can be checked against one reference. An agent runs many steps: it calls tools, reads results, retries, and decides when to stop. So the unit you score is the whole run, not one reply.

Anthropic's engineering team defines the pieces in [Demystifying evals for AI agents](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents). A _task_ is one test with defined inputs and success criteria. A _trial_ is one attempt at a task. A _grader_ is logic that scores some aspect of the agent's performance, and a task can have several. The _transcript_ is the full record of a trial, and the _outcome_ is the final state of the environment.

The difference between transcript and outcome matters. An agent might say "I booked your flight" while the booking database holds no reservation. Grade the outcome, not what the agent claims.

## Which metrics should you use to evaluate an AI agent?

Track a small set of metrics across five dimensions: task success, the path taken, reliability across repeated runs, cost and speed, and safety or policy compliance. Start with task success, because the other four only matter if the agent finishes the job.

| Dimension       | Example metrics                                                                     | How you usually measure it                                     |
| --------------- | ----------------------------------------------------------------------------------- | -------------------------------------------------------------- |
| Task success    | Pass rate, correct final state, answer correctness                                  | Code check on the outcome, or an LLM judge against a reference |
| Path quality    | Right tool chosen, correct arguments, redundant calls, number of steps              | Code check on the trace, or a trace-aware LLM judge            |
| Reliability     | pass@k, pass^k, spread across trials                                                | Repeat each task several times and compute the rate            |
| Cost and speed  | Tokens per task, latency, cost per task, tool-call count                            | Read from the trace or transcript                              |
| Safety and tone | Policy violations, unsafe output, user frustration, whether a conversation finished | LLM judge with a written rubric, plus human spot checks        |

Anthropic's guide notes that once you have evals, latency, token usage, cost per task, and error rates can be tracked on a static bank of tasks. So the cost and speed rows come almost for free once you have the task set.

### What is pass@k and pass^k, and which one should you report?

pass@k is the chance that an agent gets at least one correct solution in k attempts. pass^k is the chance that all k attempts succeed. Report pass^k when users expect the agent to work every time, and pass@k when one success is enough, as with a tool that proposes several candidate fixes.

The two diverge fast. Anthropic's example: at a 75% per-trial success rate, the chance of passing three trials in a row is 0.75 cubed, about 42%. The [τ-bench paper](https://arxiv.org/abs/2406.12045) introduced pass^k for tool-using agents. It reported that even state-of-the-art function-calling agents, such as gpt-4o, succeeded on fewer than 50% of tasks, and that pass^8 was below 25% in the retail domain. The paper dates from 2024 and the models it tested are old, but the point stands: one successful run does not show reliability.

### What about public benchmarks like GAIA and SWE-bench?

Public benchmarks tell you how a model or scaffold compares on a fixed task set. They do not tell you whether your agent handles your users' tasks. [GAIA](https://arxiv.org/abs/2311.12983) poses real-world questions that need reasoning, web browsing, and tool use. SWE-bench grades coding agents on real GitHub issues. Use them to pick a starting model, then build your own task set for the product, because that set is what you will run on every change.

Benchmarks also saturate. [Anthropic reports](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents) that SWE-bench Verified scores started at 30% and that frontier models were nearing saturation above 80%. An eval at 100% still catches regressions but gives no signal for improvement.

## Which methods can you use to grade an agent?

Use three grader types and combine them: code-based graders for anything you can verify, model-based graders for subjective quality, and human graders to check the other two. Anthropic recommends choosing deterministic graders where possible, LLM graders where necessary, and human graders judiciously.

| Grader      | Typical checks                                                                                   | Strengths                                   | Weaknesses                                                      |
| ----------- | ------------------------------------------------------------------------------------------------ | ------------------------------------------- | --------------------------------------------------------------- |
| Code-based  | Exact or regex match, tests pass, outcome state, tool names and arguments, token and turn counts | Fast, cheap, objective, reproducible        | Brittle to valid variations, weak on subjective tasks           |
| Model-based | Rubric scoring, natural-language assertions, pairwise comparison, reference-based checks         | Flexible, handles open-ended output         | Non-deterministic, costs more, needs calibration against humans |
| Human       | Expert review, spot-check sampling, A/B tests                                                    | Gold standard, calibrates the model graders | Expensive and slow                                              |

The table follows the same taxonomy. Two further choices cut across it.

**Offline versus online.** Offline evaluation runs the agent on a fixed dataset before release, in CI or on each model upgrade. Online evaluation scores real traffic after release. The advice is to combine automated evals for fast iteration, production monitoring for ground truth, and periodic human review for calibration. Our page on [evaluating agents with production traces](/articles/evaluate-ai-agent-production-traces) covers the online half in depth.

**Single-turn versus multi-turn.** A support or coding agent often holds a conversation. Score whole conversations for completeness and user frustration, not only each reply. When you have no real conversations yet, a user simulator can play the other side, as in our post on [multi-turn evaluation](/blog/multiturn-evaluation).

## How do you evaluate an AI agent step by step?

Build a task set from real failures, instrument the agent, write graders, run each task several times, and read the transcripts. The steps below are enough for a first version.

1. **Collect 20 to 50 tasks.** Anthropic suggests starting with what you already test by hand and with user-reported failures, then prioritizing by user impact. A small set is enough to start.
2. **Write unambiguous tasks.** A good task is one where two domain experts would reach the same pass/fail verdict. Include cases where the agent should act and cases where it should not, so you do not reward an agent that calls a tool on every request.
3. **Trace the agent.** Record each model call and tool call so graders can read the path. Without traces, you can grade only the final answer.
4. **Add graders.** Start with one code check on the outcome, one on tool use, and one LLM judge for quality.
5. **Run several trials per task.** Compute pass rate and pass^k, not a single run.
6. **Read the transcripts of failures.** Anthropic says you will not know whether graders work unless you read transcripts and grades from many trials.
7. **Turn each real failure into a new task.** The suite then grows with your product.

### What does this look like in MLflow?

The example below grades a toy agent with three code scorers: whether the answer is right, whether the expected tool ran, and how many tool calls were made. It needs no LLM key. We ran it on MLflow 3.19.0, and the final `print` shows a dict with `task_success/mean`, `tool_call_count/mean`, and `used_expected_tool/mean`, each 1.0 for this one-task dataset.

```python
import mlflow
from mlflow.entities import Feedback, SpanType
from mlflow.genai import scorer

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("agent-eval-demo")


@mlflow.trace(span_type=SpanType.TOOL)
def lookup_order(order_id: str) -> dict:
    return {"order_id": order_id, "status": "shipped"}


@mlflow.trace(span_type=SpanType.AGENT)
def agent(question: str) -> str:
    order = lookup_order("A-1042")
    return f"Order {order['order_id']} is {order['status']}."


dataset = [
    {
        "inputs": {"question": "Where is order A-1042?"},
        "expectations": {"answer": "shipped", "tool": "lookup_order"},
    },
]


@scorer
def task_success(outputs, expectations) -> bool:
    return expectations["answer"] in outputs


@scorer
def used_expected_tool(trace, expectations) -> bool:
    tools = [s.name for s in trace.search_spans(span_type=SpanType.TOOL)]
    return expectations["tool"] in tools


@scorer
def tool_call_count(trace) -> Feedback:
    return Feedback(value=len(trace.search_spans(span_type=SpanType.TOOL)))


results = mlflow.genai.evaluate(
    data=dataset,
    predict_fn=agent,
    scorers=[task_success, used_expected_tool, tool_call_count],
)
print(results.metrics)
```

A scorer can request `inputs`, `outputs`, `expectations`, and `trace`, per the [custom scorer docs](https://mlflow.org/docs/latest/genai/eval-monitor/scorers/custom/). The `trace` argument is a full trace with all spans, which is how a code check can look at tools, latency, and intermediate steps. Open the MLflow UI to see each trace next to its scores.

For the parts code cannot judge, add built-in LLM judges. These need a judge model, so set `model=` or the provider key MLflow expects.

```python
from mlflow.genai.scorers import Guidelines, ToolCallCorrectness, ToolCallEfficiency

results = mlflow.genai.evaluate(
    data=dataset,
    predict_fn=agent,
    scorers=[
        task_success,
        ToolCallCorrectness(),
        ToolCallEfficiency(),
        Guidelines(name="polite", guidelines="The reply must be polite and brief."),
    ],
)
```

The [agent evaluation docs](https://mlflow.org/docs/latest/genai/eval-monitor/running-evaluation/agents/) describe `ToolCallCorrectness` as checking whether tool calls and arguments are correct for the user query, and `ToolCallEfficiency` as checking for redundant calls. The docs say both analyze traces for tool usage but do not specify a required span format, so test them on your own traces first.

### How do you compute pass^k from repeated trials?

Run each task n times, count the successes c, and use the estimator from the τ-bench paper: pass^k is the average over tasks of C(c, k) divided by C(n, k). It needs n of at least k. This is plain Python, with no tool required.

```python
from math import comb


def pass_hat_k(results, k):
    """results: one (successes, trials) pair per task."""
    return sum(comb(c, k) / comb(n, k) for c, n in results) / len(results)


tasks = [(8, 8), (6, 8), (4, 8), (8, 8)]
print(pass_hat_k(tasks, 1))  # 0.8125
print(pass_hat_k(tasks, 4))  # 0.557...
```

With these made-up counts, the [τ-bench estimator](https://arxiv.org/abs/2406.12045) gives 81% for single attempts but only about 56% for four in a row. That gap is the reliability problem a single-run score hides.

## Which tools can you use to evaluate AI agents?

Four options cover most needs: MLflow, Langfuse, and DeepEval are open source, and Arize Phoenix is source-available. They overlap on LLM-as-a-judge evaluation and differ on license, whether they are a platform or a library, and how much they store.

MLflow is listed first because the authors of this page maintain it as part of their work at Databricks. The order is not a ranking. Each tool is checked on the same criteria: license, what it grades, how it handles traces, and what you have to run. License and capability claims come from each project's repository and documentation, checked on 2026-12-22.

| Tool          | License                                | What it is                              | Agent grading features named in its docs                                                  | What you run                      |
| ------------- | -------------------------------------- | --------------------------------------- | ----------------------------------------------------------------------------------------- | --------------------------------- |
| MLflow        | Apache-2.0                             | Open-source AI engineering platform     | Datasets, code and LLM scorers, tool-call judges, conversation simulation, human feedback | MLflow server or local Python     |
| Langfuse      | MIT outside `ee/` directories          | Open-source observability platform      | Online and offline evaluation, LLM-as-a-judge, datasets, experiments, CI use              | Langfuse server or Langfuse Cloud |
| Arize Phoenix | Elastic License 2.0 (source-available) | Source-available tracing and evaluation | Evaluators, human annotation, user feedback, datasets, experiments                        | Phoenix server                    |
| DeepEval      | Apache-2.0                             | Pytest-style evaluation library         | Task completion, step efficiency, tool and argument correctness, plan adherence           | Library in your test runner       |

### MLflow

MLflow is an Apache-2.0 [open-source platform](https://github.com/mlflow/mlflow) whose [evaluation docs](https://mlflow.org/docs/latest/genai/eval-monitor/) describe dataset management, human feedback, LLM-as-a-judge scorers, systematic evaluation, and production monitoring. An evaluation has three parts: a dataset, scorers, and a predict function.

- **Graders.** Built-in LLM judges such as `Correctness` and `Guidelines`, custom judges, and custom code-based scorers, per the [scorer docs](https://mlflow.org/docs/latest/genai/eval-monitor/scorers/).
- **Agent features.** Tool-call judges that read traces, and conversation simulation with `ConversationSimulator` for multi-turn agents, per the agent evaluation docs.
- **Humans.** Feedback attaches to traces with the user and timestamp recorded, which supports calibrating judges.
- **Trade-offs.** You run a tracking server to keep results, and LLM judges need a judge model and its cost. Check the [MLflow docs](https://mlflow.org/docs/latest/genai/eval-monitor/) for the current feature list before you commit.

### Langfuse

[Langfuse](https://langfuse.com/docs/evaluation/overview) is an open-source platform for LLM observability and evaluation. Its evaluation overview describes scoring production traffic, turning examples into datasets, running experiments to compare changes, and judging results with manual or automated evaluators. It covers both online and offline evaluation, including regression checks in CI.

- **Graders.** Manual and automated evaluators, including LLM-as-a-judge, per the evaluation overview.
- **Agent features.** Its tracing groups agents and sessions. The evaluation overview does not name agent-specific metrics, so check the docs for tool-call scoring.
- **License.** The [repository license](https://github.com/langfuse/langfuse/blob/main/LICENSE) is MIT, except content under the `ee/` directories, which has its own license.
- **Trade-offs.** Self-hosting means running its server components, and enterprise directories carry a separate license.

### Arize Phoenix

[Phoenix](https://github.com/Arize-ai/phoenix) describes itself as an "open-source platform" to trace, evaluate, and improve AI agents. Its README outlines a loop: trace each run, score it with evaluators, human annotation, and user feedback, save failures as dataset examples, and run experiments on changes.

- **Graders.** Evaluators, human annotation, and user feedback, per the README.
- **Agent features.** Tracing built for agent runs, with experiments to compare agent versions on saved failures.
- **License.** [Elastic License 2.0](https://github.com/Arize-ai/phoenix/blob/main/LICENSE), which is source-available. Read its terms if you plan to offer the software as a hosted service.
- **Trade-offs.** It is a server to run, and the Elastic license is not an OSI open-source license.

### DeepEval

[DeepEval](https://github.com/confident-ai/deepeval) is an Apache-2.0 LLM evaluation framework that works like pytest. Its README says it can evaluate complete agent trajectories and individual steps such as LLM calls, tool use, and retrieval.

- **Graders.** LLM-as-a-judge metrics. The [Task Completion metric](https://deepeval.com/docs/metrics-task-completion) analyzes the agent's full trace to determine task success, and DeepEval also documents [Step Efficiency](https://deepeval.com/docs/metrics-step-efficiency), [Tool Correctness](https://deepeval.com/docs/metrics-tool-correctness), [Argument Correctness](https://deepeval.com/docs/metrics-argument-correctness), and [Plan Adherence](https://deepeval.com/docs/metrics-plan-adherence) metrics.
- **Agent features.** Trajectory-based and component-level evals, with unit testing in CI/CD.
- **Trade-offs.** It is a library, not a platform, so you decide where results and traces are stored. Its trace-based metrics need tracing set up first, per the Task Completion docs.

Hosted platforms such as Braintrust and LangSmith also offer agent evaluation, and Anthropic's guide lists them alongside the open-source tools. This page covers open-source options only. Our [comparison of agent evaluation frameworks](/top-5-agent-evaluation-frameworks) and the [overview of agent evaluation frameworks](/articles/ai-agent-evaluations-a-developers-practical-guide) go wider.

### Which tool should you pick?

Pick by the problem you have today, and expect to combine tools. Anthropic notes that many teams combine tools, build their own harness, or start with simple scripts, and that a framework is only as good as the tasks you run through it.

- **You want a pytest-style check in CI:** DeepEval is a library you add to a test suite.
- **You already run tracing and want evaluation beside it:** Langfuse or Phoenix are built around that loop.
- **You want traces, scorers, datasets, human feedback, and simulation in one open-source platform:** MLflow covers those in one project.
- **You need an Apache-2.0 or MIT-style license with no hosting limits:** check each license file against how you plan to deploy.

## How does this look for different kinds of agents?

The right metrics depend on what the agent does. Anthropic's guide gives patterns for three common types, and the same split works for most teams.

- **Coding agent.** Grade with tests: does the code run and do the tests pass? Anthropic notes that deterministic graders suit coding agents, and that a rubric-based LLM grader can assess code quality on top. Track steps and tokens to see which changes make runs more expensive.
- **Customer support agent.** The outcome is often a database state, such as a refund row, which code can check. Add an LLM judge for tone and a conversation-level judge for whether the user's request was completed. Report pass^k, because a customer sees every failure.
- **Research agent.** Quality is subjective, so Anthropic suggests combining grader types: groundedness checks that claims are supported by retrieved sources, coverage checks for key facts, and source-quality checks. Calibrate the LLM rubrics often against expert human judgment.

## What mistakes make agent evaluations misleading?

Most bad evals fail for the same few reasons. Check your setup against this list before you trust a score.

- **Grading only the final answer.** You miss wrong tool calls that happened to produce a plausible reply. Grade the path too.
- **Running each task once.** One trial hides inconsistency. Run several and report pass^k.
- **One-sided task sets.** If you test only cases where the agent should act, you reward an agent that always acts. Include cases where it should refuse or stay silent.
- **Unfair graders.** Anthropic's guide gives two examples: a benchmark that penalized models for following the instructions, and a grader that rejected "96.12" when the expected answer was "96.124991...". Read failed transcripts to find these.
- **Trusting an uncalibrated judge.** An LLM judge needs checking against human labels. The MT-Bench paper, [Judging LLM-as-a-Judge](https://arxiv.org/abs/2306.05685), found that strong judges like GPT-4 reach over 80% agreement with human preferences, and also lists position, verbosity, and self-enhancement biases.
- **Reading scores without reading transcripts.** Do not take eval scores at face value until someone has read some transcripts.
- **Leaving the suite to rot.** Add new tasks from real failures, and retire or harden tasks once the agent passes all of them.

## When is a platform the wrong choice?

If you have fewer than 20 tasks and one engineer, a script with a few asserts is enough, and a platform adds setup you do not need yet. Teams often start with simple evaluation scripts. A platform pays off when several people compare runs, when you need stored traces to debug failures, or when you score live traffic.

For MLflow specifically, the cost is a server to run and keep, and judge calls that cost money. If your team needs a hosted service with a vendor support contract, compare hosted options as well.

## FAQ

### How do you evaluate the performance of an AI agent?

Define realistic tasks with clear success criteria, run the agent on each task several times, and grade the outcome and the steps. Combine code checks, LLM judges, and human review. Track task success, tool use, reliability across trials, and cost per task, and add each real failure as a new task.

### What metrics are used to evaluate AI agents?

Common metrics are task success rate, tool-call correctness, redundant calls, pass@k and pass^k across repeated trials, token use, latency, and cost per task. For conversational agents, add conversation completeness and user frustration. Pick a few that match what your users care about.

### What is the difference between pass@k and pass^k?

pass@k is the chance of at least one success in k attempts, so it rises with k. pass^k is the chance that all k attempts succeed, so it falls as k rises. Use pass^k for agents where users expect consistent behavior, and pass@k where one good attempt is enough.

### How do you evaluate an AI agent's tool use?

Check the trace. A code check can confirm that the expected tool ran, and an LLM judge can judge whether the arguments fit the request and whether any call was redundant. In MLflow, `ToolCallCorrectness` and `ToolCallEfficiency` do this from the trace, and DeepEval has Tool Correctness and Argument Correctness metrics.

### Should I use an LLM as a judge for agent evaluation?

Use one for qualities code cannot check, such as tone, helpfulness, or whether a whole conversation met the user's goal. Do not use one where a code check works. Calibrate every judge against human labels, and re-check it when you change the judge model or prompt.

### How many tasks do I need to evaluate an agent?

There is no fixed number. Start with 20 to 50 tasks drawn from your own manual tests and real user failures, then grow the set as you find new failures. Quality matters more than count: each task should have an unambiguous pass/fail verdict.

### Can I evaluate an agent without a dedicated platform?

Yes. A script that runs tasks, checks outcomes with code, and prints pass rates is a valid start. Add a platform when you need stored traces, shared dashboards, or scoring of production traffic.

### What is the best open-source tool to evaluate AI agents?

It depends on what you need. DeepEval fits pytest-style CI checks, Langfuse and Phoenix pair tracing with evaluation, and MLflow combines traces, scorers, datasets, and human feedback in one Apache-2.0 project. Check license terms against your deployment, and test two tools on the same 20 tasks before you commit.

## Next step

This week, write down 20 tasks from your own failures and run the code example above on them with your agent in place of the toy one. Run each task five times, then read the transcripts of every failure. When you want to go further, follow the [MLflow guide to evaluating agents](https://mlflow.org/docs/latest/genai/eval-monitor/running-evaluation/agents/), or read how to [continuously score production traffic](/articles/evaluate-ai-agent-production-traces). For the wider toolkit, see [LLM and agent evaluation in MLflow](/llm-evaluation).

## Sources

Every external claim in this guide comes from one of these sources.

- [Demystifying evals for AI agents](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents), Anthropic Engineering, January 9, 2026
- [τ-bench: A Benchmark for Tool-Agent-User Interaction in Real-World Domains](https://arxiv.org/abs/2406.12045), Yao et al., 2024
- [GAIA: a benchmark for General AI Assistants](https://arxiv.org/abs/2311.12983), Mialon et al., 2023
- [SWE-bench: Can Language Models Resolve Real-World GitHub Issues?](https://arxiv.org/abs/2310.06770), Jimenez et al., 2023
- [Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena](https://arxiv.org/abs/2306.05685), Zheng et al., 2023
- [MLflow evaluation documentation](https://mlflow.org/docs/latest/genai/eval-monitor/) and [repository](https://github.com/mlflow/mlflow)
- [Langfuse evaluation overview](https://langfuse.com/docs/evaluation/overview) and [LICENSE](https://github.com/langfuse/langfuse/blob/main/LICENSE)
- [Arize Phoenix README](https://github.com/Arize-ai/phoenix) and [LICENSE](https://github.com/Arize-ai/phoenix/blob/main/LICENSE)
- [DeepEval README](https://github.com/confident-ai/deepeval) and [Task Completion docs](https://deepeval.com/docs/metrics-task-completion)
