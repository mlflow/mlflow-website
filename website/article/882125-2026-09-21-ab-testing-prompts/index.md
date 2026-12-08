---
title: "How to Test Prompt Changes Before Shipping Them to Production"
description: "How to test prompt changes before production: version the prompt, run old and new versions on the same inputs, compare with a paired test, gate in CI, then promote with an alias."
slug: ab-testing-prompts
tags:
  [
    how to test prompt changes,
    prompt testing before production,
    prompt a/b testing,
    prompt regression testing,
    prompt versioning,
    paired evaluation,
    llm prompt evaluation,
    mlflow prompt registry,
  ]
date: 2026-12-08
image: https://csuxjmfbwmkxiegfpljm.supabase.co/storage/v1/object/public/blog-images/organization-30814/1789989214085_Engineer-reviewing-paired-prompt-evaluation-results.jpeg
---

![Engineer reviewing paired prompt evaluation results](https://csuxjmfbwmkxiegfpljm.supabase.co/storage/v1/object/public/blog-images/organization-30814/1789989214085_Engineer-reviewing-paired-prompt-evaluation-results.jpeg)

To test a prompt change before it reaches production, save the new prompt as its own immutable version, run the old and new versions over the same fixed set of inputs, score both with the same scorers, and compare the two runs row by row. Ship only if the new version is better on the metric you care about and no guard rail got worse. Promote it by moving an alias, so a rollback is one more alias move.

This page walks through that loop with MLflow, an open-source platform a project of the Linux Foundation. The method itself works with any prompt registry and any eval tool. The code uses MLflow because this site is MLflow's, and the sources are listed at the end.

---

> **TL;DR:**
>
> - Treat each prompt edit as a new immutable version with a commit message. Never edit a live prompt in place.
> - Run the old and new versions on the same inputs, with the same scorers, and compare the runs as pairs. A 3-point gain between two means is often just noise.
> - Turn every failure you have already seen into a regression test and run it in CI.
> - Promote with an alias such as `production`. Test with pinned versions, not `@latest`.
> - Online canary traffic is a second gate after the offline one, not a replacement for it.

---

## Table of Contents

- [What does it mean to test a prompt change?](#what-does-it-mean-to-test-a-prompt-change)
- [Step 1: How do you version the prompt change?](#step-1-how-do-you-version-the-prompt-change)
- [Step 2: What should the test set and scorers be?](#step-2-what-should-the-test-set-and-scorers-be)
- [Step 3: How do you run old and new on the same inputs?](#step-3-how-do-you-run-old-and-new-on-the-same-inputs)
- [Step 4: How do you know the difference is real?](#step-4-how-do-you-know-the-difference-is-real)
- [Step 5: How do you gate prompt changes in CI?](#step-5-how-do-you-gate-prompt-changes-in-ci)
- [Step 6: How do you promote and roll back?](#step-6-how-do-you-promote-and-roll-back)
- [Is an online A/B test or canary still needed?](#is-an-online-ab-test-or-canary-still-needed)
- [Pre-ship checklist](#pre-ship-checklist)
- [Common mistakes](#common-mistakes)
- [Sources](#sources)
- [FAQ](#faq)

## What does it mean to test a prompt change?

A prompt edit changes behavior across every input, not only the one you were looking at. A line that fixes one answer can make another worse, and reading five outputs will not show you that. Testing a prompt change means measuring both versions on the same inputs before any user sees the new one.

You need four things. A versioned prompt, so "old" and "new" are fixed things you can name. A test set that looks like real traffic. Scorers that turn each output into a number or a pass/fail. And a comparison that says whether the difference is bigger than noise.

You do not need all of this for a typo or a whitespace fix. The loop earns its cost when inputs vary a lot, quality is measurable, and a bad prompt is slow or costly to roll back. Support bots, extraction pipelines, and agents are typical examples.

## Step 1: How do you version the prompt change?

Register each change as a new version in a prompt registry. In the [MLflow Prompt Registry](https://mlflow.org/docs/latest/genai/prompt-registry/manage-prompt-lifecycles-with-aliases/), versions are immutable once created, each can carry a commit message, and the UI shows a side-by-side comparison of two versions under the **Compare** tab.

```python
import mlflow

mlflow.genai.register_prompt(
    name="qa_prompt",
    template=[
        {"role": "system", "content": "You are a helpful assistant. Answer the question."},
        {"role": "user", "content": "Question: {{question}}"},
    ],
    commit_message="Initial prompt",
)

mlflow.genai.register_prompt(
    name="qa_prompt",
    template=[
        {
            "role": "system",
            "content": "You are a helpful assistant. Answer the question in three sentences.",
        },
        {"role": "user", "content": "Question: {{question}}"},
    ],
    commit_message="Cap answers at three sentences",
)
```

Change one thing per version. If you change the prompt and the model together, you cannot say which one moved the score. For a review process around the text diff itself, see [Prompt Diffing: How to Review a Prompt Change](https://mlflow.org/articles/prompt-diffing). For the wider versioning workflow, see [Prompt Version Control for Developers](https://mlflow.org/articles/prompt-version-control).

## Step 2: What should the test set and scorers be?

Build the test set from real inputs, including the ugly ones: long questions, empty fields, off-topic requests, and cases that failed before. In MLflow an evaluation dataset is a list of records with `inputs`, optional `expectations`, and optional `tags`. The `tags` field is a place to record topic or customer segment.

Pick one primary metric and a few guard rails before you run anything. Writing the thresholds down first makes it harder to tune them after you see the result.

| Scorer type            | Use it for                               | MLflow example                         |
| ---------------------- | ---------------------------------------- | -------------------------------------- |
| Code check             | Format, schema, length, keyword coverage | A function decorated with `@scorer`    |
| LLM judge on a rule    | Tone, conciseness, policy                | `Guidelines(name=..., guidelines=...)` |
| LLM judge vs. expected | Correctness against a reference answer   | `Correctness()`                        |
| Human review           | Calibrating judges, high-stakes changes  | Feedback logged on traces              |

LLM judges can be wrong or inconsistent, so check a judge against human labels before you trust it. [Prompt Testing: Cohen's Kappa Catches Unreliable LLM Judges](https://mlflow.org/articles/prompt-testing) covers how.

## Step 3: How do you run old and new on the same inputs?

Wrap the prompt in a prediction function that loads an exact version, then call `mlflow.genai.evaluate` once per version with the same data and scorers. Pin the version in the URI. The `@latest` alias moves every time you register a new version, so a test that uses it changes under you.

```python
import mlflow
from mlflow.genai.scorers import Guidelines
from openai import OpenAI

client = OpenAI()


def make_predict_fn(prompt_uri):
    @mlflow.trace
    def predict_fn(question: str) -> str:
        prompt = mlflow.genai.load_prompt(prompt_uri)
        response = client.chat.completions.create(
            model="gpt-4.1-mini", messages=prompt.format(question=question)
        )
        return response.choices[0].message.content

    return predict_fn


eval_dataset = [
    {"inputs": {"question": "What causes rain?"}, "tags": {"topic": "weather"}},
    {"inputs": {"question": "How do vaccines work?"}, "tags": {"topic": "medicine"}},
    # ... real inputs from your traffic
]
scorers = [
    Guidelines(name="is_concise", guidelines="The response should be concise and to the point."),
    Guidelines(name="is_professional", guidelines="The response should be in professional tone."),
]

baseline = mlflow.genai.evaluate(
    data=eval_dataset, predict_fn=make_predict_fn("prompts:/qa_prompt/1"), scorers=scorers
)
candidate = mlflow.genai.evaluate(
    data=eval_dataset, predict_fn=make_predict_fn("prompts:/qa_prompt/2"), scorers=scorers
)
```

Each run is logged to the tracking server with a trace per row, so you can open any row and read the actual output. MLflow's [prompt evaluation guide](https://mlflow.org/docs/latest/genai/eval-monitor/running-evaluation/prompts/) also shows the UI comparison view: open one run and pick another from the dropdown to see per-scorer changes. In the guide's example, one scorer improved 33% while another dropped 11%. That is why you read both the aggregate and the rows.

## Step 4: How do you know the difference is real?

Comparing two averages hides noise. MLflow's docs say a 3-point gain is often within run-to-run variation for LLM judges and evaluation sets of a few hundred rows. Because both runs see the same inputs, you can pair the rows and test the per-row differences, which has far more statistical power than comparing two independent means.

`mlflow.genai.compare_evaluations` does this. It is [experimental as of MLflow 3.18.0](https://mlflow.org/docs/latest/genai/eval-monitor/comparing-evaluation-runs/), so it needs MLflow 3.18.0 or later (`pip install 'mlflow>=3.18'`) and its API may change.

```python
result = mlflow.genai.compare_evaluations(
    candidate_run_id=candidate.run_id,
    baseline_run_id=baseline.run_id,
)
print(result.summary())
```

The summary has one row per scorer with the mean paired difference, a BCa bootstrap confidence interval (95% by default), a p-value, and an effect size. Per the [comparison docs](https://mlflow.org/docs/latest/genai/eval-monitor/comparing-evaluation-runs/), it uses McNemar's test when every paired value is 0 or 1, and a Wilcoxon signed-rank test otherwise. A scorer with fewer than 6 paired rows gets no statistics at all.

Read the result like this:

| What you see                                | What it means                                | What to do                              |
| ------------------------------------------- | -------------------------------------------- | --------------------------------------- |
| Interval excludes 0, p below your threshold | Improvement is unlikely to be chance         | Check guard rails, then promote         |
| Interval spans 0                            | Not established, not the same as "no change" | Add inputs or redesign the change       |
| Primary up, guard rail down                 | A trade-off, not a win                       | Decide on the trade-off before shipping |

Two cautions from the same docs. Run an A/A comparison first, evaluating the same prompt twice, to see how much difference pure noise produces on your data. And no correction is applied across scorers, so gate on the few you chose in advance.

## Step 5: How do you gate prompt changes in CI?

Two kinds of test belong in CI. One is a regression test for each failure you have already seen. The other is a gate that the new version beats the old one.

MLflow supports the first as plain pytest. Mark a function with `@mlflow.test`, call `mlflow.genai.evaluate`, and assert on `result.passed`. The [regression testing guide](https://mlflow.org/docs/latest/genai/eval-monitor/regression-testing/) enables the plugin with `addopts = ["-p", "mlflow.pytest.plugin"]` in `pyproject.toml`.

```python
import mlflow
from mlflow.genai.scorers import Guidelines


# `agent` is a pytest fixture you define that returns your application
@mlflow.test
def test_answers_concisely_in_english(agent):
    result = mlflow.genai.evaluate(
        predict_fn=agent.invoke,
        data=[{"inputs": {"question": "What are your support hours?"}}],
        scorers=[
            Guidelines(name="is_english", guidelines="The answer must be written in English."),
            Guidelines(name="is_concise", guidelines="The answer must be a single sentence."),
        ],
    )
    assert result.passed, result.reason
```

For the second, `compare_evaluations` returns an object with `assert_improved`, which raises unless every listed scorer moved in its better direction with `p_value < alpha`.

```python
def test_candidate_beats_baseline():
    # candidate and baseline are the results from Step 3
    result = mlflow.genai.compare_evaluations(
        candidate_run_id=candidate.run_id, baseline_run_id=baseline.run_id
    )
    result.assert_improved(scorers=["is_concise"], alpha=0.05)
```

In CI, point `MLFLOW_TRACKING_URI` at a persistent server and pin the judge model with `MLFLOW_GENAI_JUDGE_DEFAULT_MODEL`, so every run is graded by the same model. A failing assertion fails the CI job. Require that job in branch protection to block the merge.

## Step 6: How do you promote and roll back?

Promote by pointing an alias at the new version. The application loads the alias, so no code deploy is needed. The registry docs suggest stage names such as `staging` and `production`.

```python
mlflow.genai.set_prompt_alias("qa_prompt", alias="production", version=2)

# In the application
prompt = mlflow.genai.load_prompt("prompts:/qa_prompt@production")
```

To roll back, set the same alias to the previous version. Versions are immutable, so version 1's template is exactly what it was.

## Is an online A/B test or canary still needed?

Often yes, for changes that matter. An offline set only covers inputs you thought of, and real traffic brings others. The offline gate is cheap and catches regressions on the inputs you thought of. The online gate checks the rest.

MLflow gives you the versions and aliases. The traffic split is application code you write. This is general practice, not an MLflow feature. One simple pattern:

1. Hash a stable ID such as `experiment_id:user_id` into a bucket, so each user always sees the same variant.
2. Start with a small share of traffic and watch guard rails (latency, cost, refusal rate) while it runs.
3. Record the prompt version on every request, so you can tell which variant produced which output.
4. Ramp up only after each stage clears the thresholds you wrote down earlier. Abort on any guard-rail regression.

Peeking at results and stopping the moment they look good inflates false wins. Decide the sample size and stop rule before you start.

## Pre-ship checklist

Run through this list before every promotion.

1. Old and new are separate immutable versions, each with a commit message.
2. Only one thing changed between them.
3. The test set uses real inputs, includes past failures, and is itself under version control.
4. Scorers and thresholds were written down before the run.
5. LLM judges were checked against human labels.
6. Both versions ran on the same inputs, and the runs were compared as pairs.
7. You read the rows where the versions disagree, not only the scores.
8. Regression tests pass in CI.
9. Promotion is an alias move, and you know which version to move it back to.

## Common mistakes

These are the failures that most often make a prompt test misleading.

- **Testing on a handful of examples.** Five outputs that look good prove very little. Use a set big enough to cover your input variety.
- **Changing the model and prompt together.** You cannot attribute the result to either.
- **Using `@latest` in a test.** The prompt under test changes when anyone registers a version.
- **Trusting an unchecked judge.** Validate it against human labels first.
- **Reading only the average.** Read the rows where versions disagree. A gain in one segment can hide a loss in another.
- **Retuning thresholds after seeing results.** That turns a test into a rubber stamp.

## Sources

- [MLflow docs: Manage Prompt Lifecycles](https://mlflow.org/docs/latest/genai/prompt-registry/manage-prompt-lifecycles-with-aliases/)
- [MLflow docs: Evaluating Prompts](https://mlflow.org/docs/latest/genai/eval-monitor/running-evaluation/prompts/)
- [MLflow docs: Comparing Evaluation Runs](https://mlflow.org/docs/latest/genai/eval-monitor/comparing-evaluation-runs/)
- [MLflow docs: Regression Testing and CI/CD](https://mlflow.org/docs/latest/genai/eval-monitor/regression-testing/)
- [MLflow docs: Use Prompts in Apps](https://mlflow.org/docs/latest/genai/prompt-registry/use-prompts-in-apps/)

## FAQ

### How do you test a prompt change before production?

Save the change as a new prompt version. Run the old and new versions over the same fixed set of realistic inputs, score both with the same scorers, and compare the two runs row by row. Ship only if the primary metric improves and no guard rail regresses.

### How many test inputs do you need?

It depends on how big a difference you need to detect. MLflow's `compare_evaluations` reports no statistics for a scorer with fewer than 6 paired rows, and its docs note that even a few hundred rows can hide a 3-point gain in noise. Cover your real input variety first, then add rows until the confidence interval is narrow enough to decide.

### Is prompt A/B testing the same as offline evaluation?

No. Offline evaluation runs both prompts on a saved set of inputs before any user sees the change. A/B testing sends live traffic to each variant. Run offline first, because it is cheap and safe, then use a small online canary for changes that matter.

### How do you roll back a bad prompt?

If production loads the prompt through an alias, point the alias back at the previous version. In MLflow, prompt versions are immutable, so the old version is unchanged.

### Does MLflow support testing prompt changes?

Yes. MLflow's Prompt Registry has immutable versions, commit messages, a UI version comparison, and aliases. `mlflow.genai.evaluate` runs scorers over a dataset, and `mlflow.genai.compare_evaluations` compares two runs with paired statistics. `@mlflow.test` runs regression tests in pytest. MLflow does not split live traffic for you.

## Recommended

- [Prompt Registry](https://mlflow.org/genai/prompt-registry)
- [LLM Evaluation](https://mlflow.org/genai/evaluations)
- [Human Feedback](https://mlflow.org/genai/human-feedback)
- [Prompt Diffing: How to Review a Prompt Change](https://mlflow.org/articles/prompt-diffing)
