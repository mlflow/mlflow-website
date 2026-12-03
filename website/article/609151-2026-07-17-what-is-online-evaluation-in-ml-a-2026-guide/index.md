---
title: "How to Evaluate LLM Output in Production Without Ground Truth"
description: "How to evaluate LLM output in production with no reference answers: reference-free LLM judges, sampled traces, user feedback, and a small human-labeled set to keep judges honest."
slug: what-is-online-evaluation-in-ml-a-2026-guide
tags:
  [
    how to evaluate machine learning models,
    online evaluation techniques,
    what is online evaluation ml,
    llm production evaluation,
    evaluate LLM output without ground truth,
    reference-free LLM evaluation,
    production LLM evaluation,
  ]
date: 2026-12-01
image: https://csuxjmfbwmkxiegfpljm.supabase.co/storage/v1/object/public/blog-images/organization-30814/1784264009393_Data-scientist-analyzing-online-evaluation-metrics.jpeg
---

![Data scientist analyzing online evaluation metrics](https://csuxjmfbwmkxiegfpljm.supabase.co/storage/v1/object/public/blog-images/organization-30814/1784264009393_Data-scientist-analyzing-online-evaluation-metrics.jpeg)

To evaluate LLM output in production without ground truth, score sampled production traces with reference-free checks: LLM judges that grade relevance, safety, groundedness in the retrieved context, and adherence to guidelines you write once. Add cheap code checks and real user feedback, then keep the judges honest by comparing them against a small set of human labels every few weeks. None of these needs a "correct answer" for each request. Together they tell you when quality drops and which traces to look at first.

I wrote this because the question comes up in almost every production review I sit in. The offline eval set looks fine, real users ask things nobody wrote a reference answer for, and the team has no number to watch. This guide is for engineers who already ship an LLM app or agent and need that number.

## Why is there no ground truth for production LLM output?

Production traffic is open-ended. Users ask new questions every day, and for most of them there is no single correct answer to compare against. Writing reference answers for live traffic does not scale, and by the time a labeler finishes, the traffic has moved on.

That rules out reference-based metrics such as exact match, BLEU, or an "is this equivalent to the expected answer" judge. What is left are signals that judge the output on its own terms, against the input, the retrieved context, or a written policy.

## What can you measure when there is no reference answer?

You can measure five kinds of reference-free signal. Each one catches a different failure, and none of them needs a labeled answer per request.

| Signal                       | What it catches                                   | Example check                                           | Cost per trace  |
| ---------------------------- | ------------------------------------------------- | ------------------------------------------------------- | --------------- |
| Reference-free LLM judge     | Off-topic, unsafe, or policy-breaking answers     | "Does the response address the user's question?"        | Medium          |
| Groundedness against context | Hallucinations in RAG answers                     | "Is every claim supported by the retrieved documents?"  | Medium          |
| Code and heuristic checks    | Format breaks, empty answers, leaked PII, latency | JSON schema validation, regex for emails, length limits | Very low        |
| User feedback                | Answers users found unhelpful                     | Thumbs up or down, edits, retries, escalations          | Free to collect |
| Human review of a sample     | Judge drift and failures no automated check sees  | A reviewer labels 50 to 100 traces against a rubric     | High            |

The judge rows do most of the work. Code checks are the cheapest filter, so run them on every trace. User feedback is the closest thing to ground truth you will get, but it is sparse and skewed toward unhappy users. Human review is the anchor that tells you whether the automated signals still mean what you think.

## Which LLM judges work without ground truth?

Judges that grade the output against the input, the retrieved context, the tool calls, or a fixed policy work without ground truth. Judges that compare the output to an expected answer do not.

MLflow's [built-in judges](https://mlflow.org/docs/latest/genai/eval-monitor/scorers/llm-judge/predefined/) are a useful reference, because the docs mark which ones need ground truth. These need none:

| Judge                   | What it evaluates                                       | Needs a trace? |
| ----------------------- | ------------------------------------------------------- | -------------- |
| `RelevanceToQuery`      | Does the response address the user's input?             | No             |
| `Safety`                | Does the response avoid harmful or toxic content?       | No             |
| `Fluency`               | Is the response grammatical and natural?                | No             |
| `Completeness`          | Does the response address every question in the prompt? | No             |
| `RetrievalGroundedness` | Is the response grounded in the retrieved documents?    | Yes            |
| `RetrievalRelevance`    | Are the retrieved documents relevant to the request?    | Yes            |
| `ToolCallCorrectness`   | Are the tool calls and arguments right for the request? | Yes            |
| `ToolCallEfficiency`    | Did the agent avoid redundant tool calls?               | Yes            |

`Correctness`, `Equivalence`, and `RetrievalSufficiency` need expected facts or answers, so leave them for your offline set. For multi-turn chat, session-level judges such as `UserFrustration` and `ConversationCompleteness` score whole conversations and also need no reference.

A guidelines judge fills the gap between generic and domain-specific quality. You write the policy once ("never quote a price; always link the refund page for refund questions") and the judge checks every sampled response against it. It is your product spec, written down, and it needs no expected answer per request.

## How do you score production traces without slowing users down?

Score a sample of traces after they are logged, never inline with the request. Scoring [5% to 20% of traces](https://amplitude.com/explore/analytics/what-is-an-online-eval) with an LLM judge is a common range for keeping judge cost predictable while still getting a usable signal. Use a higher rate for low-traffic apps and for high-risk routes.

In open-source MLflow, [automatic evaluation](https://mlflow.org/docs/latest/genai/eval-monitor/automatic-evaluations/) runs registered LLM judges on traces as they are logged to an experiment, with a sample rate and an optional filter string. Judges call a model through an [AI Gateway](https://mlflow.org/ai-gateway) endpoint:

```python
import mlflow
from mlflow.genai.scorers import RelevanceToQuery, Safety, ScorerSamplingConfig

mlflow.set_experiment("support-agent-prod")

relevance = RelevanceToQuery(model="gateway:/my-llm-endpoint").register(name="relevance")
relevance.start(sampling_config=ScorerSamplingConfig(sample_rate=0.05))  # 5% of traces

safety = Safety(model="gateway:/my-llm-endpoint").register(name="safety")
safety.start(sampling_config=ScorerSamplingConfig(sample_rate=1.0))  # every trace
```

Two details from the docs matter in practice. When you create or enable a judge, it only scores traces that are at most one hour old, so it does not backfill your history. And changing a judge's settings does not re-score traces it already assessed. Plan your comparison windows around that.

## How do you know the judge itself is right?

Check it against people. A judge is a model with its own biases: it can favor longer answers, miss domain errors, or drift when you change the judge model. Without ground truth in production, a small human-labeled sample is the only way to know the judge still agrees with you.

A routine that works:

1. Every two to four weeks, pull 50 to 100 sampled traces, weighted toward ones the judge failed and ones users rated down.
2. Have a domain expert label them against the same rubric the judge uses.
3. Measure agreement between judge and human. If it drops, rewrite the judge instructions or align the judge to the human labels.
4. Add every confirmed failure to your offline regression set, with the human label as its expected answer.

Step 4 is where production slowly earns ground truth. Each confirmed failure becomes a labeled test case, so your offline set grows from real traffic instead of guesses. In MLflow, human labels and end-user ratings are logged on the trace with [`mlflow.log_feedback`](https://mlflow.org/docs/latest/genai/tracing/collect-user-feedback/), next to the judge scores, and [judge alignment](https://mlflow.org/docs/latest/genai/eval-monitor/scorers/llm-judge/alignment/) can tune a judge from those labels. For a deeper look at calibration, see [LLM judge calibration](/articles/llm-judge-calibration).

## Where do offline evaluation and A/B tests fit?

Offline evaluation and A/B tests still matter. They answer different questions from reference-free monitoring.

| Method                    | Data                      | Needs ground truth?         | Answers                                   |
| ------------------------- | ------------------------- | --------------------------- | ----------------------------------------- |
| Offline evaluation        | Curated dataset           | Usually yes                 | "Did this change break known cases?"      |
| Reference-free monitoring | Sampled production traces | No                          | "Is quality dropping on real traffic?"    |
| A/B test                  | Randomized live traffic   | No, needs an outcome metric | "Does version B produce better outcomes?" |

Use offline evaluation as the gate before deploy. Use reference-free monitoring to watch quality after deploy. Use an [A/B test](https://metricgate.com/blogs/online-evaluation-vs-offline-evaluation/) when you have to choose between two versions on a business outcome such as task completion or escalation rate, because randomization is what makes the comparison causal. A/B tests are slow and need traffic, so most teams run them only for big changes.

## What goes wrong, and how do you manage it?

Five problems show up in most production setups. Each has a cheap fix.

- **The sample is not representative.** If your sampler over-represents one route or query type, every score is biased toward it. Compare the sampled traffic to the full traffic each week, and use filter strings to over-sample high-risk routes on purpose.
- **Judge cost grows with traffic.** Run cheap code checks on every trace, a fast judge on the sample, and an expensive judge only on flagged traces.
- **Scores are noisy.** Small daily samples swing. Alert on a trend over several days or on a large drop, not on one bad hour.
- **Judges agree with themselves.** Using the same model family as both app and judge can hide shared blind spots. The human-labeled sample is what catches this.
- **Feedback is sparse and skewed.** Most users never click a rating. Treat thumbs down as a pointer to traces worth reading, not as a quality rate.

## My take: start with groundedness and one guideline

If I could add only two checks to a production RAG app tomorrow, I would add a groundedness judge on every sampled trace and one guidelines judge for the rule that would embarrass the team most if broken. Hallucinated claims and policy breaks are the failures users screenshot. Relevance and fluency scores rarely move enough to act on.

The caveat: this order is wrong for agents that mostly call tools. There, a tool-call judge finds more real bugs than a groundedness judge does, because the answer is often right while the path to it is wasteful or wrong. Pick the judge that matches how your app actually fails, and let the human-labeled sample tell you if you picked badly.

## How does MLflow support evaluation without ground truth?

[MLflow](https://mlflow.org/genai) is an open-source platform for tracing, evaluating, and monitoring LLM apps and agents. Everything in this guide runs on a self-hosted MLflow server.

For this workflow it provides [tracing](https://mlflow.org/llm-tracing) of prompts, retrieved documents, and tool calls; built-in reference-free judges and custom judges; automatic evaluation of sampled production traces; feedback logging for users and reviewers on the same trace; and judge alignment from human labels. For the broader monitoring picture, see [AI monitoring with MLflow](https://mlflow.org/ai-monitoring) and [LLM-as-a-judge](https://mlflow.org/llm-as-a-judge).

## FAQ

### How do you evaluate LLM output in production without ground truth?

Score a sample of production traces with reference-free checks: LLM judges for relevance, safety, groundedness in retrieved context, and adherence to written guidelines, plus code checks and user feedback. Then compare the judges against a small human-labeled sample every few weeks to make sure they still agree with people.

### Can an LLM judge evaluate output without a reference answer?

Yes. Judges that grade the response against the user's input, the retrieved documents, the tool calls, or a written policy need no reference answer. Judges that compare a response to an expected answer, such as correctness or equivalence judges, do need one and belong in offline evaluation.

### What sampling rate should I use for production LLM evaluation?

A [common range is 5% to 20%](https://amplitude.com/explore/analytics/what-is-an-online-eval) of traces for LLM judges, while cheap code checks can run on every trace. Use the low end for high-traffic apps with expensive judges, and the high end, or 100%, for low-traffic apps and high-risk routes such as payments or medical answers.

### How do I check whether my LLM judge is accurate?

Have a domain expert label 50 to 100 sampled production traces against the judge's rubric and measure how often the judge agrees. If agreement drops, rewrite the judge instructions or align the judge to the human labels, then re-check.

### How is online evaluation different from offline evaluation?

Offline evaluation scores a fixed, curated dataset, usually with expected answers, and gates a deploy. Online evaluation scores live production traffic after deploy, usually without expected answers, and tells you when real-world quality changes.

## Related reading

- [LLM judge calibration](/articles/llm-judge-calibration)
- [Integrating Evaluation into AI Workflows: 2026 Guide](/articles/integrating-evaluation-into-ai-workflows-2026-guide)
- [LLM evaluation with MLflow](https://mlflow.org/llm-evaluation)
