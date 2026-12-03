---
title: "Can You Trust LLM-as-a-Judge Evaluations? Bias, Calibration and Human Alignment"
description: "Can you trust LLM-as-a-judge evaluations? Yes, once a judge agrees with human labels on your data. How to measure that, test for known biases, and align the judge."
slug: when-can-an-llm-judge-another-llms-output
tags:
  [
    llm-as-a-judge,
    can you trust llm as a judge,
    llm judge bias,
    llm judge calibration,
    llm judge human alignment,
  ]
date: 2026-12-02
image: https://csuxjmfbwmkxiegfpljm.supabase.co/storage/v1/object/public/blog-images/organization-30814/1787463299136_Hands-arranging-desk-items-for-AI-evaluation.jpeg
---

![Hands arranging desk items for AI evaluation](https://csuxjmfbwmkxiegfpljm.supabase.co/storage/v1/object/public/blog-images/organization-30814/1787463299136_Hands-arranging-desk-items-for-AI-evaluation.jpeg)

You can trust an LLM-as-a-judge evaluation only after you have checked it against human labels on your own data. A judge that agrees with your domain experts at a chance-corrected level you accept, survives position-swap and length tests, and gets re-checked after every judge or rubric change is trustworthy for that task. A judge you never measured is a second model whose errors you cannot see.

I keep getting this question from teams who just wired a judge into CI and now see a quality score on every pull request. The score looks precise. Whether it means anything depends on a few checks that take an afternoon, and most teams skip them.

## How well do LLM judges agree with humans?

On general chat quality, strong judges agree with people about as often as people agree with each other. The MT-Bench and Chatbot Arena study found that GPT-4 as a judge reached [over 80% agreement with human preferences](https://arxiv.org/abs/2306.05685), about the same level seen between human raters.

That result is the reason LLM judges caught on. It is also easy to over-read. It covers pairwise preference on general chat, with a strong judge, on that benchmark's questions. Your task is different: a policy check for a support bot, groundedness for a RAG app, or tool-call correctness for an agent. Agreement on your task is something you measure, not something you inherit from a paper.

## What biases make LLM judges unreliable?

Four biases show up again and again, and each has a cheap test.

| Bias            | What happens                                                     | How to test it                                                    |
| --------------- | ---------------------------------------------------------------- | ----------------------------------------------------------------- |
| Position bias   | In pairwise judging, the judge favors the first or second answer | Run every pair twice with the order swapped; count verdict flips  |
| Verbosity bias  | Longer answers score higher with no gain in quality              | Check whether score correlates with length on a human-labeled set |
| Self-preference | A judge scores its own model family's outputs higher             | Compare against a judge from a different model family             |
| Format bias     | Markdown headers and bullets score higher than plain text        | Score the same answer in both formats                             |

The MT-Bench study documented position, verbosity, and self-enhancement bias. A later paper showed that [LLM evaluators recognize and favor their own generations](https://arxiv.org/abs/2404.13076), and that the strength of self-preference tracks how well the model recognizes its own text. A [practitioner field guide](https://kraghavan.ca/llm-infrastructure/evaluation/2026/07/25/llm-as-a-judge-field-guide.html) reports that verbosity bias varies by judge family, and cites a 2026 analysis where the preference for markdown formatting was about 20 times larger than position bias. Mitigations for format bias are still new.

There is also an adversarial risk: text inside the evaluated output can try to steer the judge. If the content you score comes from users or the web, treat it as untrusted input to the judge.

## How do you check whether a judge is trustworthy?

Build a small human-labeled set, measure agreement with a chance-corrected statistic, and fix the judge until agreement is good enough for the decision it drives.

1. **Sample 30 to 100 real examples.** Take them from production traces or your eval set, and include hard and borderline cases, not only easy ones. The [Hugging Face judge cookbook](https://huggingface.co/learn/cookbook/llm_judge) treats about 30 labeled examples as a workable start for a first calibration.
2. **Have two people label them independently**, using the exact rubric the judge will use. Where they disagree, your rubric is ambiguous. Fix the rubric before you blame the judge.
3. **Run the judge and measure agreement.** Use Cohen's kappa for two raters, or Krippendorff's alpha for more raters or ordinal scales. Raw percent agreement overstates reliability when most examples fall in one class. On the commonly used [Landis and Koch scale](https://en.wikipedia.org/wiki/Cohen%27s_kappa#Interpreting_magnitude), kappa from 0.61 to 0.80 is "substantial". The scale is a convention, not a universal rule.
4. **Run the bias tests** from the table above.
5. **Decide what the judge may do.** A judge with substantial agreement can gate CI or drive dashboards. A weaker judge can still triage: it picks which traces a human reads first.

For a full calibration walk-through with confidence intervals, see [LLM judge calibration](/articles/llm-judge-calibration). For consistency checks across judge models and versions, see [fixing LLM judge consistency](/articles/judge-consistency-llm).

## How do you make a judge more trustworthy?

Most fixes are about narrowing the judge's job.

- **Use binary or small categorical outputs.** Two people agree on "did this answer quote a price, yes or no" far more often than on "rate helpfulness 1 to 10". The judge does too.
- **Split composite criteria.** One call for groundedness, one for tone, one for policy, instead of one "overall quality" score.
- **Ask for a rationale and evidence.** A short rationale with a quote from the output makes wrong verdicts easy to review.
- **Give the judge the context it needs.** A groundedness judge needs the retrieved documents. A tool-call judge needs the trace, not only the final answer.
- **Use a different model family from the app** to reduce self-preference, and pin the judge model version.
- **Align the judge with human feedback** when rubric edits stop helping. Alignment methods learn from the cases where your experts disagreed with the judge.

## How do you keep a judge trustworthy in production?

Treat the judge like code. Version the rubric, pin the judge model, and re-run the human-labeled set whenever either changes. A provider-side model update can shift scores with no change on your side.

Every few weeks, pull a fresh sample of production traces where the judge failed an output or a user rated it down, and have an expert label them. If agreement drops, update the rubric or re-align. Each corrected case also becomes a labeled regression example.

Keep humans in the loop for high-stakes decisions such as safety, legal, or medical content, whatever the kappa says. The judge speeds up review. It does not replace accountability.

## My take: trust the judge for triage first

My default is to let a new judge rank and filter before it gates anything. On day one it decides which 50 traces an engineer reads this week. Once it has matched expert labels on a few hundred real cases, it can block a deploy. Teams that skip straight to gating usually lose trust in the number the first time it fails a good release, and then they stop looking at it at all.

The caveat: for narrow, objective checks, such as "does the answer contain a URL from the allowed list", skip the judge. A code check is cheaper and never drifts.

## How does MLflow help you trust an LLM judge?

[MLflow](https://mlflow.org/llm-as-a-judge) is open source and handles the tooling side of the steps above on the same traces your app produces: running judges, storing human labels, and aligning judges. Choosing the sample, organizing two-rater labeling, and computing kappa stay with your team.

- **Built-in and custom judges.** [`make_judge`](/blog/custom-llm-judges-make-judge) creates a judge from plain-language instructions with a typed output, such as `bool` or a fixed set of labels, which keeps verdicts easy to compare with human labels.
- **Human labels on traces.** Experts and end users log feedback on the same trace the judge scored, so judge and human verdicts sit side by side.
- **Alignment from feedback.** A judge can be aligned with that feedback through `judge.align(...)`. [MemAlign](/blog/memalign) is one alignment optimizer, experimental in MLflow, so its API may change. It learns guidelines and examples from natural-language feedback, and you can remove what it learned from outdated feedback.
- **Other judge models to compare.** You can test different judge models against your human labels on cost, latency, and quality. For example, [this comparison](/blog/jev-llm-judge) tests Jev, a proprietary judge model from TypeSafe, against general-purpose LLM judges.

## FAQ

### Can you trust LLM-as-a-judge evaluations?

Yes, for a specific task, once you have measured that the judge agrees with human labels on your own data and passes basic bias tests. Without that check, a judge score is unverified. Re-check after any change to the judge model or rubric.

### How accurate are LLM judges compared to humans?

On general chat preference, the [MT-Bench study](https://arxiv.org/abs/2306.05685) found that GPT-4 as a judge agreed with humans over 80% of the time, about the same as humans agree with each other. Accuracy on your task can be higher or much lower, so measure it on a labeled sample.

### What are the main biases of LLM-as-a-judge?

The best documented are position bias in pairwise comparisons, verbosity bias toward longer answers, self-preference toward the judge's own model family, and format bias toward markdown structure. Each can be tested with swapped orders, length checks, a different-family judge, and format variants.

### How many human labels do I need to validate an LLM judge?

About 30 labeled examples is a workable start for spotting rubric problems. Use 100 or more, including hard cases, before letting a judge gate releases, and refresh the set from production traffic over time.

### How do you align an LLM judge with human judgment?

Collect expert feedback on the cases the judge scored, especially where the expert disagrees, then rewrite the rubric or use an alignment optimizer that learns from that feedback. Re-measure agreement on a held-out labeled set after each change.

## Sources

- [Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena (arXiv:2306.05685)](https://arxiv.org/abs/2306.05685)
- [LLM Evaluators Recognize and Favor Their Own Generations (arXiv:2404.13076)](https://arxiv.org/abs/2404.13076)
- [Using LLM-as-a-judge for an automated and versatile evaluation, Hugging Face](https://huggingface.co/learn/cookbook/llm_judge)
- [MLflow judge alignment documentation](https://mlflow.org/docs/latest/genai/eval-monitor/scorers/llm-judge/alignment/)

## Related reading

- [LLM judge calibration](/articles/llm-judge-calibration)
- [Fix LLM judge consistency](/articles/judge-consistency-llm)
- [MemAlign: building better LLM judges from human feedback](/blog/memalign)
