---
title: "LLM-as-a-Judge vs BERTScore vs Fuzzy Matching: How to Evaluate LLM Output"
description: "Which method should score your LLM outputs? LLM judges, BERTScore, and fuzzy matching compared on meaning, cost, determinism, and failure modes, with MLflow code."
slug: llm-as-a-judge-vs-bertscore-fuzzy-matching
tags:
  [
    LLM-as-a-judge,
    BERTScore,
    fuzzy string matching,
    LLM evaluation metrics,
    evaluate LLM output,
    MLflow scorers,
    semantic similarity evaluation,
    LLM evaluation methods,
  ]
date: 2026-12-30
---

LLM-as-a-judge asks a model whether an output meets a rule or matches the expected facts. BERTScore measures how close an output is to a reference, using contextual embeddings. Fuzzy string matching measures how many characters or tokens two strings share. Use fuzzy matching for fixed formats, BERTScore for paraphrase against a reference, and an LLM judge when you need to know whether an answer is correct or follows a rule.

MLflow is listed first because the authors of this page maintain it. The order is not a ranking. MLflow supports LLM-judge scorers, such as `Correctness` and `Equivalence`, and code-based scorers written with the `@scorer` decorator. You can run all three methods in one evaluation.

## How do the three methods differ?

| Question                                 | LLM-as-a-judge (MLflow scorers)                                                                   | BERTScore                                                          | Fuzzy string matching                  |
| ---------------------------------------- | ------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------ | -------------------------------------- |
| What it measures                         | Whether the output meets a rule, supports expected facts, or is equivalent to the expected answer | Token-level semantic similarity between the output and a reference | Surface similarity of two strings      |
| Needs a reference answer                 | Optional. Built-in judges such as `Guidelines` and `Safety` need none                             | Yes                                                                | Yes                                    |
| Calls an LLM                             | Yes, one judge call per example                                                                   | No, but it runs a transformer model                                | No                                     |
| Deterministic                            | No. Verdicts can vary between runs                                                                | Yes, if you pin the model and library versions                     | Yes                                    |
| Handles paraphrase                       | Yes                                                                                               | Yes, within limits                                                 | No                                     |
| Detects a wrong fact that reads smoothly | Yes, if the judge is asked to check facts                                                         | No                                                                 | No                                     |
| Main failure mode                        | Judge bias and cost                                                                               | Scores depend on the model; hard to read as pass or fail           | Opposite meanings can score as similar |

The rest of this page covers each method in the same order: what it measures, where it works, and where it breaks.

## 1. What does an LLM judge check with MLflow scorers?

An LLM judge reads the input, the output, and optionally an expected answer, then returns a verdict with a rationale. MLflow gives you two ways to write one. Built-in judges cover common checks. `make_judge` lets you write your own instructions with template variables such as `{{ inputs }}`, `{{ outputs }}`, and `{{ expectations }}`.

The built-in judges include:

- `Correctness`, which checks whether the facts in `expected_response` or `expected_facts` are supported by the output. It does not check whether the output is equivalent to the reference.
- `Equivalence`, which uses exact matching for numbers and booleans and an LLM judge for text.
- `Guidelines`, `Safety`, `RelevanceToQuery`, and `Fluency`, which do not need a reference answer.

You set the judge model with a `<provider>:/<model-name>` string, or with the `MLFLOW_GENAI_JUDGE_DEFAULT_MODEL` environment variable. Source: [MLflow scorers documentation](https://mlflow.org/docs/latest/genai/eval-monitor/scorers/) and [MLflow built-in scorers source](https://github.com/mlflow/mlflow/blob/master/mlflow/genai/scorers/builtin_scorers.py).

**Where it works.** A judge handles paraphrase, multi-part answers, and rubric checks such as tone or policy. It is the only one of the three that can check whether an answer is supported by the facts you give it, rather than whether it resembles a reference.

**Where it breaks.** Each example costs a model call, and a rerun can give a different verdict. The judge also has biases. In the MT-Bench study, Zheng et al. name position, verbosity, and self-enhancement bias, and report that GPT-4 agrees with human preferences at over 80%, the same level the authors measured between human raters ([Zheng et al., 2023](https://arxiv.org/abs/2306.05685)). Agreement of 80% still means one answer in five can be judged differently from a person. Check a sample of verdicts by hand before you trust a judge on a new task.

## 2. What does BERTScore measure?

BERTScore, introduced by Zhang et al. and published at ICLR 2020, compares a candidate sentence to a reference sentence. It embeds each token with a BERT-family model, matches tokens by cosine similarity, and reports precision, recall, and F1. The authors report that it correlates better with human judgments than earlier metrics ([Zhang et al., 2019](https://arxiv.org/abs/1904.09675)).

The `bert_score` package uses `roberta-large` for English by default. Its README recommends `microsoft/deberta-xlarge-mnli` as the best-correlating model. It also notes that the score depends on the Hugging Face transformers version and on the tokenizer. Sentences longer than 510 tokens are truncated ([bert_score README](https://github.com/Tiiiger/bert_score)).

**Where it works.** BERTScore gives a stable number with no per-call API cost, and it scores paraphrase better than n-gram overlap. It suits translation and summarization tests where many correct outputs differ in wording.

**Where it breaks.** The README says the package usually needs a GPU, so it adds infrastructure. The score is tied to the model you pick, so a score from one model cannot be compared to a score from another. A BERTScore value is not a pass or fail line. You have to calibrate a threshold on labeled examples. It also cannot tell you whether a fact is right. A wrong date that matches the reference's wording scores well.

## 3. How does fuzzy string matching work?

Fuzzy matching compares strings by how much they overlap. Python's standard library includes `difflib.SequenceMatcher`. Its `ratio()` returns 2.0 × M / T, where M is the number of matched elements and T is the total number of elements in both sequences. The result runs from 0.0 for no overlap to 1.0 for identical sequences ([Python difflib documentation](https://docs.python.org/3/library/difflib.html)). The [RapidFuzz](https://github.com/rapidfuzz/RapidFuzz) library offers `ratio`, `partial_ratio`, `token_sort_ratio`, and `WRatio`, among other scorers.

**Where it works.** Fuzzy matching is fast, free, and repeatable. It is a good fit for fields with a known form, such as a product code, a date string, or a name that should match a list after a typo fix.

**Where it breaks.** It measures surface overlap, not meaning. Two sentences with opposite meanings can share most of their characters and score high. A good answer written in different words can score low. Use it for checks where the wording should stay the same.

## Which method fits which check?

- **Fixed format** (JSON keys, order numbers, required headers): use a code-based scorer. MLflow's built-in `RegexMatch` and `ResponseLength` are deterministic and make no LLM call.
- **Same meaning, different words, with a reference**: use BERTScore if you have a GPU and a stable model, or an LLM `Equivalence` check if you need a verdict you can explain.
- **Facts, grounding, or a written rule**: use an LLM judge such as `Correctness` or `Guidelines`, and check a sample of its verdicts by hand.

Most teams use two methods. A cheap check runs on every output, and an LLM judge runs on a sample, or on the cases the cheap check flags.

## How do you check each method against your own labels?

Ask a reviewer to label 100 to 200 outputs from your application as acceptable or not. This takes an afternoon, and it tells you more than any published correlation. Published numbers come from translation and captioning tasks, not from your product. Then run each method on the same outputs and measure how often its verdict matches the labels.

- **LLM judge:** Compare its verdicts with your labels and read every disagreement. A judge that prefers longer answers, or the first answer in a pair, shows the bias in those disagreements.
- **BERTScore:** Choose the cutoff that best separates acceptable from unacceptable outputs on half of the labels, then test it on the other half. A cutoff copied from a paper rarely transfers to another task.
- **Fuzzy matching:** Run the same cutoff search. Check the disagreements for paraphrases it rejected and for opposite meanings it accepted.

Report the agreement rate and the cases each method misses. The method that agrees most with your labels is the best primary check. The others are cheap secondary signals. A single reviewer's labels reflect that reviewer's judgment, so use two reviewers on a small sample to see where they differ.

## How do I run all three in one MLflow evaluation?

A code-based scorer is a Python function with the `@scorer` decorator from `mlflow.genai`. It can return a number, a boolean, or a `Feedback` object, and it needs no LLM. Source: [MLflow custom scorers documentation](https://mlflow.org/docs/latest/genai/eval-monitor/scorers/custom/).

```python
import difflib

import mlflow
from mlflow.genai import scorer
from mlflow.genai.scorers import Correctness


@scorer
def fuzzy_ratio(outputs, expectations) -> float:
    return difflib.SequenceMatcher(None, outputs, expectations).ratio()


data = [
    {
        "inputs": {"question": "What does reduceByKey do in Spark?"},
        "outputs": "It merges values for each key using a function.",
        "expectations": "reduceByKey merges the values for each key with a function.",
    },
]

results = mlflow.genai.evaluate(
    data=data,
    scorers=[Correctness(), fuzzy_ratio],
)
```

`Correctness()` calls the judge model, so set `MLFLOW_GENAI_JUDGE_DEFAULT_MODEL` or pass `model=` to it. `fuzzy_ratio` runs with no model call. Each row gets one verdict per scorer, so you can compare the methods on the same outputs.

## Frequently asked questions

**Is an LLM judge always better than BERTScore?**
No. An LLM judge can check facts and rules that BERTScore cannot see. It costs more, and its verdicts can change between runs. For a stable similarity score against a reference, with no API cost, BERTScore can be the better choice.

**Can fuzzy matching catch hallucinations?**
Not reliably. A hallucinated answer that uses the same words as the reference scores high. Use an LLM judge such as `Correctness` for factual checks.

**Do I need a GPU for BERTScore?**
The bert_score README says a GPU is usually necessary, because the package runs a transformer model over every sentence. CPU runs work for small test sets.

**Which method should I start with?**
Start with the cheapest check that matches your output format. Add an LLM judge for the checks that need meaning or facts, and calibrate it against a sample of answers you have read.

## Related reading

- [LLM-as-a-judge on MLflow](/llm-as-a-judge/) covers the judge types in more depth.
- [Semantic eval metrics](/articles/semantic-eval-metrics) covers embedding and judge strategies, and how to check a metric against human labels.
- [Types of AI model evaluation metrics](/articles/types-of-ai-model-evaluation-metrics) places BERTScore among the classic text metrics for generated output.

## Summary

Pick the method by the question you need answered. Fuzzy matching checks form, BERTScore checks similarity to a reference, and an LLM judge checks facts and rules. Run the cheap checks everywhere and the judge on a sample. Start with the MLflow scorers documentation to set up your first evaluation.
