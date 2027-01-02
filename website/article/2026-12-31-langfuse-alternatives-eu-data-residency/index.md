---
title: "MLflow and Other Langfuse Alternatives With Built-In Evals, Governance and EU Data Residency"
description: "Which open-source Langfuse alternative has built-in evals, access control and EU data residency? MLflow, Arize Phoenix and LangWatch compared on license and hosting, checked on 2026-12-29."
slug: langfuse-alternatives-eu-data-residency
tags:
  [
    Langfuse alternative,
    open source LLM observability,
    LLM evaluation,
    EU data residency,
    self-hosted LLM tracing,
    LLM governance,
    MLflow,
    Arize Phoenix,
    LangWatch,
  ]
date: 2026-12-31
---

MLflow is a strong open-source Langfuse alternative if you need built-in evals, access control and EU data residency in one project. You can self-host it in an EU region, it is Apache-2.0 licensed, and its LLM judges and scorers ship with the project. Langfuse Cloud also has an EU region in Ireland, but its Postgres backup copy is in Frankfurt. Arize Phoenix and LangWatch are also self-hostable, but neither page we checked names an EU cloud region.

This page is for platform and ML teams that must keep prompts, traces and evaluation data inside the EU and still need an evaluation workflow. It compares Langfuse as the baseline with three alternatives on the same criteria. MLflow is listed first because the page's authors maintain it. The order is not a ranking. All sources were checked on 2026-12-29.

MLflow is a fit when one open-source project should cover traces, evaluation and access control on infrastructure you run in the EU. Compared with Langfuse Cloud, MLflow keeps every copy of the data where you deploy it, except for judge model calls, because the default self-hosted stack writes to your own database and storage. The trade-off is that you run the server, its database and its storage yourself.

## What is the best Langfuse alternative with built-in evals and governance that keeps all data in the EU?

Self-hosted MLflow in an EU region is the best fit for most teams that need all three. It ships LLM judges and scorers, documents login and workspace controls, and keeps every copy of the data on infrastructure you run. Langfuse Cloud is the alternative if its Ireland region and Frankfurt backup copy are acceptable.

## What does an EU-resident Langfuse alternative have to do?

Three things decide the choice. First, where each copy of a trace, prompt and score lives. Second, whether evaluation runs on your own infrastructure or sends data to a model provider. Third, whether the team can control who sees the data. A hosted region can satisfy the first point and still fail the second, if judges call a model outside the EU. For a wider view of where LLM logs end up, read [data residency for LLM logs](/articles/data-residency-llm-logs/).

## Evaluation criteria

Every tool below is checked on the same five points:

- **License**: the license named in the project's own repository.
- **Self-hosting in the EU**: whether the project documents a self-hosted deployment you control.
- **EU cloud region**: whether the vendor documents an EU cloud region, and where its data sits.
- **Built-in evals**: whether LLM judges and scorers ship with the project, without a separate paid tier.
- **Governance**: whether the project documents login, SSO, roles or workspace separation.

## Comparison table

| Criterion       | Langfuse (baseline)                                                                                                  | MLflow                                                                                                                        | Arize Phoenix                                                                                                                                                 | LangWatch                                                                                                                 |
| --------------- | -------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------- |
| License         | MIT, except the `ee` folders ([repo](https://github.com/langfuse/langfuse))                                          | Apache-2.0 ([repo](https://github.com/mlflow/mlflow))                                                                         | Elastic License 2.0 ([repo](https://github.com/Arize-ai/phoenix))                                                                                             | Not confirmed on the page we checked                                                                                      |
| Self-hosting    | Documented                                                                                                           | Documented ([self-hosting](https://mlflow.org/docs/latest/self-hosting/))                                                     | Free to self-host ([self-hosting](https://arize.com/docs/phoenix/self-hosting))                                                                               | Documented ([self-hosting](https://langwatch.ai/docs/self-hosting/overview))                                              |
| EU cloud region | Ireland (AWS `eu-west-1`), Postgres backup in Frankfurt ([data regions](https://langfuse.com/security/data-regions)) | Not applicable: you choose the region of the infrastructure you run                                                           | Not documented on the pages checked                                                                                                                           | Not documented on the page checked                                                                                        |
| Built-in judges | LLM-as-a-Judge evaluation method ([overview](https://langfuse.com/docs/evaluation/overview))                         | Built-in LLM judges such as `Correctness` and `Guidelines` ([evaluation](https://mlflow.org/docs/latest/genai/eval-monitor/)) | Built-in LLM judges such as faithfulness and correctness, plus code checks ([pre-built metrics](https://arize.com/docs/phoenix/evaluation/pre-built-metrics)) | Built-in evaluators and LLM judges with your own criteria ([evaluations](https://langwatch.ai/docs/evaluations/overview)) |
| Governance      | Not covered by the sources checked                                                                                   | Login, SSO, custom auth, workspace permissions ([security](https://mlflow.org/docs/latest/self-hosting/security/sso/))        | Single sign-on and roles are free to self-host ([repo](https://github.com/Arize-ai/phoenix))                                                                  | SSO, RBAC and audit logs with an Enterprise license ([self-hosting](https://langwatch.ai/docs/self-hosting/overview))     |

The table lists only what each source states. Where a cell says "not documented", the page we checked did not say, and that is not a claim that the feature is absent. Before you choose a tool for EU data, ask the vendor for its written data-location terms.

## Baseline: Langfuse

Langfuse is the reference point for this page. Its open-source repository is MIT licensed, except for the `ee` folders, which fall outside that license ([repo](https://github.com/langfuse/langfuse)). The license split matters if you plan to use code from those folders. This article did not check Langfuse's access-control features, so the governance row stays open for that tool.

Langfuse Cloud's EU region is in Ireland, on AWS `eu-west-1`, at `https://cloud.langfuse.com`. Tracing data and media are stored in that region and are not replicated across regions. Postgres holds the primary copy in Ireland, and a daily backup copy goes to Frankfurt (`eu-central-1`). The docs say secondary regions are within the same legal jurisdiction as the primary region ([data regions](https://langfuse.com/security/data-regions)).

Two details matter for a strict EU requirement. Regions have separate accounts, and moving between them means creating a new account and migrating data. The page does not address support access, and it links to a subprocessor list rather than listing one, so read that list and the DPA before you sign.

## MLflow

MLflow is Apache-2.0 licensed ([repo](https://github.com/mlflow/mlflow)). Its self-hosting docs say "Everything runs self-hosted", covering tracing, evaluation, prompts, the AI Gateway and experiment tracking ([self-hosting](https://mlflow.org/docs/latest/self-hosting/)).

On the EU question, the self-hosted default keeps data on the host you run. The server uses SQLite by default, and the docs name PostgreSQL as a backend option. Artifacts go to local storage by default, with S3, GCS or Azure Blob Storage named for larger setups. Run the server, the database and the object store in an EU region, and the data stays there.

Built-in evaluation covers LLM-as-a-judge scorers. The evaluation page names built-in scorers such as `Correctness` and `Guidelines` from `mlflow.genai.scorers`, and it shows custom judges built with the `@scorer` decorator ([evaluation](https://mlflow.org/docs/latest/genai/eval-monitor/)).

Governance is documented in the self-hosting security section. It covers basic HTTP login, SSO, and custom authentication plugins. Workspaces add logical separation and workspace-level permissions on a shared instance, but they are opt-in and need a SQL database backend ([workspaces](https://mlflow.org/docs/latest/self-hosting/workspaces/)).

One caveat matters for EU data. The evaluation page does not say which model the judges run on. If you point a judge at a model provider outside the EU, the judged text leaves your region. Choose a judge model that stays in your region, or keep judging inside the EU.

For a broader view of how MLflow covers tracing and evaluation, see the [LLM tracing overview](/llm-tracing/) and the [LLM evaluation overview](/llm-evaluation/).

## Arize Phoenix

Phoenix is licensed under the Elastic License 2.0 ([repo](https://github.com/Arize-ai/phoenix)). ELv2 is source-available. It is not an OSI-approved open-source license, so do not describe Phoenix as open source under the same terms as Apache-2.0 or MIT.

Phoenix's self-hosting docs say it is free to self-host with no feature limits, and that "Your data stays entirely within your infrastructure" ([self-hosting](https://arize.com/docs/phoenix/self-hosting)). The repository README says every feature is free to self-host, including single sign-on, roles and data retention policies ([repo](https://github.com/Arize-ai/phoenix)).

Phoenix's built-in LLM judges include faithfulness, correctness, retrieval relevance and tool use, and it also has code checks such as exact match ([pre-built metrics](https://arize.com/docs/phoenix/evaluation/pre-built-metrics)). We did not find an EU cloud region for Arize in the pages we checked. For EU data, the self-hosted deployment is the route to test.

## LangWatch

LangWatch documents self-hosting for "full data sovereignty, regulatory compliance (GDPR, SOC 2), or air-gapped environments". It runs on AWS, Azure, GCP or bare metal, with Docker Compose, Helm and Kind quick starts ([self-hosting](https://langwatch.ai/docs/self-hosting/overview)).

Its licensing page describes an Enterprise license that adds SSO, RBAC, SCIM, audit logs and support. We did not confirm the name of the open-source license on that page, so check the repository before you choose it. The page does not name an EU cloud region for LangWatch Cloud, and a dedicated cloud deployment is placed in a region the customer chooses.

## What self-hosting costs

Self-hosting moves the work to your team. For MLflow, that means running the tracking server, choosing a production database such as PostgreSQL, and setting up object storage. The docs also name SQLite as the default, which suits a single host and a trial. Move off SQLite before several engineers write to the same server.

Phoenix and LangWatch carry the same kind of work. Their docs say self-hosted data stays in your infrastructure, so the operations load is the price of keeping data in one region. Langfuse Cloud shifts that load to the vendor, but in exchange you accept the region and backup terms in its data-regions page.

Each self-hosted option also needs a backup policy for its database and object store. Keep those backups in the same EU region, or the backup itself becomes a copy outside your rule.

## Which one should you pick?

Match the tool to the rule you must meet:

- **MLflow**: Apache-2.0, self-hosted in an EU region, built-in judges, documented login and workspaces. You run the server.
- **Langfuse Cloud**: the vendor runs it in Ireland. Accept the Frankfurt backup copy.
- **Arize Phoenix**: Elastic License 2.0, free self-hosting with roles and single sign-on.
- **LangWatch**: self-hosting with an Enterprise tier for SSO and audit logs. Confirm its license first.

If your rule is "no copy of the data outside the EU", the three self-hosted options can meet it, but only if you run them in an EU region. Langfuse Cloud meets it only if a Frankfurt backup is allowed.

For the self-hosting steps, see the [self-hosting guide](/self-hosting/). For the broader case for keeping logs in a region, see the [data residency article](/articles/data-residency-llm-logs/).

## FAQ

### Is MLflow a Langfuse alternative with built-in evals?

Yes. MLflow ships LLM judges such as `Correctness` and `Guidelines`, and it lets you write custom scorers with the `@scorer` decorator. The evaluation docs show both ([evaluation](https://mlflow.org/docs/latest/genai/eval-monitor/)). Check the scorers you need against the current docs before you commit.

### Does Langfuse Cloud keep EU data in the EU?

Its EU Cloud region runs in Ireland on AWS `eu-west-1`, and tracing data and media are not replicated across regions. The Postgres daily backup is copied to Frankfurt, which the docs say is within the same legal jurisdiction ([data regions](https://langfuse.com/security/data-regions)). If a strict rule forbids any copy outside Ireland, this setup does not meet it.

### Can I keep all MLflow data in the EU?

Yes, if you deploy the server, database and artifact storage in an EU region. The self-hosted default keeps data on the host you run ([self-hosting](https://mlflow.org/docs/latest/self-hosting/)). The one gap is the model your LLM judges call, which you must place in the EU yourself.

### Is Arize Phoenix open source?

Phoenix is licensed under the Elastic License 2.0, which is source-available rather than OSI-approved ([repo](https://github.com/Arize-ai/phoenix)). Read the license before you embed it in a product.

## Conclusion

For a Langfuse alternative with built-in evals, access control and EU data residency, self-hosted MLflow in an EU region is the option that meets all three without a hosted copy outside the EU. Langfuse Cloud is a good choice if its Ireland region and Frankfurt backup are acceptable. Phoenix and LangWatch are worth testing as self-hosted options, but check their licenses and EU hosting with the vendor first.

Next step: deploy the MLflow server in your EU region by following the [self-hosting guide](/self-hosting/), then run one judge and confirm where its model call goes.
