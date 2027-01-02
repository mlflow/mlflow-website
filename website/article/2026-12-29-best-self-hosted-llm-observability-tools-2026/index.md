---
title: "Best Self-Hosted LLM Observability Tools in 2026"
description: "Five open-source LLM observability tools you can run on your own infrastructure, compared by license, self-hosting path, and the services each one needs. Checked against current docs on 2026-12-29."
slug: best-self-hosted-llm-observability-tools-2026
tags:
  [
    self-hosted LLM observability,
    open source LLM observability,
    self-hosted LLM tracing,
    MLflow,
    Langfuse,
    Arize Phoenix,
    Opik,
    OpenLIT,
    OpenTelemetry LLM tracing,
  ]
date: 2026-12-29
---

Self-hosting an LLM observability tool keeps your traces, prompts, and evaluation data on infrastructure you run. This page compares five open-source tools you can host yourself: MLflow, Langfuse, Arize Phoenix, Opik, and OpenLIT. Each entry uses the project's own README and self-hosting docs, checked on 2026-12-29.

Disclosure: the MLflow team wrote this page, and MLflow is listed first because we maintain it. The order is not a ranking. Every tool gets the same four checks: license, self-hosting paths, services you must run, and trace ingestion.

## TL;DR

- Our order: MLflow, Langfuse, Arize Phoenix, Opik, OpenLIT.
- Shortest local start in the docs we checked: MLflow, with one command, `mlflow server`.
- Licenses: Apache-2.0 for MLflow, Opik, and OpenLIT. MIT except the `ee` folders for Langfuse. Elastic License 2.0 for Arize Phoenix.
- Most services listed in its docs: Langfuse, which needs PostgreSQL, Redis or Valkey, ClickHouse, and S3-compatible storage.

## How we compared them

A tool made the list if it traces LLM or agent calls, has a public repository, and documents a way to run it yourself. We checked four things:

1. The license named in the repository.
2. The self-hosting paths in the docs (local, Docker Compose, Kubernetes).
3. The services a production deployment needs.
4. How traces reach the server.

Where a doc does not state a fact, we say so rather than guess.

## 1. MLflow: one Apache-2.0 server for tracing, evaluation, and models

MLflow is an Apache-2.0 platform for agents, LLMs, and ML models. Its README calls it "the largest open source AI engineering platform for agents, LLMs, and ML models" and says it is built on OpenTelemetry. You can start it locally with `mlflow server --port 5000`. The self-hosting docs say SQLite is the default backend store as of MLflow 3.7.0, and PostgreSQL is suggested for scaling.

**Evidence:** The [MLflow self-hosting guide](https://mlflow.org/docs/latest/self-hosting/) lists a local CLI start, a Docker Compose project that runs MLflow with PostgreSQL and RustFS, and an official Helm chart for Kubernetes. Artifacts can go to a local file system or to S3, GCS, or Azure Blob Storage. The guide also lists basic HTTP authentication and single sign-on. The [OpenTelemetry guide](https://mlflow.org/docs/latest/genai/tracing/opentelemetry/) says MLflow Server exposes an OTLP endpoint at `/v1/traces`, so apps that already emit OpenTelemetry can send traces to it.

**Why it's here:** One server process covers tracing, evaluation, and experiment tracking. It is a good fit if you also track classic ML runs or want one place for traces and model artifacts. The tradeoff is scope: a tracing-only tool has fewer features to learn. For the tracing basics, see [LLM tracing with MLflow](https://mlflow.org/llm-tracing), and for the self-hosting path, see [Self-Hosting MLflow](https://mlflow.org/self-hosting).

## 2. Langfuse: a tracing-first platform with a split license

Langfuse is an open-source LLM engineering platform for tracing, evaluation, and prompt management. The repository is MIT licensed, except for the `ee` folders. The self-hosting docs say Docker Compose suits a single machine or VM, with no high availability or horizontal scaling, and that you schedule backups yourself. Kubernetes with Helm is the documented production path.

**Evidence:** The [Langfuse self-hosting docs](https://langfuse.com/self-hosting) list these required services: Langfuse Web, Langfuse Worker, PostgreSQL for transactional data, Redis or Valkey for cache and queues, ClickHouse for trace and score data, and S3 or blob storage for raw events. The docs also say some add-on features need a license key, and mark three features as Enterprise: Organization Creators, the Instance Management API, and UI Customization.

**Why it's here:** It is a strong choice when tracing and prompt management are the main job. Expect more services to run than with a single-process tool, and check which features sit behind the `ee` license before you plan around them.

## 3. Arize Phoenix: a single app under Elastic License 2.0

Arize Phoenix is a self-hosted LLM tracing and evaluation app built on OpenTelemetry. Its README says the software is licensed under the Elastic License 2.0 (ELv2). That is a source-available license, so read its terms before you build a hosted service on it. Phoenix supports Docker, Kubernetes with a Helm chart, and one-click templates for several clouds.

**Evidence:** The [Phoenix self-hosting docs](https://arize.com/docs/phoenix/self-hosting) list deployment options: terminal, Docker, Kubernetes, Helm, AWS CloudFormation, Railway, Render, Google Cloud Run, and Azure. The [Phoenix README](https://github.com/Arize-ai/phoenix) says Phoenix "stores its data in a SQL database, SQLite or PostgreSQL," but does not say which one is the default. The docs say the project is free to self-host with "no license fees, no usage limits, no feature gates."

**Why it's here:** If you want one local app for traces and evaluations and you accept ELv2, Phoenix is a practical choice. Check the database setting before you size a production deployment, because the docs we read do not name the default.

## 4. Opik: Apache-2.0, with Docker Compose and Helm paths

Opik is an LLM observability and evaluation platform from Comet. Its repository is licensed under Apache-2.0. The self-hosting docs describe two paths: Docker Compose, started with an `opik.sh` script on Linux or macOS and a PowerShell script on Windows, and Kubernetes with the project's Helm chart.

**Evidence:** The [Opik self-hosting overview](https://www.comet.com/docs/opik/self-host/overview) says the local install is "perfect to get started but not production-ready," and calls the Kubernetes install "production ready." The [Opik README](https://github.com/comet-ml/opik) names the Apache-2.0 license and describes the Compose setup as "for local development & testing," and the Helm setup as "for scalable deployments." The docs do not list the services the stack runs, so check the Compose file or chart before you size a server.

**Why it's here:** It is a good option if you want an Apache-2.0 platform with evaluation built in. Plan the production setup around the Helm path, not the Compose path.

## 5. OpenLIT: OpenTelemetry-native, with ClickHouse underneath

OpenLIT is an Apache-2.0 platform for tracing AI agents and LLM calls with OpenTelemetry. The README says it is licensed under Apache License 2.0, and its self-hosting method is Docker Compose, started with `docker compose up -d` from the cloned repository. It also says Kubernetes is supported.

**Evidence:** The [OpenLIT README](https://github.com/openlit/openlit) shows an OTLP receiver that writes traces and metrics to ClickHouse, with the dashboard reading from ClickHouse. The contributing section lists NATS among the services the local dev script starts, but the README does not say whether NATS runs in standard deployments.

**Why it's here:** If your apps already emit OpenTelemetry and you are comfortable running ClickHouse, OpenLIT fits. It is a smaller project than the others here, so confirm that the integrations you need are maintained.

## Comparison

| Tool          | License                  | Self-hosting paths in the docs                          | Services a self-hosted stack needs                                                 |
| ------------- | ------------------------ | ------------------------------------------------------- | ---------------------------------------------------------------------------------- |
| MLflow        | Apache-2.0               | Local `mlflow server`, Docker Compose, Helm chart       | SQLite by default; PostgreSQL for scale; local or S3, GCS, or Azure Blob artifacts |
| Langfuse      | MIT, except `ee` folders | Docker Compose, Helm, Terraform for AWS, Azure, and GCP | PostgreSQL, Redis or Valkey, ClickHouse, S3-compatible storage                     |
| Arize Phoenix | Elastic License 2.0      | Docker, Kubernetes with Helm, cloud templates           | SQLite or PostgreSQL                                                               |
| Opik          | Apache-2.0               | Docker Compose (local), Kubernetes with Helm (scale)    | Not stated in the docs                                                             |
| OpenLIT       | Apache-2.0               | Docker Compose, Kubernetes                              | ClickHouse                                                                         |

## Which one should you pick?

| If you need                                             | Start with    |
| ------------------------------------------------------- | ------------- |
| One server for tracing, evaluation, and classic ML runs | MLflow        |
| A tracing-first platform and you can run five services  | Langfuse      |
| One local app for traces and evals, with ELv2 accepted  | Arize Phoenix |
| An Apache-2.0 platform with evaluation built in         | Opik          |
| OpenTelemetry tracing on ClickHouse                     | OpenLIT       |

For a wider comparison of open-source tracing tools, including the ones on this list, see [Best Open-Source LLM Tracing Tools in 2026](https://mlflow.org/articles/best-open-source-llm-tracing-tools-2026/).

## FAQ

### Which self-hosted LLM observability tool is easiest to start?

MLflow's docs show the shortest local path: install the package, run `mlflow server --port 5000`, and open the UI at localhost. It uses SQLite by default. Docker Compose and Helm paths are also documented for production.

### Is Arize Phoenix open source?

Phoenix is published under the Elastic License 2.0, according to its README. Read that license before you build a hosted product on Phoenix.

### Does self-hosted Langfuse need a license key?

The core code is MIT licensed, except the `ee` folders. The Langfuse docs say some add-on features need a license key, and they mark three features as Enterprise. Check the list before you plan a deployment.

### Does Opik's Docker Compose setup work for production?

The Opik docs describe the Compose setup for local development and testing. For a scalable deployment, the docs point to the Kubernetes setup with Helm.

### Can self-hosted tools accept traces from standard OpenTelemetry SDKs?

MLflow Server exposes an OTLP endpoint at `/v1/traces`. OpenLIT's architecture accepts OpenTelemetry data through an OTLP receiver. Check the other tools' ingestion docs before you choose, because setup differs by tool.
