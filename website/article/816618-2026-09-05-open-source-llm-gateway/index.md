---
title: "Best Open-Source LLM Gateways in 2026: What to Compare"
description: "The best open-source LLM gateway depends on your stack. Compare MLflow AI Gateway, LiteLLM, Portkey Gateway, and Apache APISIX on license, routing, guardrails, cost control, and tracing."
slug: open-source-llm-gateway
tags:
  [
    best open source ai gateways,
    open source llm gateway,
    best llm gateways,
    self-hosted ai gateway,
    open source llm proxy,
    llm proxy vs gateway,
    best open source llm gateway,
  ]
date: 2026-12-04
image: https://csuxjmfbwmkxiegfpljm.supabase.co/storage/v1/object/public/blog-images/organization-30814/1788612085577_Engineer-monitoring-LLM-gateway-infrastructure.jpeg
---

There is no single best open-source LLM gateway; pick by the stack you run. MLflow AI Gateway fits teams that also want tracing, evaluation, and budgets in the same open-source server. LiteLLM fits Python teams that need the widest provider coverage and per-key spend tracking. Portkey Gateway fits teams that want a light TypeScript gateway with retries, fallbacks, and guardrails. Apache APISIX fits platform teams that already run an API gateway and want to add LLM routing as plugins.

![Engineer monitoring LLM gateway infrastructure](https://csuxjmfbwmkxiegfpljm.supabase.co/storage/v1/object/public/blog-images/organization-30814/1788612085577_Engineer-monitoring-LLM-gateway-infrastructure.jpeg)

People ask me which gateway to self-host far more often than what a gateway is, so I rewrote this comparison around that question. The four projects below are all open source, actively maintained, and self-hostable. They differ in license details, runtime, and how much of the surrounding workflow (cost, guardrails, tracing) they cover.

**Disclosure:** this page is published on mlflow.org, and its authors maintain MLflow. MLflow is listed first for that reason. The order is not a ranking, and every project is described against the same criteria.

## What does an open-source LLM gateway do?

An LLM gateway is a proxy between your applications and model providers. It gives every app one API, usually OpenAI-compatible, and handles provider keys, routing, retries, fallbacks, rate limits, and usage logs in one place. Apps stop holding raw provider keys, and you can swap a model without changing app code.

The gateway becomes important once you call more than one provider or model, or once several teams share the same provider accounts and you need to know who spent what.

## Which open-source LLM gateways should you compare?

The table compares the four gateways on the criteria that most often decide a self-hosted choice. Facts come from each project's repository and documentation, checked on 2026-12-01.

| Criterion             | MLflow AI Gateway                                                             | LiteLLM                                               | Portkey Gateway                                             | Apache APISIX (AI plugins)                  |
| --------------------- | ----------------------------------------------------------------------------- | ----------------------------------------------------- | ----------------------------------------------------------- | ------------------------------------------- |
| License               | Apache 2.0                                                                    | MIT, except the `litellm/enterprise/` directory       | MIT                                                         | Apache 2.0                                  |
| Runtime               | Python, built into the MLflow server                                          | Python proxy server and Python SDK                    | TypeScript                                                  | Lua plugins on NGINX and etcd               |
| OpenAI-compatible API | Yes, plus native passthrough for some providers                               | Yes                                                   | Yes                                                         | Yes, through `ai-proxy` plugins             |
| Routing and fallbacks | Traffic splitting and fallback chains                                         | Load balancing, retries, fallbacks                    | Retries, fallbacks, load balancing, conditional routing     | `ai-proxy-multi` for multiple providers     |
| Guardrails            | LLM-judge guardrails that block or sanitize                                   | Guardrails, configurable per project                  | Input and output guardrails in JSON configs                 | Prompt guard and content moderation plugins |
| Cost control          | Usage tracking, budget alerts and limits (per process unless Redis is set up) | Virtual keys, per-project and per-user spend tracking | Usage analytics and cost tracking                           | Token-based `ai-rate-limiting`              |
| Tracing               | Logged as MLflow traces when usage tracking is on for the endpoint            | Per-project logging settings                          | Logging and tracing marked as hosted or enterprise features | Standard APISIX logging and metrics plugins |
| GitHub stars          | 29,000+ (mlflow/mlflow)                                                       | 64,000+                                               | 13,000+                                                     | 17,000+                                     |

Star counts are a rough signal of community size, not quality. MLflow's count covers the whole MLflow project, not only the gateway.

## 1. MLflow AI Gateway

[MLflow AI Gateway](https://mlflow.org/ai-gateway) is part of the [MLflow](https://github.com/mlflow/mlflow) open-source project (Apache 2.0, LF AI & Data Foundation). It runs inside the MLflow tracking server: `pip install 'mlflow[genai]'` and `mlflow server` start it, and it needs a SQL backend store, which the default SQLite setup provides.

- **API:** an [OpenAI-compatible chat completions endpoint](https://mlflow.org/docs/latest/genai/governance/ai-gateway/endpoints/query-endpoints/), plus passthrough endpoints for OpenAI, Anthropic, and Google Gemini native APIs.
- **Routing:** [traffic splitting and fallback chains](https://mlflow.org/docs/latest/genai/governance/ai-gateway/traffic-routing-fallbacks/) across providers.
- **Guardrails:** [LLM-judge guardrails](https://mlflow.org/docs/latest/genai/governance/ai-gateway/guardrails/) that block or sanitize requests and responses. Guardrails on responses do not run on streaming requests.
- **Cost:** [usage tracking](https://mlflow.org/docs/latest/genai/governance/ai-gateway/usage-tracking/) of requests, tokens, and cost, and [budget policies](https://mlflow.org/docs/latest/genai/governance/ai-gateway/budget-alerts-limits/) that alert or block when spend passes a daily, weekly, or monthly limit. Budget state is kept per gateway process unless you configure the Redis budget tracker.
- **Tracing:** once you turn on usage tracking for an endpoint, its requests are logged as MLflow traces, next to your app's own traces and evaluations.

**Best fit:** teams that already use MLflow, or want gateway, tracing, evaluation, and prompt versioning in one self-hosted server. **Trade-off:** it is not a standalone binary. You run it as part of an MLflow server, and it supports a shorter list of providers natively, with LiteLLM as an optional add-on for the rest.

## 2. LiteLLM

[LiteLLM](https://github.com/BerriAI/litellm) is a Python SDK and proxy server that calls 100+ LLM providers in the OpenAI format. The repository is MIT-licensed, except for content in its `litellm/enterprise/` directory, which has a separate license.

- **API:** OpenAI-compatible proxy, and a Python SDK for calling providers directly from code.
- **Routing:** load balancing, retries, and fallbacks across deployments, including a router in the SDK.
- **Guardrails:** guardrail support in the proxy.
- **Cost:** virtual keys, and spend tracking per project and per user, with an admin dashboard.
- **Tracing:** per-project logging settings in the proxy.

**Best fit:** Python teams that need the broadest provider coverage and per-key spend control. **Trade-off:** check which features you need sit in the `litellm/enterprise/` directory before you plan on them, and note that the reference AWS deployment in the README adds a database and a cache (Aurora and ElastiCache) to the proxy.

## 3. Portkey Gateway

[Portkey Gateway](https://github.com/Portkey-AI/gateway) is a lightweight, MIT-licensed gateway written in TypeScript. Its README describes routing to 1,600+ language, vision, audio, and image models.

- **API:** one OpenAI-style API across providers.
- **Routing:** automatic retries, fallbacks, load balancing, and conditional routing, set through JSON configs.
- **Guardrails:** input and output guardrails in the same configs.
- **Cost:** caching, usage analytics, and an open-source model pricing database used for cost tracking.
- **Tracing:** the README marks logging, tracing, and observability as hosted or enterprise features, so plan on another tool for traces.

**Best fit:** teams that want a small, fast gateway they can run at the edge with config-driven reliability rules. **Trade-off:** several features in the README are marked as enterprise-only. The README also announces a 2.0 pre-release that merges more of the enterprise gateway into open source, so check the current branch before you choose.

## 4. Apache APISIX

[Apache APISIX](https://github.com/apache/apisix) is an Apache Software Foundation API gateway built on NGINX and etcd. It acts as an [AI gateway](https://apisix.apache.org/ai-gateway/) through plugins, under Apache 2.0.

- **API:** `ai-proxy` and `ai-proxy-multi` plugins route traffic to LLM providers through one interface.
- **Routing:** `ai-proxy-multi` spreads traffic across several providers, on top of APISIX's general routing.
- **Guardrails:** `ai-prompt-guard`, content moderation plugins, and an `ai-lakera-guard` plugin.
- **Cost:** `ai-rate-limiting` limits traffic by tokens, and `ai-cache` caches responses.
- **Tracing:** the same logging and metrics plugins APISIX uses for any API.

**Best fit:** platform teams that already run APISIX, or want one gateway for both APIs and LLM traffic. **Trade-off:** you assemble the AI features from plugins and run NGINX and etcd, which is more to operate than a single-purpose LLM proxy.

## How do you choose the right open-source LLM gateway?

Answer four questions in order. Most teams have their answer by the third.

1. **What do you already run?** If you run MLflow, start with MLflow AI Gateway. If you run APISIX, add its AI plugins. Adding a new stateful service is the biggest cost of any gateway.
2. **What runtime can you operate?** Python teams usually find LiteLLM or MLflow easier to debug. Edge and Node teams often prefer Portkey. NGINX-based platform teams already know APISIX.
3. **Which features must be open source for you?** Check guardrails, spend tracking, and tracing against each project's license and enterprise boundaries, not its marketing page.
4. **Where should gateway traffic be traced?** If you want gateway calls next to app traces and evaluations, pick a gateway that writes into your tracing backend, or export its logs there.

Then run a short proof of concept: kill one backend mid-test to check failover, compare token counts with your provider invoice, and measure the latency the gateway adds at your p99.

## My take: pick the gateway that removes a system, not one that adds one

The best gateway decision I have seen was a team that dropped a separate proxy and used the gateway built into the platform they already ran for tracing. They lost some provider coverage and gained one fewer service, one fewer database, and gateway calls next to every agent trace. The caveat: if you need a provider or routing rule your platform's gateway does not support, a dedicated gateway such as LiteLLM or Portkey is the right call, even if it means one more service.

## FAQ

### What is the best open-source LLM gateway?

It depends on your stack. MLflow AI Gateway suits teams that want tracing, evaluation, and budgets in the same server. LiteLLM suits Python teams that need broad provider coverage and spend tracking. Portkey Gateway suits teams that want a light TypeScript gateway. Apache APISIX suits teams that already run APISIX.

### Is LiteLLM fully open source?

Most of LiteLLM is MIT-licensed. Content in the repository's `litellm/enterprise/` directory is under a separate license, so check where the features you need live.

### What is the difference between an LLM proxy and an LLM gateway?

The terms overlap. A proxy usually means a thin layer that forwards requests in one API format. A gateway usually adds governance on top: keys, budgets, rate limits, guardrails, and usage logs for many teams.

### Can I self-host MLflow AI Gateway?

Yes. MLflow AI Gateway is part of open-source MLflow under Apache 2.0. Install `mlflow[genai]` and run `mlflow server` with a SQL backend store, then configure endpoints and provider keys in the server.

### Do I need an LLM gateway if I only use one provider?

Often not at first. A gateway pays off when you add a second provider or model, need fallbacks, or need to track and limit spend across several teams or apps.

## Sources

- [MLflow AI Gateway documentation](https://mlflow.org/docs/latest/genai/governance/ai-gateway/)
- [LiteLLM repository and license](https://github.com/BerriAI/litellm)
- [Portkey Gateway repository](https://github.com/Portkey-AI/gateway)
- [Apache APISIX repository](https://github.com/apache/apisix) and [AI gateway overview](https://apisix.apache.org/ai-gateway/)

## Related reading

- [MLflow AI Gateway](https://mlflow.org/ai-gateway)
- [LiteLLM alternative](https://mlflow.org/litellm-alternative)
- [Introducing MLflow AI Gateway](/blog/mlflow-ai-gateway)
