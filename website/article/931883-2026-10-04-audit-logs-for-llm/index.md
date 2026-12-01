---
title: "How to Audit AI Agent Decisions in Regulated Workflows"
description: "How to audit AI agent decisions in regulated workflows: record every tool call, policy check, and human approval as one trace, keep it tamper-evident, and review it."
slug: audit-logs-for-llm
tags:
  [
    llm audit trails,
    llm audit logging,
    audit logs for llm,
    LLM compliance logging,
    how to audit LLM usage,
    audit AI agent decisions,
    AI agent audit trail,
    agent tool call logging,
    human in the loop approval,
  ]
date: 2026-12-03
image: https://media.babylovegrowth.ai/blog-images/organization-30814/1791085275964_Engineer-reviewing-agent-trace-evidence.jpeg
---

To audit AI agent decisions in a regulated workflow, record each decision as one linked trace: the request, the evidence the agent read, every tool call with its arguments and result, the model and prompt versions, each policy check, and every human approval, with who approved it. Store them where they cannot be silently edited, keep them as long as your rules require, and let reviewers walk from any action back to its evidence.

![Engineer reviewing agent trace evidence](https://media.babylovegrowth.ai/blog-images/organization-30814/1791085275964_Engineer-reviewing-agent-trace-evidence.jpeg)

Most agent audit setups I see log the prompt and the answer, and skip the action. In regulated work, the auditor's question is rarely "what did the model say?" It is "why did the agent issue this refund, change this record, or send this letter, and who signed off?" That question is about actions, and actions happen in tool calls.

## What does it mean to audit an AI agent decision?

Auditing an agent decision means you can reconstruct, after the fact, what the agent did, why it did it, and who was accountable. A chatbot produces text. An agent produces effects: database writes, payments, emails, tickets. Each effect is a decision point an auditor may ask about.

So the unit of audit is the action, not the response. For every action with an external effect, you need the inputs the agent saw, the reasoning or plan step that chose the action, the exact tool call, the result, any policy or guardrail decision, and any human approval. A final-answer log misses most of that.

## What do regulations require for AI agent audit trails?

Requirements depend on your sector and region, so check with your compliance team. Two frameworks come up most often:

- **EU AI Act.** For high-risk AI systems, [Article 12](https://artificialintelligenceact.eu/article/12/) requires that the system "technically allow for the automatic recording of events (logs) over the lifetime of the system". [Article 14](https://artificialintelligenceact.eu/article/14/) requires human oversight, and [Article 26](https://artificialintelligenceact.eu/article/26/) requires deployers to keep those logs for at least six months unless other law says otherwise. The [AI Act Explorer page for Article 12](https://artificialintelligenceact.eu/article/12/) lists it as applying from 2 December 2027 for Annex III high-risk systems.
- **NIST AI Risk Management Framework.** The [AI RMF](https://www.nist.gov/publications/artificial-intelligence-risk-management-framework-ai-rmf-10) treats clear governance roles and ongoing review as part of trustworthy operation.

Sector rules in finance, healthcare, and insurance often add longer retention and stricter access rules. Design for the strictest rule that applies to you. This is engineering guidance, not legal advice.

## What should an agent decision record contain?

Each record should answer three questions on its own: what happened, who or what caused it, and whether the record itself can be trusted.

| Field                     | Why an auditor needs it                      | Example                                             |
| ------------------------- | -------------------------------------------- | --------------------------------------------------- |
| Correlation IDs           | Stitch one case across services and sessions | `trace_id`, `session_id`, case or ticket number     |
| Requester identity        | Who the agent acted for                      | End-user ID, tenant                                 |
| Model and prompt versions | Reproduce the conditions of the decision     | Model name and version, prompt version              |
| Evidence read             | Show what the decision was based on          | Retrieved document IDs and content hashes           |
| Tool calls                | Show exactly what the agent did              | Tool name, arguments, result, timestamp             |
| Policy checks             | Show which rules ran and what they decided   | Policy name and version, outcome: pass, block, edit |
| Human approvals           | Show accountability for high-impact actions  | Approver ID, decision, reason, timestamp            |
| Final effect              | Link the decision to its real-world result   | Refund ID, record change, message sent              |

Skipping any one of these fields is usually the reason an investigation stalls weeks later.

## How do you capture tool calls and human approvals?

Capture them where they happen, as structured steps in the same trace, not as free text in a log line.

1. **Make every tool a traced step.** Record the tool name, the arguments, and the result. Hash or redact sensitive argument values, but keep enough to prove what was called.
2. **Put an approval gate in front of high-impact tools.** For actions such as payments, account changes, or outbound messages, the agent proposes the action, a person approves or rejects it, and only then does the tool run.
3. **Record the approval as data.** Log the approver's identity, the decision, a short reason, and the time, attached to the same trace as the proposed action.
4. **Record policy decisions the same way.** When a guardrail blocks or edits an action, log which policy and which version made that call.

The approval gate is also how you meet human-oversight requirements in practice. A reviewer who sees the proposed action with its evidence can make a real decision. A reviewer who sees only "approve refund?" cannot.

## How do you make the audit trail trustworthy?

An audit trail that can be edited after the fact is not evidence. Three controls do most of the work:

- **Tamper evidence.** Write records to append-only or write-once storage. For stronger guarantees, chain each record's hash to the previous one and anchor the latest hash somewhere separate, so any edit or deletion breaks the chain. [Audit Trails for Accountability in Large Language Models](https://arxiv.org/abs/2601.20727) describes a replay verifier that walks the chain and reports where it breaks.
- **Access separation.** The services that write records should not be able to delete them, and readers should not be able to write. Log every read of audit data.
- **Redaction before storage.** Persisted secrets and personal data turn an audit log into a liability. [Field guidance on LLM audit logging](https://aidefense.dev/posts/llm-audit-logging-what-to-log/) recommends redacting inline and using keyed hashes, so an investigator can confirm that two records refer to the same value without seeing it.

Keep a debugging store and an audit store apart if their retention differs. Observability data is often kept for days or weeks. Audit data may be kept for years.

## How do you review an agent decision during an audit?

Start from the action and walk back. A reviewer picks a refund, record change, or message, opens its trace, and follows the steps: the request, the evidence retrieved, the plan step that chose the tool, the policy checks, the approval, and the tool result. If any link is missing, that gap is itself a finding.

Two practices make this routine instead of a fire drill:

- **Sample and score decisions continuously.** Run reference-free checks, such as "was an approval recorded before every payment tool call?", on a sample of traces, and flag failures for human review. Code checks work well for rules like this.
- **Rehearse the export.** Run your audit export and chain verification on a schedule. A procedure nobody has run in six months tends to fail when a regulator asks.

## Checklist for audit-ready agents

- Define a versioned record schema with the fields in the table above.
- Trace every tool call, policy check, and approval in the same trace as the request.
- Gate high-impact tools behind a recorded human approval.
- Redact secrets and personal data before records leave the application.
- Store audit records append-only, with separate writer and reader access.
- Keep records for the longest retention period that applies to you.
- Check a sample of traces for missing approvals or policy checks, every day.
- Rehearse export and verification on a schedule.

## My take: log the approval, not just the answer

If I could fix one thing in most agent audit setups I see, it would be approvals. Teams log prompts and responses in detail, then record the human sign-off in a separate ticket system, or not at all. When an auditor asks who approved an action, someone has to join two systems by timestamp. Put the approval on the trace, next to the action it approved.

The caveat: approval gates add delay and cost reviewer time. Gate only the actions with real external impact, and let low-risk reads and drafts run on their own. Gating everything trains reviewers to click "approve" without reading, and that is worse for oversight than no gate.

## How does MLflow help you audit agent decisions?

[MLflow](https://mlflow.org/agent-tracing) is an open-source platform for tracing and evaluating agents. It covers the capture and review side of an audit trail:

- **Tracing of agent steps.** Each LLM call, retrieval, and tool call becomes a span in one trace, with inputs, outputs, and timing. Traces can carry user and session IDs and custom tags, such as a case number.
- **Redaction before data leaves your app.** [Span processors](https://mlflow.org/docs/latest/genai/tracing/observe-with-traces/masking/) registered with `mlflow.tracing.configure` run on the client, so sensitive values are masked before spans are sent to the server.
- **Approvals and reviews on the trace.** `mlflow.log_feedback` attaches a human decision, with the reviewer's ID as the source, to the trace it applies to. The approval gate itself is your application code; `log_feedback` records the decision once it is made.
- **Access control.** A self-hosted server can use [role-based access control](https://mlflow.org/docs/latest/self-hosting/security/role-based-access-control/), and [MLflow 3.17.0](https://github.com/mlflow/mlflow/releases/tag/v3.17.0) added fine-grained permissions for shared resources, including traces.

```python
import mlflow
from mlflow.entities import AssessmentSource, AssessmentSourceType

mlflow.log_feedback(
    trace_id=trace_id,
    name="refund_approval",
    value=True,
    rationale="Order verified against invoice 4471",
    source=AssessmentSource(source_type=AssessmentSourceType.HUMAN, source_id="reviewer_042"),
)
```

MLflow's trace store is not a tamper-evident ledger. For records that must be provably unedited, export traces to append-only storage and apply the hash-chain and access controls described above. See [agent observability](https://mlflow.org/agent-observability) for how traces fit into monitoring.

## FAQ

### How do I audit AI agent decisions in regulated workflows?

Record each agent decision as one trace that links the request, the evidence used, every tool call, each policy check, and every human approval. Store the records append-only with separate writer and reader access, keep them for the required period, and review decisions by walking from the action back to its evidence.

### What should an AI agent audit log include?

Correlation IDs, the requester's identity, model and prompt versions, the evidence the agent read, every tool call with arguments and results, policy decisions, human approvals with approver identity, and the final real-world effect. Redact secrets and personal data before storage.

### How long do I need to keep AI agent logs?

It depends on your sector and region. Under the EU AI Act, deployers of high-risk AI systems must keep automatically generated logs for at least six months unless other law sets a different period, and sector rules often require longer. Use the strictest rule that applies.

### How do you prove an AI audit log has not been altered?

Write records to append-only storage, chain each record's hash to the previous record's hash, and store the latest hash in a separate system. A verifier that walks the chain shows where an edit or deletion happened.

### How is an agent audit trail different from an LLM log?

An LLM log records prompts and responses. An agent audit trail records decisions and their effects: the tool calls the agent made, the checks that ran, the approvals given, and what changed in the real world as a result.

## Sources

- [EU AI Act, Article 12: Record-keeping](https://artificialintelligenceact.eu/article/12/)
- [EU AI Act, Article 14: Human oversight](https://artificialintelligenceact.eu/article/14/)
- [EU AI Act, Article 26: Obligations of deployers of high-risk AI systems](https://artificialintelligenceact.eu/article/26/)
- [NIST AI Risk Management Framework (AI RMF 1.0)](https://www.nist.gov/publications/artificial-intelligence-risk-management-framework-ai-rmf-10)
- [Audit Trails for Accountability in Large Language Models](https://arxiv.org/abs/2601.20727)
- [LLM audit logging: what to log, redact, and retain (AI Defense)](https://aidefense.dev/posts/llm-audit-logging-what-to-log/)

## Related reading

- [Agent tracing with MLflow](https://mlflow.org/agent-tracing)
- [Setting Up LLM Observability Pipelines in 2026](/articles/setting-up-llm-observability-pipelines-in-2026)
- [How to Evaluate LLM Output in Production Without Ground Truth](/articles/what-is-online-evaluation-in-ml-a-2026-guide)
