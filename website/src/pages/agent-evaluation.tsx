import { useState } from "react";
import Head from "@docusaurus/Head";
import Link from "@docusaurus/Link";
import { Highlight } from "prism-react-renderer";
import { Header } from "../components/Header/Header";
import { SocialLinksFooter } from "../components/SocialLinksFooter/SocialLinksFooter";
import { ArticleSidebar } from "../components/ArticleSidebar/ArticleSidebar";
import { MLFLOW_GENAI_DOCS_URL } from "@site/src/constants";
import AgentEvalResults from "@site/static/img/agent-evaluation/mlflow-agent-evaluation-results.png";
import { CopyButton } from "../components/CodeSnippet/CopyButton";
import { customNightOwl, CODE_BG } from "../components/CodeSnippet/codeTheme";

const SEO_TITLE = "Agent Evaluation: How to Evaluate AI Agents | MLflow";
const SEO_DESCRIPTION =
  "Agent evaluation measures tool selection, tool arguments, efficiency, and multi-turn quality. Learn how to evaluate AI agents with MLflow's open-source judges.";

const DOCS_EVAL = MLFLOW_GENAI_DOCS_URL + "eval-monitor/";
const DOCS_AGENTS = DOCS_EVAL + "running-evaluation/agents/";
const DOCS_TOOL_CALL = DOCS_EVAL + "scorers/llm-judge/tool-call/";
const DOCS_MULTI_TURN = DOCS_EVAL + "running-evaluation/multi-turn/";
const DOCS_SIMULATION =
  DOCS_EVAL + "running-evaluation/conversation-simulation/";
const DOCS_CUSTOM_JUDGE =
  DOCS_EVAL + "scorers/llm-judge/custom-judges/create-custom-judge/";

const faqs: {
  question: string;
  answer: React.ReactNode;
  answerText?: string;
}[] = [
  {
    question: "What is agent evaluation?",
    answer:
      "Agent evaluation is the process of measuring whether an AI agent completes its task correctly and how it gets there. Unlike evaluating a single LLM response, agent evaluation scores the agent's trajectory: which tools it chose, the arguments it passed, whether it repeated work, and, for conversational agents, whether it resolved the user's goal across several turns.",
  },
  {
    question: "How is agent evaluation different from LLM evaluation?",
    answer: (
      <>
        <Link href="/llm-evaluation">LLM evaluation</Link> judges a response
        against its input. Agent evaluation also judges the steps between input
        and response: tool calls, retrieval, intermediate reasoning, and the
        flow of a whole conversation. An agent can produce a correct final
        answer through a wasteful or unsafe path, or a wrong answer because one
        tool call had a bad argument, so agent evaluation reads the execution
        trace rather than only the final output.
      </>
    ),
    answerText:
      "LLM evaluation judges a response against its input. Agent evaluation also judges the steps between input and response: tool calls, retrieval, intermediate reasoning, and the flow of a whole conversation. An agent can produce a correct final answer through a wasteful or unsafe path, or a wrong answer because one tool call had a bad argument, so agent evaluation reads the execution trace rather than only the final output.",
  },
  {
    question: "What metrics should I use to evaluate an AI agent?",
    answer:
      "Cover three levels. For the final answer: Correctness against expected facts, plus Guidelines for your own rules. For the trajectory: ToolCallCorrectness (right tools with right arguments) and ToolCallEfficiency (no redundant calls). For conversational agents: ConversationCompleteness, UserFrustration, and KnowledgeRetention across the session. Add custom judges for domain-specific behavior, such as required confirmation before a destructive action.",
  },
  {
    question: "How do I evaluate an AI agent with MLflow?",
    answer: (
      <>
        Enable MLflow Tracing for your agent framework, build a dataset of tasks
        with optional expected answers and expected tool calls, and call{" "}
        <code>mlflow.genai.evaluate()</code> with your agent as{" "}
        <code>predict_fn</code> and agent judges such as{" "}
        <code>ToolCallCorrectness</code> as <code>scorers</code>. MLflow runs
        each task, records a trace, and scores it. The{" "}
        <Link href={DOCS_AGENTS}>agent evaluation guide</Link> has a complete
        example.
      </>
    ),
    answerText:
      "Enable MLflow Tracing for your agent framework, build a dataset of tasks with optional expected answers and expected tool calls, and call mlflow.genai.evaluate() with your agent as predict_fn and agent judges such as ToolCallCorrectness as scorers. MLflow runs each task, records a trace, and scores it. The agent evaluation guide has a complete example.",
  },
  {
    question: "Do I need ground-truth labels to evaluate agents?",
    answer:
      "No. ToolCallCorrectness works without labels by default: an LLM judges whether the tool calls were reasonable for the request and the available tools. ToolCallEfficiency and the conversation judges also need no labels. When you do know the correct calls, add expected_tool_calls to the dataset's expectations, and ToolCallCorrectness compares against them, either semantically or with exact matching on names and arguments.",
  },
  {
    question: "How do I evaluate multi-turn conversational agents?",
    answer: (
      <>
        Use session-level judges such as <code>ConversationCompleteness</code>,{" "}
        <code>UserFrustration</code>, and <code>KnowledgeRetention</code>, which
        read every trace in a conversation. You can score conversations you
        already traced, grouped by session ID, or generate new ones with{" "}
        <Link href={DOCS_SIMULATION}>
          <code>ConversationSimulator</code>
        </Link>
        , which plays a simulated user with a goal and an optional persona.
        Multi-turn evaluation is marked experimental in MLflow.
      </>
    ),
    answerText:
      "Use session-level judges such as ConversationCompleteness, UserFrustration, and KnowledgeRetention, which read every trace in a conversation. You can score conversations you already traced, grouped by session ID, or generate new ones with ConversationSimulator, which plays a simulated user with a goal and an optional persona. Multi-turn evaluation is marked experimental in MLflow.",
  },
  {
    question: "Can I write my own agent evaluation judge?",
    answer:
      "Yes. Use make_judge() with natural-language instructions. If the instructions include the {{ trace }} template variable, the judge becomes trace-based: it explores the full execution trace to check things like tool selection, loops, or reasoning steps. For deterministic checks, such as a maximum number of tool calls, write a code-based scorer with the @scorer decorator.",
  },
  {
    question: "Which agent frameworks does MLflow agent evaluation support?",
    answer: (
      <>
        Any agent you can call from Python. Evaluation runs your{" "}
        <code>predict_fn</code>, so the agent can be built with OpenAI Agents,
        LangGraph, CrewAI, Pydantic AI, or plain code. Trace-based judges need
        the tool calls in the trace, which{" "}
        <Link href={MLFLOW_GENAI_DOCS_URL + "tracing/integrations/"}>
          MLflow autologging integrations
        </Link>{" "}
        record for supported frameworks, or which you add with{" "}
        <code>@mlflow.trace(span_type="TOOL")</code>.
      </>
    ),
    answerText:
      'Any agent you can call from Python. Evaluation runs your predict_fn, so the agent can be built with OpenAI Agents, LangGraph, CrewAI, Pydantic AI, or plain code. Trace-based judges need the tool calls in the trace, which MLflow autologging integrations record for supported frameworks, or which you add with @mlflow.trace(span_type="TOOL").',
  },
  {
    question: "Is MLflow agent evaluation free?",
    answer:
      "Yes. MLflow is open source under the Apache 2.0 license and backed by the Linux Foundation. Agent judges, conversation simulation, evaluation datasets, tracing, and the UI are included at no cost. You pay only for your own infrastructure and for the LLM calls the judge model makes.",
  },
];

const faqJsonLd = {
  "@context": "https://schema.org",
  "@type": "FAQPage",
  mainEntity: faqs.map((faq) => ({
    "@type": "Question",
    name: faq.question,
    acceptedAnswer: {
      "@type": "Answer",
      text: faq.answerText || faq.answer,
    },
  })),
};

const softwareJsonLd = {
  "@context": "https://schema.org",
  "@type": "SoftwareApplication",
  name: "MLflow",
  applicationCategory: "DeveloperApplication",
  operatingSystem: "Cross-platform",
  offers: {
    "@type": "Offer",
    price: "0",
    priceCurrency: "USD",
  },
  description:
    "Open-source platform for agent evaluation, LLM evaluation, tracing, and experiment tracking.",
  url: "https://mlflow.org",
  license: "https://www.apache.org/licenses/LICENSE-2.0",
};

function CodeBlock({ code }: { code: string }) {
  return (
    <div
      className="rounded-lg border border-white/10 overflow-hidden"
      style={{ backgroundColor: CODE_BG, margin: "8px 0 24px" }}
    >
      <div className="flex items-center justify-between px-3 py-1.5 border-b border-white/10 bg-white/5">
        <span className="text-xs text-white/50 font-mono">python</span>
        <CopyButton code={code} />
      </div>
      <div className="p-3 overflow-x-auto">
        <Highlight theme={customNightOwl} code={code} language="python">
          {({ style, tokens, getLineProps, getTokenProps }) => (
            <pre
              className="text-xs font-mono !m-0 !p-0 text-left"
              style={{ ...style, backgroundColor: "transparent" }}
            >
              {tokens.map((line, i) => (
                <div key={i} {...getLineProps({ line })}>
                  {line.map((token, key) => (
                    <span key={key} {...getTokenProps({ token })} />
                  ))}
                </div>
              ))}
            </pre>
          )}
        </Highlight>
      </div>
    </div>
  );
}

function Table({ head, rows }: { head: string[]; rows: React.ReactNode[][] }) {
  const cell = {
    padding: "16px",
    color: "#3d3d3d",
    verticalAlign: "top" as const,
  };
  return (
    <div style={{ overflowX: "auto", margin: "32px 0" }}>
      <table
        style={{
          width: "100%",
          borderCollapse: "collapse",
          fontSize: "14px",
          lineHeight: "1.6",
        }}
      >
        <thead>
          <tr
            style={{
              backgroundColor: "#f8fafc",
              borderBottom: "2px solid #e2e8f0",
            }}
          >
            {head.map((h) => (
              <th
                key={h}
                style={{
                  ...cell,
                  textAlign: "left",
                  fontWeight: "600",
                  color: "#1a1a1a",
                }}
              >
                {h}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((row, i) => (
            <tr key={i} style={{ borderBottom: "1px solid #e2e8f0" }}>
              {row.map((c, j) => (
                <td key={j} style={cell}>
                  {c}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export default function AgentEvaluation() {
  const [openFaqIndex, setOpenFaqIndex] = useState<number | null>(0);

  return (
    <>
      <Head>
        <title>{SEO_TITLE}</title>
        <meta name="description" content={SEO_DESCRIPTION} />
        <meta property="og:title" content={SEO_TITLE} />
        <meta property="og:description" content={SEO_DESCRIPTION} />
        <meta property="og:type" content="website" />
        <meta property="og:url" content="https://mlflow.org/agent-evaluation" />
        <link rel="canonical" href="https://mlflow.org/agent-evaluation" />
        <script type="application/ld+json">{JSON.stringify(faqJsonLd)}</script>
        <script type="application/ld+json">
          {JSON.stringify(softwareJsonLd)}
        </script>
        <style>{`
          /* Import MLflow docs fonts */
          @import url('https://fonts.googleapis.com/css2?family=DM+Mono:ital,wght@0,300;0,400;0,500;1,300;1,400;1,500&family=DM+Sans:ital,opsz,wght@0,9..40,100..1000;1,9..40,100..1000&display=swap');

          /* Black header */
          header, nav {
            background: #000000 !important;
          }

          body {
            background: #ffffff;
            margin: 0;
            padding: 0;
            font-family: 'DM Sans', system-ui, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
          }
          .article-page {
            background: #ffffff;
            min-height: 100vh;
          }
          .article-container {
            max-width: 900px;
            margin: 0 auto;
            padding: 60px 24px 100px;
          }
          .article-container h1 {
            font-family: 'DM Sans', sans-serif;
            font-size: 3rem !important;
            font-weight: 700 !important;
            color: #1a1a1a !important;
            margin: 48px 0 32px 0 !important;
            line-height: 1.0 !important;
            letter-spacing: -0.03em !important;
          }
          .article-container h2 {
            font-family: 'DM Sans', sans-serif;
            font-size: 2rem;
            font-weight: 700;
            color: #1a1a1a;
            margin: 64px 0 32px 0;
            line-height: 1.2;
            letter-spacing: -0.01em;
          }
          .article-container h3 {
            font-family: 'DM Sans', sans-serif;
            font-size: 1.5rem;
            font-weight: 600;
            color: #1a1a1a;
            margin: 32px 0 16px 0;
            line-height: 1.2;
          }
          .article-container p {
            font-family: 'DM Sans', sans-serif;
            font-size: 16px;
            color: #3d3d3d;
            line-height: 1.7;
            margin: 0 0 24px 0;
          }
          .article-container strong {
            font-weight: 600;
            color: #1a1a1a;
          }
          .article-container a {
            color: #0194e2 !important;
            text-decoration: none;
            transition: all 0.2s ease;
          }
          .article-container a:hover {
            color: #0072b0 !important;
            text-decoration: underline;
          }
          .info-box a {
            color: #0194e2 !important;
            font-weight: 500;
          }
          .info-box a:hover {
            color: #0072b0 !important;
          }
          .article-container ul {
            list-style-type: disc;
            margin: 20px 0;
            padding-left: 24px;
            list-style-position: outside;
          }
          .article-container li {
            font-family: 'DM Sans', sans-serif;
            font-size: 16px;
            color: #3d3d3d;
            line-height: 1.7;
            margin-bottom: 20px;
            padding-left: 8px;
            text-wrap: pretty;
          }
          .article-container li a {
            font-weight: 600;
            color: #0194e2 !important;
          }
          .grid-2 {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(320px, 1fr));
            gap: 24px;
            margin: 40px 0 56px 0;
          }
          .card {
            background: #ffffff;
            border: 1px solid #e5e7eb;
            border-radius: 4px;
            padding: 32px;
            box-shadow: 0 0 0 1px rgba(50, 50, 93, 0.05), 0 0 14px 5px rgba(50, 50, 93, 0.08), 0 0 10px 3px rgba(0, 0, 0, 0.05);
            transition: all 0.3s ease;
          }
          .card:hover {
            box-shadow: 0 10px 30px rgba(0, 0, 0, 0.1);
            transform: translateY(-2px);
          }
          .card h3 {
            font-family: 'DM Sans', sans-serif;
            margin-top: 0 !important;
            margin-bottom: 32px !important;
            font-size: 1.3rem;
            font-weight: 600;
            color: #1a1a1a;
            line-height: 1.2;
          }
          .card p {
            font-family: 'DM Sans', sans-serif;
            margin-bottom: 14px;
            font-size: 14px;
            line-height: 1.5;
            color: #505050;
          }
          .card p:last-child {
            margin-bottom: 0;
          }
          .faq-list {
            margin: 32px 0;
          }
          .faq-item {
            border: 1px solid #e5e7eb;
            border-radius: 4px;
            margin-bottom: 16px;
            background: #ffffff;
            transition: all 0.2s ease;
          }
          .faq-item:hover {
            box-shadow: 0 2px 8px rgba(0, 0, 0, 0.08);
          }
          .faq-question {
            font-family: 'DM Sans', sans-serif;
            padding: 20px 24px;
            font-size: 18px;
            font-weight: 500;
            color: #1a1a1a;
            cursor: pointer;
            background: transparent;
            border: none;
            width: 100%;
            text-align: left;
            display: flex;
            justify-content: space-between;
            align-items: center;
            transition: background 0.2s ease;
          }
          .faq-question:hover {
            background: #f9fafb;
          }
          .faq-answer {
            font-family: 'DM Sans', sans-serif;
            padding: 0 24px 20px;
            font-size: 16px;
            color: #3d3d3d;
            line-height: 1.6;
          }
          .faq-chevron {
            transition: transform 0.2s ease;
            flex-shrink: 0;
            margin-left: 16px;
            color: #6b7280;
            font-size: 12px;
          }
          .faq-chevron.open {
            transform: rotate(180deg);
          }
          .info-box {
            background: rgb(238, 249, 253);
            border: 1px solid rgb(41, 120, 115);
            padding: 20px 24px;
            margin: 40px 0;
            border-radius: 5.6px;
          }
          .info-box p {
            font-family: 'DM Sans', sans-serif;
            margin: 0;
            font-size: 16px;
            line-height: 1.6;
            color: #1e293b;
          }
          .article-sidebar {
            position: fixed;
            top: 100px;
            left: calc(50% + 900px / 2 + 48px);
            width: 280px;
            max-height: calc(100vh - 120px);
            overflow-y: auto;
          }
          .article-sidebar .toc-title {
            font-family: 'DM Sans', sans-serif;
            font-size: 13px;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #9ca3af;
            margin: 0 0 12px 0;
          }
          .article-sidebar ul {
            margin: 0;
            padding: 0;
            list-style: none;
            border-left: 1px solid #e5e7eb;
          }
          .article-sidebar li {
            margin: 0;
            padding: 0;
          }
          .article-sidebar a {
            font-family: 'DM Sans', sans-serif;
            display: block;
            padding: 8px 0 8px 16px;
            font-size: 16px;
            color: #0194e2 !important;
            text-decoration: none !important;
            transition: all 0.15s ease;
            line-height: 1.4;
          }
          .article-sidebar a:hover {
            color: #0072b0 !important;
          }
          .article-sidebar .toc-divider {
            border: none;
            border-top: 1px solid #e5e7eb;
            margin: 12px 0 12px 0;
          }
          @media (max-width: 1600px) {
            .article-sidebar {
              display: none;
            }
          }
          @media (max-width: 768px) {
            .article-container {
              padding: 40px 20px 80px;
            }
            .article-container h1 {
              font-size: 36px !important;
              margin-bottom: 24px !important;
            }
            .article-container h2 {
              font-size: 28px;
              margin: 40px 0 20px 0;
            }
            .grid-2 {
              grid-template-columns: 1fr;
              gap: 20px;
            }
            .card {
              padding: 24px;
            }
            .faq-question {
              padding: 18px 20px;
              font-size: 17px;
            }
            .faq-answer {
              padding: 0 20px 20px;
              font-size: 16px;
            }
          }
        `}</style>
      </Head>

      <div className="article-page">
        <Header />

        <div className="article-container">
          <h1>Agent Evaluation</h1>

          <p>
            <strong>Agent evaluation</strong> measures whether an AI agent
            completes its task and whether it takes a sound path to get there. A
            complete agent evaluation scores the <strong>final answer</strong>,
            the <strong>trajectory</strong> (which tools the agent called, with
            which arguments, and how many times), and, for conversational
            agents, the <strong>whole conversation</strong> across turns.
          </p>

          <p>
            MLflow provides built-in LLM judges for each level, including{" "}
            <Link href={DOCS_TOOL_CALL + "correctness/"}>
              ToolCallCorrectness
            </Link>
            ,{" "}
            <Link href={DOCS_TOOL_CALL + "efficiency/"}>
              ToolCallEfficiency
            </Link>
            , and conversation judges such as ConversationCompleteness and
            UserFrustration. You run them with{" "}
            <code>mlflow.genai.evaluate()</code>, and{" "}
            <Link href="/agent-tracing">MLflow Tracing</Link> records every step
            so each score links to the exact tool calls behind it.
          </p>

          <p style={{ fontSize: "14px", color: "#6b7280" }}>
            Last updated: December 28, 2026
          </p>

          <figure style={{ margin: "40px 0" }}>
            <img
              src={AgentEvalResults}
              alt="MLflow evaluation run for a tool-calling agent, showing each test request with its response, token count, execution time, and pass or fail results for an exact-match scorer and a tool-usage scorer"
              style={{
                width: "100%",
                borderRadius: "8px",
                border: "1px solid #e5e7eb",
              }}
            />
            <figcaption
              style={{
                fontSize: "14px",
                color: "#6b7280",
                marginTop: "12px",
                textAlign: "center",
              }}
            >
              An MLflow evaluation run scores each agent task on its answer and
              its tool usage (from the MLflow agent evaluation guide).
            </figcaption>
          </figure>

          <div
            style={{
              background: "#f9fafb",
              border: "1px solid #e5e7eb",
              borderRadius: "8px",
              padding: "20px 24px",
              margin: "40px 0",
            }}
          >
            <p style={{ marginBottom: "12px" }}>
              <strong>Quick Navigation:</strong>
            </p>
            <ul style={{ margin: 0, paddingLeft: "24px" }}>
              <li style={{ marginBottom: "8px" }}>
                <a href="#why-agent-evaluation">
                  Why agent evaluation is different
                </a>
              </li>
              <li style={{ marginBottom: "8px" }}>
                <a href="#agent-metrics">Agent evaluation metrics</a>
              </li>
              <li style={{ marginBottom: "8px" }}>
                <a href="#how-to-evaluate-agents">How to evaluate an agent</a>
              </li>
              <li style={{ marginBottom: "8px" }}>
                <a href="#multi-turn">Evaluate multi-turn agents</a>
              </li>
              <li style={{ marginBottom: "8px" }}>
                <a href="#custom-judges">Custom agent judges</a>
              </li>
              <li style={{ marginBottom: "8px" }}>
                <a href="#production">From testing to production</a>
              </li>
              <li style={{ marginBottom: "0" }}>
                <a href="#faq">FAQ</a>
              </li>
            </ul>
          </div>

          <h2
            id="why-agent-evaluation"
            data-toc="Why agent evaluation is different"
          >
            Why Is Agent Evaluation Different from LLM Evaluation?
          </h2>

          <p>
            An agent decides what to do next at every step: which tool to call,
            what arguments to pass, whether to call another tool, and when to
            stop. A correct final answer can hide a wasteful or risky path, and
            a wrong answer is often caused by a single bad step deep in the run.
            Scoring only the final output tells you that something broke, not
            where.
          </p>

          <p>
            Agent evaluation reads the execution trace so each failure mode has
            its own check:
          </p>

          <Table
            head={["Failure mode", "What you see", "Check with"]}
            rows={[
              [
                <strong key="a">Wrong tool or arguments</strong>,
                "The agent calls a tool that cannot answer the request, or passes the wrong values",
                "ToolCallCorrectness",
              ],
              [
                <strong key="b">Redundant work</strong>,
                "The agent repeats the same or near-identical tool call",
                "ToolCallEfficiency",
              ],
              [
                <strong key="c">Wrong final answer</strong>,
                "The response misses facts a correct answer must contain",
                "Correctness",
              ],
              [
                <strong key="d">Broken rules</strong>,
                "The agent ignores a policy, tone, or format requirement",
                "Guidelines",
              ],
              [
                <strong key="e">Conversation goes wrong</strong>,
                "The user's requests are left unresolved, or the agent forgets earlier turns",
                "ConversationCompleteness, KnowledgeRetention",
              ],
            ]}
          />

          <h2 id="agent-metrics" data-toc="Agent evaluation metrics">
            What Metrics Does MLflow Provide for Agent Evaluation?
          </h2>

          <p>
            MLflow's{" "}
            <Link href={DOCS_EVAL + "scorers/llm-judge/predefined/"}>
              built-in judges
            </Link>{" "}
            cover single-turn agent runs and whole conversations. Turn-level
            judges score one trace; session-level judges score every trace in a
            conversation together.
          </p>

          <Table
            head={[
              "Judge",
              "Question it answers",
              "Scope",
              "Needs ground truth?",
            ]}
            rows={[
              [
                <code key="1">ToolCallCorrectness</code>,
                "Did the agent call the right tools with the right arguments?",
                "Turn",
                "Optional (expected tool calls)",
              ],
              [
                <code key="2">ToolCallEfficiency</code>,
                "Did the agent avoid redundant tool calls?",
                "Turn",
                "No",
              ],
              [
                <code key="3">Correctness</code>,
                "Does the response contain the expected facts?",
                "Turn",
                "Yes (expected facts or response)",
              ],
              [
                <code key="4">Guidelines</code>,
                "Does the response follow the rules you wrote?",
                "Turn",
                "No",
              ],
              [
                <code key="5">ConversationCompleteness</code>,
                "Were all of the user's requests addressed by the end?",
                "Session",
                "No",
              ],
              [
                <code key="6">UserFrustration</code>,
                "Did the user get frustrated, and was it resolved?",
                "Session",
                "No",
              ],
              [
                <code key="7">KnowledgeRetention</code>,
                "Does the agent keep facts the user gave in earlier turns?",
                "Session",
                "No",
              ],
              [
                <code key="8">ConversationalToolCallEfficiency</code>,
                "Was tool usage efficient across the whole conversation?",
                "Session",
                "No",
              ],
            ]}
          />

          <p>
            The tool-call judges read tool calls from the trace, so your agent's
            tools need spans of type <code>TOOL</code>. MLflow{" "}
            <Link href={MLFLOW_GENAI_DOCS_URL + "tracing/integrations/"}>
              autologging integrations
            </Link>{" "}
            record these for supported agent frameworks.
          </p>

          <h2 id="how-to-evaluate-agents" data-toc="How to evaluate an agent">
            How Do You Evaluate an AI Agent with MLflow?
          </h2>

          <p>
            The workflow has three steps: trace the agent, define tasks with
            expectations, and run the judges.
          </p>

          <h3>Step 1: Trace your agent</h3>

          <p>
            Turn on autologging for your framework and wrap the agent in a
            function that MLflow can call. This example uses the OpenAI Agents
            SDK; MLflow runs each prediction in a thread pool, so a synchronous
            wrapper does not slow evaluation down.
          </p>

          <CodeBlock
            code={`import mlflow
from agents import Agent, Runner, function_tool

mlflow.openai.autolog()  # records the agent's LLM and tool calls


@function_tool
def get_weather(location: str) -> str:
    """Returns the current weather for a city."""
    return f"It is sunny in {location}."  # Replace with a real API call


agent = Agent(
    name="Weather Agent",
    instructions="Answer weather questions using the get_weather tool.",
    tools=[get_weather],
)


def predict_fn(query: str) -> str:
    return Runner.run_sync(agent, query).final_output`}
          />

          <h3>Step 2: Define tasks and expectations</h3>

          <p>
            Each record has <code>inputs</code> (the arguments to your{" "}
            <code>predict_fn</code>) and optional <code>expectations</code>. Add{" "}
            <code>expected_tool_calls</code> when you know which tools a correct
            run should use.
          </p>

          <CodeBlock
            code={`eval_dataset = [
    {
        "inputs": {"query": "What's the weather in San Francisco?"},
        "expectations": {
            "expected_tool_calls": [
                {"name": "get_weather", "arguments": {"location": "San Francisco, CA"}},
            ]
        },
    },
    {
        "inputs": {"query": "Do I need an umbrella in Tokyo today?"},
        "expectations": {
            "expected_tool_calls": [
                {"name": "get_weather", "arguments": {"location": "Tokyo, Japan"}},
            ]
        },
    },
]`}
          />

          <h3>Step 3: Run the agent judges</h3>

          <CodeBlock
            code={`from mlflow.genai.scorers import (
    Guidelines,
    ToolCallCorrectness,
    ToolCallEfficiency,
)

results = mlflow.genai.evaluate(
    data=eval_dataset,
    predict_fn=predict_fn,
    scorers=[
        ToolCallCorrectness(),
        ToolCallEfficiency(),
        Guidelines(
            name="cites_location",
            guidelines="The response must name the city it reports on.",
        ),
    ],
)`}
          />

          <p>
            Open the run in the MLflow UI to see each task's scores, filter to
            failures, and click through to the trace to see the exact tool
            calls. Run the same dataset after every change to your prompt,
            tools, or model, and compare runs side by side. For larger test
            sets, store records in a versioned{" "}
            <Link href={MLFLOW_GENAI_DOCS_URL + "datasets/"}>
              evaluation dataset
            </Link>
            .
          </p>

          <h2 id="multi-turn" data-toc="Evaluate multi-turn agents">
            How Do You Evaluate Multi-Turn Conversational Agents?
          </h2>

          <p>
            Some qualities exist only across a conversation: whether the user's
            goal was met, whether the agent remembered what it was told, and
            whether the user left frustrated. MLflow's session-level judges read
            every trace in a conversation, grouped by{" "}
            <Link
              href={MLFLOW_GENAI_DOCS_URL + "tracing/track-users-sessions/"}
            >
              session ID
            </Link>
            .
          </p>

          <p>
            To test an agent before it has real users,{" "}
            <Link href={DOCS_SIMULATION}>
              <code>ConversationSimulator</code>
            </Link>{" "}
            plays a simulated user with a goal and an optional persona, and
            MLflow evaluates the resulting conversations:
          </p>

          <CodeBlock
            code={`from mlflow.genai.simulators import ConversationSimulator
from mlflow.genai.scorers import ConversationCompleteness, UserFrustration

simulator = ConversationSimulator(
    test_cases=[
        {"goal": "Plan what to wear for a trip to Tokyo"},
        {"goal": "Find out why the forecast changed", "persona": "Impatient traveler"},
    ],
    max_turns=5,
)


def chat_fn(input: list[dict], **kwargs) -> str:
    # input is the conversation so far as a list of {"role", "content"} messages
    return Runner.run_sync(agent, input).final_output


results = mlflow.genai.evaluate(
    data=simulator,
    predict_fn=chat_fn,
    scorers=[ConversationCompleteness(), UserFrustration()],
)`}
          />

          <p>
            To score conversations you have already traced, pass them from{" "}
            <code>mlflow.search_traces()</code> as <code>data</code> instead.
            See <Link href={DOCS_MULTI_TURN}>Evaluate Conversations</Link> for
            details. Multi-turn evaluation is currently marked experimental.
          </p>

          <h2 id="custom-judges" data-toc="Custom agent judges">
            How Do You Write Custom Agent Evaluation Judges?
          </h2>

          <p>
            Built-in judges cover common failures. For behavior specific to your
            agent, such as "always confirm before cancelling an order", create a{" "}
            <Link href={DOCS_CUSTOM_JUDGE}>custom judge</Link> with{" "}
            <code>make_judge()</code>. Including <code>{"{{ trace }}"}</code> in
            the instructions makes it a trace-based judge that explores the full
            execution trace, not only the inputs and outputs.
          </p>

          <CodeBlock
            code={`from typing import Literal

from mlflow.genai.judges import make_judge

confirms_before_cancel = make_judge(
    name="confirms_before_cancel",
    instructions=(
        "Analyze the execution {{ trace }}. If the agent called the "
        "cancel_order tool, check that it asked the user to confirm first."
    ),
    feedback_value_type=Literal["yes", "no", "not applicable"],
    model="openai:/gpt-5-mini",  # trace-based judges need a model
)`}
          />

          <p>
            For deterministic checks, such as a cap on the number of tool calls,
            write a{" "}
            <Link href={DOCS_EVAL + "scorers/custom/"}>code-based scorer</Link>{" "}
            with the <code>@scorer</code> decorator. To reuse metrics from other
            libraries, MLflow offers{" "}
            <Link href={DOCS_EVAL + "scorers/third-party/"}>
              third-party scorer integrations
            </Link>{" "}
            that run through the same <code>mlflow.genai.evaluate()</code> call.
            Because judges are models too, validate them against your own
            verdicts and{" "}
            <Link href="/llm-as-a-judge">align them with human feedback</Link>{" "}
            before using their scores as a release gate.
          </p>

          <h2 id="production" data-toc="From testing to production">
            How Does Agent Evaluation Carry into Production?
          </h2>

          <p>
            The same judges you use in testing can score live traffic. With{" "}
            <Link href={DOCS_EVAL + "automatic-evaluations/"}>
              automatic evaluation
            </Link>
            , MLflow runs your judges on traces and conversations as they are
            logged, so issues such as unresolved user frustration show up
            without a separate evaluation job. You can also pull production
            traces into an{" "}
            <Link href={DOCS_EVAL + "running-evaluation/traces/"}>
              offline evaluation
            </Link>{" "}
            to reproduce a failure, then add it to your test set so the fix
            stays fixed. See{" "}
            <Link href="/agent-observability">agent observability</Link> for
            monitoring agents in production.
          </p>

          <div className="info-box">
            <p>
              <strong>
                MLflow is the open source AI engineering platform for agents,
                LLMs, and ML models.
              </strong>{" "}
              It is licensed under Apache 2.0 and backed by the Linux
              Foundation, so agent evaluation, tracing, and datasets run on your
              own infrastructure with no per-evaluation fees.{" "}
              <Link href={DOCS_AGENTS}>Read the agent evaluation guide →</Link>
            </p>
          </div>

          <h2 id="faq">Frequently Asked Questions</h2>

          <div className="faq-list">
            {faqs.map((faq, index) => (
              <div key={index} className="faq-item">
                <button
                  className="faq-question"
                  onClick={() =>
                    setOpenFaqIndex(openFaqIndex === index ? null : index)
                  }
                >
                  <span>{faq.question}</span>
                  <span
                    className={`faq-chevron ${openFaqIndex === index ? "open" : ""}`}
                  >
                    ▼
                  </span>
                </button>
                {openFaqIndex === index && (
                  <div className="faq-answer">{faq.answer}</div>
                )}
              </div>
            ))}
          </div>

          <h2>Related Resources</h2>

          <ul>
            <li>
              <Link href={DOCS_AGENTS}>Agent Evaluation Documentation</Link>
            </li>
            <li>
              <Link href="/llm-evaluation">LLM Evaluation</Link>
            </li>
            <li>
              <Link href="/llm-as-a-judge">LLM as a Judge</Link>
            </li>
            <li>
              <Link href="/rag-evaluation">RAG Evaluation</Link>
            </li>
            <li>
              <Link href="/agent-tracing">Agent Tracing</Link>
            </li>
            <li>
              <Link href="/agent-observability">Agent Observability</Link>
            </li>
            <li>
              <Link href="/top-5-agent-evaluation-frameworks">
                Top Agent Evaluation Frameworks
              </Link>
            </li>
            <li>
              <Link href="/genai">MLflow for Agents and LLMs Overview</Link>
            </li>
          </ul>
        </div>

        <ArticleSidebar />
        <SocialLinksFooter />
      </div>
    </>
  );
}
