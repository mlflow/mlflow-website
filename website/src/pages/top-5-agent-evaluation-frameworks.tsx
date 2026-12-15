// Research date: 2026-03-31
import Head from "@docusaurus/Head";
import Link from "@docusaurus/Link";
import { Highlight } from "prism-react-renderer";
import { Header } from "../components/Header/Header";
import { ArticleSidebar } from "../components/ArticleSidebar/ArticleSidebar";
import { MLFLOW_GENAI_DOCS_URL } from "@site/src/constants";
import { CopyButton } from "../components/CodeSnippet/CopyButton";
import { customNightOwl, CODE_BG } from "../components/CodeSnippet/codeTheme";

/* ───────── images ───────── */
import ArizePhoenixUI from "@site/static/img/arize-phoenix-alternative/arize-phoenix-ui.png";
import LangsmithEvalUI from "@site/static/img/langsmith-alternative/langsmith-eval-ui.png";
import RagasEvalUI from "@site/static/img/top-5-eval/ragas-eval-ui.png";
import DeepEvalUI from "@site/static/img/top-5-eval/deepeval-eval-ui.png";

/* ───────── data ───────── */

const quickComparisonRows: [string, string, string, string, string, string][] =
  [
    ["Capability", "MLflow", "DeepEval", "Ragas", "Arize Phoenix", "LangSmith"],
    [
      "Open Source",
      "✔️ (Apache 2.0)",
      "✔️ (Apache 2.0)",
      "✔️ (Apache 2.0)",
      "Source-available (ELv2)",
      "SDK only (MIT)",
    ],
    ["Multi-Turn Evaluation", "✔️", "✔️", "✔️", "✔️", "✔️"],
    [
      "Online Monitoring",
      "✔️",
      "✔️ (Confident AI)",
      "Not stated in docs",
      "✔️",
      "✔️",
    ],
    [
      "Visualization",
      "✔️",
      "Requires Confident AI",
      "Not stated in docs",
      "✔️",
      "✔️",
    ],
  ];

/* ───────── components ───────── */

function QuickComparisonTable({
  rows,
}: {
  rows: [string, string, string, string, string, string][];
}) {
  const [header, ...body] = rows;
  return (
    <div className="comparison-table-wrap">
      <table className="comparison-table">
        <thead>
          <tr>
            {header.map((cell, i) => (
              <th
                key={i}
                style={i === 1 ? { background: "#e0f2fe" } : undefined}
              >
                {cell}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {body.map((row, i) => (
            <tr key={i}>
              {row.map((cell, j) => (
                <td
                  key={j}
                  className={j === 0 ? "feature-cell" : ""}
                  style={j === 1 ? { background: "#f0f9ff" } : undefined}
                >
                  {cell}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function ProsConsTable({ pros, cons }: { pros: string[]; cons: string[] }) {
  const maxLen = Math.max(pros.length, cons.length);
  return (
    <table className="pros-cons-table">
      <thead>
        <tr>
          <th>Pros</th>
          <th>Cons</th>
        </tr>
      </thead>
      <tbody>
        {Array.from({ length: maxLen }).map((_, i) => (
          <tr key={i}>
            <td>{pros[i] || ""}</td>
            <td>{cons[i] || ""}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

function SingleCodeBlock({ code }: { code: string }) {
  return (
    <div className="code-tabs">
      <div className="code-tabs-header">
        <button className="code-tab active">MLflow</button>
      </div>
      <div style={{ padding: 0 }}>
        <div className="code-side" style={{ borderRight: "none" }}>
          <div className="code-side-header">
            <span className="code-side-label">
              <span className="code-logo-inline">MLflow</span>
            </span>
            <CopyButton code={code} />
          </div>
          <Highlight theme={customNightOwl} code={code} language="python">
            {({ tokens, getLineProps, getTokenProps }) => (
              <pre className="code-tabs-pre" style={{ background: CODE_BG }}>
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
    </div>
  );
}

/* ───────── page ───────── */

export default function Top5AgentEvaluationFrameworks() {
  return (
    <>
      <Head>
        <title>Top 5 Agent Evaluation Tools in 2026 | MLflow</title>
        <meta
          name="description"
          content="Compare the best agent evaluation frameworks for testing, scoring, and improving AI agents. See how MLflow, DeepEval, Ragas, Arize Phoenix, and LangSmith stack up on metrics, multi-turn support, and CI/CD integration."
        />
        <style>{`
          @import url('https://fonts.googleapis.com/css2?family=DM+Mono:ital,wght@0,300;0,400;0,500;1,300;1,400;1,500&family=DM+Sans:ital,opsz,wght@0,9..40,100..1000;1,9..40,100..1000&display=swap');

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
            margin: 48px 0 16px 0 !important;
            line-height: 1.0 !important;
            letter-spacing: -0.03em !important;
          }
          .article-container .subtitle {
            font-family: 'DM Sans', sans-serif;
            font-size: 18px;
            color: #505050;
            line-height: 1.6;
            margin: 0 0 48px 0;
          }
          .article-container h2 {
            font-family: 'DM Sans', sans-serif;
            font-size: 2rem;
            font-weight: 700;
            color: #1a1a1a;
            margin: 64px 0 24px 0;
            padding-bottom: 12px;
            border-bottom: 1px solid #e0e0e0;
            line-height: 1.2;
            letter-spacing: -0.01em;
          }
          .article-container h3 {
            font-family: 'DM Sans', sans-serif;
            font-size: 1.5rem;
            font-weight: 600;
            color: #1a1a1a;
            margin: 32px 0 16px 0 !important;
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
          .article-container a strong {
            color: inherit;
          }
          .article-container ul {
            list-style-type: disc;
            margin: 12px 0 24px 0;
            padding-left: 24px;
            list-style-position: outside;
          }
          .article-container li {
            font-family: 'DM Sans', sans-serif;
            font-size: 16px;
            color: #3d3d3d;
            line-height: 1.7;
            margin-bottom: 8px;
            padding-left: 4px;
          }

          /* Screenshot images */
          .screenshot-wrap {
            margin: 24px 0 32px 0;
            border-radius: 8px;
            overflow: hidden;
            border: 1px solid #e5e7eb;
            box-shadow: 0 0 0 1px rgba(50, 50, 93, 0.05), 0 4px 20px rgba(50, 50, 93, 0.1);
          }
          .screenshot-wrap img {
            display: block;
            width: 100%;
            height: auto;
          }

          /* TL;DR recommendation card */
          .recommendation-card {
            background: linear-gradient(135deg, #f0f9ff 0%, #e8f4fd 100%);
            border: 2px solid #0194e2;
            border-radius: 8px;
            padding: 32px;
            margin: 32px 0 56px 0;
            box-shadow: 0 0 0 1px rgba(1, 148, 226, 0.1), 0 4px 20px rgba(1, 148, 226, 0.08);
          }
          .recommendation-card h3 {
            margin-top: 0 !important;
            margin-bottom: 12px !important;
            font-size: 1.3rem;
            color: #0072b0;
          }
          .recommendation-card p {
            margin-bottom: 0;
          }

          /* Tool cards */
          .tool-card {
            border: 1px solid #e5e7eb;
            border-radius: 8px;
            padding: 32px;
            margin: 24px 0 40px 0;
            box-shadow: 0 0 0 1px rgba(50, 50, 93, 0.05), 0 0 14px 5px rgba(50, 50, 93, 0.08), 0 0 10px 3px rgba(0, 0, 0, 0.05);
          }
          .tool-card.highlight {
            border-color: #0194e2;
            border-width: 2px;
          }
          .tool-card h3 {
            margin-top: 0 !important;
          }

          /* Comparison tables */
          .comparison-table-wrap {
            width: 100%;
            overflow-x: auto;
            margin: 16px 0 40px 0;
          }
          .comparison-table {
            width: 100%;
            border-collapse: collapse;
            font-family: 'DM Sans', sans-serif;
            font-size: 14px;
          }
          .comparison-table thead th {
            text-align: left;
            padding: 12px 16px;
            border-bottom: 2px solid #e5e7eb;
            color: #1a1a1a;
            font-weight: 600;
            background: #f9fafb;
            white-space: nowrap;
          }
          .comparison-table tbody td {
            padding: 12px 16px;
            border-bottom: 1px solid #f0f0f0;
            color: #505050;
            vertical-align: top;
          }
          .comparison-table tbody td.feature-cell {
            color: #1a1a1a;
            font-weight: 500;
          }
          .comparison-table tbody tr:hover {
            background: #f9fafb;
          }

          /* Code tabs */
          .code-tabs {
            margin: 24px 0 40px 0;
            border-radius: 8px;
            overflow: hidden;
            border: none;
            background: #111318;
          }
          .code-tabs-header {
            display: flex;
            align-items: center;
            gap: 0;
            background: #1e1e2e;
            border-bottom: 1px solid rgba(255,255,255,0.1);
            padding: 0 12px;
          }
          .code-tab {
            font-family: 'DM Sans', sans-serif;
            font-size: 13px;
            font-weight: 500;
            padding: 10px 16px;
            background: transparent;
            border: none;
            color: rgba(255,255,255,0.5);
            cursor: pointer;
            border-bottom: 2px solid transparent;
            transition: all 0.2s ease;
          }
          .code-tab:hover {
            color: rgba(255,255,255,0.8);
          }
          .code-tab.active {
            color: #ffffff;
            border-bottom-color: #0194e2;
          }
          .code-side {
            display: flex;
            flex-direction: column;
            min-width: 0;
          }
          .code-side-header {
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding: 8px 16px;
            background: #111318;
            border-bottom: 1px solid rgba(255,255,255,0.08);
          }
          .code-side-label {
            display: flex;
            align-items: center;
          }
          .code-logo-inline {
            display: flex;
            align-items: center;
            gap: 6px;
            font-family: 'DM Sans', sans-serif;
            font-size: 13px;
            font-weight: 600;
            color: #ffffff;
          }
          .code-tabs-pre {
            margin: 0 !important;
            padding: 16px 16px !important;
            font-family: 'DM Mono', monospace !important;
            font-size: 12px !important;
            line-height: 1.6 !important;
            overflow-x: auto;
            flex: 1;
          }

          /* Pros/Cons table */
          .pros-cons-table {
            width: 100%;
            border-collapse: collapse;
            font-family: 'DM Sans', sans-serif;
            font-size: 15px;
            margin: 24px 0 32px 0;
          }
          .pros-cons-table thead th {
            text-align: left;
            padding: 12px 16px;
            border-bottom: 2px solid #e5e7eb;
            font-weight: 600;
            background: #f9fafb;
            width: 50%;
          }
          .pros-cons-table thead th:first-child {
            color: #15803d;
          }
          .pros-cons-table thead th:last-child {
            color: #b91c1c;
          }
          .pros-cons-table tbody td {
            padding: 10px 16px;
            border-bottom: 1px solid #f0f0f0;
            color: #3d3d3d;
            vertical-align: top;
            line-height: 1.6;
          }

          /* Best-for badges */
          .best-for {
            background: #f0f9ff;
            border-left: 3px solid #0194e2;
            padding: 12px 16px;
            margin: 16px 0 0 0;
            border-radius: 0 4px 4px 0;
            font-size: 15px;
            color: #3d3d3d;
          }
          .best-for strong {
            color: #0072b0;
          }

          /* TL;DR box */
          .tldr-box {
            background: #fafafa;
            border: 1px solid #e5e7eb;
            border-radius: 12px;
            padding: 24px 28px;
            margin: 32px 0 48px 0;
            position: relative;
            overflow: hidden;
          }
          .tldr-box::before {
            content: '';
            position: absolute;
            top: 0;
            left: 0;
            width: 3px;
            height: 100%;
            background: linear-gradient(180deg, #1a1a1a 0%, #6b7280 100%);
          }
          .tldr-label {
            display: inline-block;
            font-family: 'DM Mono', monospace;
            font-size: 11px;
            font-weight: 500;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: #0072b0;
            background: #e8f4fd;
            padding: 3px 10px;
            border-radius: 4px;
            margin-bottom: 14px;
          }
          .article-container .tldr-box p {
            font-size: 15px;
            margin-bottom: 10px;
            line-height: 1.7;
          }
          .article-container .tldr-box p:last-child {
            margin-bottom: 0;
          }

          /* Per-product FAQ */
          .product-faq {
            margin: 24px 0 0 0;
          }
          .product-faq summary {
            font-family: 'DM Sans', sans-serif;
            font-size: 15px;
            font-weight: 600;
            color: #1a1a1a;
            cursor: pointer;
            padding: 10px 0;
            border-bottom: 1px solid #f0f0f0;
            list-style: none;
          }
          .product-faq summary::-webkit-details-marker {
            display: none;
          }
          .product-faq summary::before {
            content: '+';
            display: inline-block;
            width: 20px;
            font-weight: 400;
            color: #6b7280;
          }
          .product-faq details[open] > summary::before {
            content: '\u2212';
          }
          .article-container .product-faq p {
            font-size: 14px;
            color: #4b5563;
            margin: 8px 0 16px 20px;
            line-height: 1.7;
          }

          /* Related resources */
          .related-resources ul {
            list-style-type: none;
            padding-left: 0;
          }
          .related-resources li {
            padding-left: 0;
            margin-bottom: 12px;
          }
          .related-resources li a {
            font-weight: 500;
          }

          /* Sidebar TOC */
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

          @media (max-width: 1400px) {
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
              margin-bottom: 12px !important;
            }
            .article-container h2 {
              font-size: 28px;
              margin: 40px 0 20px 0;
            }
          }
        `}</style>
      </Head>

      <div className="article-page">
        <Header />

        <div className="article-container">
          <h1>Top 5 Agent Evaluation Tools in 2026</h1>
          <p className="subtitle">
            This guide compares five agent evaluation tools: MLflow, DeepEval,
            Ragas, Arize Phoenix, and LangSmith. Each one scores agent steps and
            conversations, but they differ in whether they are a library or a
            platform. Last updated 2026-12-15.
          </p>

          <div
            style={{
              margin: "40px 0",
              borderRadius: "8px",
              overflow: "hidden",
              border: "1px solid #e5e7eb",
            }}
          >
            <video width="100%" controls autoPlay loop muted playsInline>
              <source
                src="https://mlflow.org/docs/latest/images/mlflow-3/eval-monitor/evaluation-result-video.mp4"
                type="video/mp4"
              />
              Your browser does not support the video tag.
            </video>
          </div>

          <div className="tldr-box">
            <span className="tldr-label">TL;DR</span>
            <p>
              <strong>
                <Link to="/">MLflow</Link>
              </strong>{" "}
              is an open source AI engineering platform under the Apache 2.0
              license. It supports both rule-based and LLM judge custom metrics,
              and lets human reviewers label results that can then be used to
              align LLM judges. MLflow is listed first because the authors of
              this page maintain it. The order is not a ranking.
            </p>
            <p>
              <strong>Alternatives:</strong>{" "}
              <Link to="https://deepeval.com/">DeepEval</Link> for pytest-style
              CI/CD testing, <Link to="https://docs.ragas.io/">Ragas</Link> for
              RAG-focused metrics,{" "}
              <Link to="https://phoenix.arize.com/">Arize Phoenix</Link> for
              teams extending their existing ML observability to LLM evaluation.
              MLflow can use DeepEval, Ragas, and Phoenix metrics as scorers.
            </p>
          </div>

          {/* What to Look For */}
          <h2 id="what-to-look-for" data-toc="What to Look For">
            What to Look For in an Agent Evaluation Tool
          </h2>
          <p>
            Every framework on this list can score LLM outputs. The real
            question is how deeply they can evaluate agent behavior, and how
            well they integrate with the rest of your development workflow.
            Before comparing tools, here are the four capabilities that separate
            production-grade evaluation from basic output checking.
          </p>

          <h3>1. Comprehensive, high-quality built-in metrics</h3>
          <p>
            Built-in metrics are a good start, but almost every real project
            requires some sort of custom evaluation criteria. The framework must
            make it easy to define both rule-based checks (format validation,
            tool call verification) and LLM judges (for nuanced dimensions like
            helpfulness and safety). Lacking this capability significantly
            limits the value of evaluation.
          </p>

          <h3>2. A path from manual feedback to automated evaluation</h3>
          <p>
            Human feedback is the ground truth for agent quality. But manually
            reviewing every response does not scale. Look for frameworks that
            let you collect human labels on a sample of outputs and then
            automatically improve your automated judges to match those human
            assessments. This lets you start with human review and gradually
            shift to automated evaluation without sacrificing accuracy.
          </p>

          <h3>3. Multi-turn and conversation-level evaluation</h3>
          <p>
            Real agents are conversational. A single-turn eval setup that tests
            one request and one response misses most of how agents actually
            behave in production: clarifying questions, follow-ups, context
            carried across turns, and recovering from earlier mistakes. The
            framework should be able to evaluate a full conversation as a unit,
            score quality across turns, and ideally simulate synthetic
            conversations for test coverage beyond your labeled dataset.
          </p>

          <h3>4. A feedback loop between production and development</h3>
          <p>
            Test datasets are necessary but not sufficient. Production traffic
            behaves differently from your test set, models drift, and user
            behavior shifts over time. Look for frameworks that close the gap:
            production traces should be convertible into evaluation datasets,
            quality regressions should surface as actionable signals, and the
            cycle from "found a problem in production" to "verified the fix in
            staging" should be short.
          </p>

          <h3>5. Intuitive visualization</h3>
          <p>
            Numbers alone are not enough. When scores drop or an edge case
            surfaces, you need to quickly understand why. Look for frameworks
            that display trace timelines, per-turn scores, and metric breakdowns
            in a clear UI rather than requiring you to dig through JSON logs or
            build your own dashboards.
          </p>

          {/* Quick Comparison Table */}
          <h2 id="quick-comparison" data-toc="Quick Comparison">
            Quick Comparison
          </h2>
          <QuickComparisonTable rows={quickComparisonRows} />
          <p style={{ fontSize: "13px", marginTop: "-28px" }}>
            "Not stated in docs" means the cell could not be confirmed from the
            project's current documentation.
          </p>

          {/* ───── 1. MLflow ───── */}
          <h2 id="mlflow" data-toc="1. MLflow">
            1. MLflow - An Evaluation and Tracing Platform
          </h2>
          <p>
            <strong>
              <Link to="/">MLflow</Link>
            </strong>{" "}
            is an open source AI engineering platform, part of the Linux
            Foundation, with an{" "}
            <Link to={`${MLFLOW_GENAI_DOCS_URL}eval-monitor/`}>
              evaluation system
            </Link>{" "}
            designed for the agent development loop. Unlike standalone
            evaluation libraries that score outputs in isolation, MLflow's{" "}
            <Link to={`${MLFLOW_GENAI_DOCS_URL}concepts/scorers/`}>
              scorer (LLM judge) framework
            </Link>{" "}
            evaluates full execution traces, including tool calls.
          </p>
          <p>
            Combined with{" "}
            <Link to={`${MLFLOW_GENAI_DOCS_URL}tracing/`}>tracing</Link>,{" "}
            <Link
              to={`${MLFLOW_GENAI_DOCS_URL}prompt-registry/optimize-prompts/`}
            >
              prompt optimization
            </Link>
            , and the <Link to="/ai-gateway">AI Gateway</Link>, MLflow covers
            evaluation, tracing, and improvement in one project.
          </p>
          <div
            style={{
              margin: "24px 0",
              borderRadius: "8px",
              overflow: "hidden",
              border: "1px solid #e5e7eb",
            }}
          >
            <video width="100%" controls autoPlay loop muted playsInline>
              <source
                src="https://mlflow.org/docs/latest/images/mlflow-3/eval-monitor/evaluation-result-video.mp4"
                type="video/mp4"
              />
              Your browser does not support the video tag.
            </video>
          </div>

          <h4 style={{ color: "black" }}>
            Trace-Aware Scorers for Agent Steps
          </h4>
          <p>
            MLflow's evaluation API,{" "}
            <Link
              to={`${MLFLOW_GENAI_DOCS_URL}eval-monitor/running-evaluation/agents/`}
            >
              <code>mlflow.genai.evaluate()</code>
            </Link>
            , is designed to evaluate agents as they run. Scorers receive the
            execution trace, not just the final output. Built-in tool-call
            scorers such as ToolCallCorrectness and ToolCallEfficiency check
            individual tool calls, and you can write custom scorers in Python
            with the <code>@scorer</code> decorator.
          </p>

          <h4 style={{ color: "black" }}>
            LLM Judge Alignment with Human Labels
          </h4>
          <p>
            An LLM judge is only useful if its scores match reviewer judgment.
            MLflow's{" "}
            <Link
              to={`${MLFLOW_GENAI_DOCS_URL}eval-monitor/scorers/llm-judge/alignment/`}
            >
              <code>align()</code> API
            </Link>{" "}
            tunes a judge against your human labels. MemAlign is the default
            optimizer, and SIMBA is available as an alternative.
          </p>

          <h4 style={{ color: "black" }}>Native Library Integrations</h4>
          <p>
            MLflow integrates with DeepEval, Ragas, Arize Phoenix, TruLens, and
            Guardrails AI as third-party scorers, so you can use their metrics
            inside <code>mlflow.genai.evaluate()</code> without custom glue
            code. All scorer results are tracked and visualized in the MLflow UI
            alongside traces and experiments. MLflow's{" "}
            <Link
              to={`${MLFLOW_GENAI_DOCS_URL}eval-monitor/ai-insights/detect-issues`}
            >
              issue detection
            </Link>{" "}
            uses LLMs to label and cluster analyses into issues, so reviewers
            can find quality problems without reading every trace.
          </p>

          <ProsConsTable
            pros={[
              "Open source under Apache 2.0, part of the Linux Foundation",
              "Native integration with DeepEval, Ragas, Phoenix, TruLens, and Guardrails AI as scorers",
              "Built-in human feedback collection and LLM judge alignment",
            ]}
            cons={[
              "Broader feature set than single-purpose eval libraries, which may not be needed for simple use cases",
            ]}
          />

          <div className="best-for">
            <strong>Best for:</strong> Teams that want metrics from several
            evaluation libraries, custom LLM judges, and human-label alignment
            in one open source tool. The same project also covers tracing and
            prompt optimization.
          </div>

          <div className="product-faq">
            <details>
              <summary>
                How does MLflow evaluate agent traces, not just outputs?
              </summary>
              <p>
                MLflow's scorer framework receives the execution trace from{" "}
                <Link to={`${MLFLOW_GENAI_DOCS_URL}tracing/`}>
                  MLflow Tracing
                </Link>
                , including tool calls and LLM invocations. Built-in tool-call
                scorers such as ToolCallCorrectness and ToolCallEfficiency check
                individual calls, and custom scorers can read any part of the
                trace.
              </p>
            </details>
            <details>
              <summary>Can I use MLflow with other eval libraries?</summary>
              <p>
                Yes. MLflow integrates with DeepEval, Ragas, Arize Phoenix,
                TruLens, and Guardrails AI as third-party scorers. You can use
                their metrics within{" "}
                <Link
                  to={`${MLFLOW_GENAI_DOCS_URL}eval-monitor/running-evaluation/agents/`}
                >
                  <code>mlflow.genai.evaluate()</code>
                </Link>
                , with results kept in MLflow.
              </p>
            </details>
            <details>
              <summary>Does MLflow evaluation work in CI/CD?</summary>
              <p>
                Yes. <code>mlflow.genai.evaluate()</code> can be called from any
                Python script, including CI/CD pipelines. Evaluation results are
                logged to the MLflow tracking server.
              </p>
            </details>
            <details>
              <summary>
                What is prompt optimization and how does it connect to
                evaluation?
              </summary>
              <p>
                MLflow's{" "}
                <Link
                  to={`${MLFLOW_GENAI_DOCS_URL}prompt-registry/optimize-prompts/`}
                >
                  prompt optimization
                </Link>{" "}
                uses optimizers such as GEPA to find better prompts based on
                your evaluation criteria. After running evaluation and
                identifying quality issues, you feed the results into the
                optimizer, which explores prompt variations and selects the ones
                that score highest on your metrics.
              </p>
            </details>
          </div>

          {/* ───── 2. DeepEval ───── */}
          <h2 id="deepeval" data-toc="2. DeepEval">
            2. DeepEval - Pytest-Style Agent Evaluation
          </h2>
          <p>
            <strong>
              <Link to="https://deepeval.com/">DeepEval</Link>
            </strong>{" "}
            is an open source (Apache 2.0) LLM evaluation framework from
            Confident AI. It plugs into pytest, so{" "}
            <code>deepeval test run</code> collects and runs your evaluation
            files the same way pytest does. It supports single-turn evaluation
            and multi-turn threads.
          </p>
          <div className="screenshot-wrap">
            <img
              src={DeepEvalUI}
              alt="DeepEval documentation showing evaluation framework features and getting started guide"
            />
          </div>

          <h4 style={{ color: "black" }}>
            Evaluation Tests in Your CI/CD Pipeline
          </h4>
          <p>
            You write evaluation tests with the same tooling Python developers
            already use, and run them with <code>deepeval test run</code>.
            Evaluation can then run alongside your existing test suite on every
            pull request.
          </p>

          <h4 style={{ color: "black" }}>
            Pre-Built Metrics and Span-Level Evaluation
          </h4>
          <p>
            DeepEval ships pre-built metrics. It can also evaluate individual
            spans, so you can score one step of an agent, and it supports
            evaluating multi-turn threads for conversational agents.
          </p>

          <h4 style={{ color: "black" }}>
            Web Views and Production Traces Need Confident AI
          </h4>
          <p>
            DeepEval is a Python library. Viewing results on the web and running
            evaluations on production traces need the Confident AI platform. Its
            free tier includes 2 seats and 5 test runs per week. The Starter
            plan is billed at $200 per organization per month.
          </p>

          <ProsConsTable
            pros={[
              "Open source (Apache 2.0) with pytest-style testing through deepeval test run",
              "Pre-built metrics, plus span-level and multi-turn evaluation",
            ]}
            cons={[
              "Web views and production trace evaluation need Confident AI",
              "Starter plan on Confident AI is $200 per organization per month",
            ]}
          />

          <div className="best-for">
            <strong>Best for:</strong> Teams that want to add agent evaluation
            to an existing pytest workflow with a library of pre-built metrics.
            Pairs well with a tracing platform like MLflow for production
            observability.
          </div>

          <div className="product-faq">
            <details>
              <summary>Is DeepEval really free?</summary>
              <p>
                The DeepEval library is free and open source under Apache 2.0.
                The Confident AI platform has a free tier limited to 2 seats and
                5 test runs per week. The Starter plan is billed at $200 per
                organization per month.
              </p>
            </details>
            <details>
              <summary>
                How does DeepEval handle agent-specific evaluation?
              </summary>
              <p>
                DeepEval can evaluate individual spans, so you can score a
                single step of an agent. It also supports multi-turn threads for
                conversational agents.
              </p>
            </details>
            <details>
              <summary>Can I use DeepEval with MLflow?</summary>
              <p>
                Yes. MLflow integrates with DeepEval as a third-party scorer.
                You can use DeepEval's metrics within{" "}
                <code>mlflow.genai.evaluate()</code>, with results kept in
                MLflow's tracking server.
              </p>
            </details>
            <details>
              <summary>
                What is the difference between DeepEval and Confident AI?
              </summary>
              <p>
                DeepEval is the open source library. Confident AI is the
                commercial platform from the same company, with web views and
                production trace evaluation.
              </p>
            </details>
          </div>

          {/* ───── 3. Ragas ───── */}
          <h2 id="ragas" data-toc="3. Ragas">
            3. Ragas - RAG and Agent Metrics
          </h2>
          <p>
            <strong>
              <Link to="https://docs.ragas.io/">Ragas</Link>
            </strong>{" "}
            is an open source (Apache 2.0) evaluation library. It started with
            RAG metrics and now includes agent and multi-turn metrics. It was
            introduced in an{" "}
            <Link to="https://arxiv.org/abs/2309.15217">arXiv paper</Link>. Its
            metrics include faithfulness, answer relevancy, context precision,
            agent goal accuracy, and tool call accuracy.
          </p>
          <div className="screenshot-wrap">
            <img
              src={RagasEvalUI}
              alt="Ragas documentation showing agent evaluation metrics including goal accuracy and tool call accuracy"
            />
          </div>

          <h4 style={{ color: "black" }}>Built for RAG Evaluation</h4>
          <p>
            Ragas started with RAG metrics such as faithfulness, answer
            relevancy, and context precision. Teams evaluating retrieval
            pipelines are the library's original audience.
          </p>

          <h4 style={{ color: "black" }}>Agent and Multi-Turn Metrics</h4>
          <p>
            Ragas includes agent metrics, including
            AgentGoalAccuracyWithReference, AgentGoalAccuracyWithoutReference,
            ToolCallAccuracy, and TopicAdherence. Multi-turn conversations are
            represented with the <code>MultiTurnSample</code> class.
          </p>

          <h4 style={{ color: "black" }}>A Library, Not a Platform</h4>
          <p>
            Ragas is a Python library. Your team builds the dashboards, dataset
            tracking, and trace integration around it. Its LLM-based metrics add
            model cost and latency to each evaluation run.
          </p>

          <ProsConsTable
            pros={[
              "Open source (Apache 2.0) with metrics for RAG and agents",
              "Lightweight library that you can add to an existing pipeline",
            ]}
            cons={[
              "No platform layer; teams build their own dashboards and dataset tracking",
              "LLM-based metrics add model cost and latency",
            ]}
          />

          <div className="best-for">
            <strong>Best for:</strong> Teams that need RAG and agent metrics in
            a lightweight library they can add to an existing pipeline. Pairs
            well with MLflow for tracing and platform capabilities.
          </div>

          <div className="product-faq">
            <details>
              <summary>Is Ragas only for RAG evaluation?</summary>
              <p>
                No. Ragas includes agent metrics such as ToolCallAccuracy and
                TopicAdherence, and the MultiTurnSample class for conversations.
                Its RAG metrics are the part it was built around.
              </p>
            </details>
            <details>
              <summary>Can I use Ragas with MLflow?</summary>
              <p>
                Yes. MLflow integrates with Ragas as a third-party scorer. You
                can use Ragas metrics within{" "}
                <code>mlflow.genai.evaluate()</code>, with results kept in
                MLflow's tracking server.
              </p>
            </details>
            <details>
              <summary>How much does Ragas cost to run?</summary>
              <p>
                The Ragas library itself is free under Apache 2.0. Most metrics
                use LLM calls for scoring, so each evaluation run incurs API
                costs from your LLM provider. The cost depends on the number of
                test cases, the metrics you use, and the LLM provider pricing.
              </p>
            </details>
            <details>
              <summary>Does Ragas support custom metrics?</summary>
              <p>
                Yes. Ragas lets you define custom metrics. See the Ragas metrics
                documentation for the current options.
              </p>
            </details>
          </div>

          {/* ───── 4. Arize Phoenix ───── */}
          <h2 id="arize-phoenix" data-toc="4. Arize Phoenix">
            4. Arize Phoenix - Observability with Built-In Evaluators
          </h2>
          <p>
            <strong>
              <Link to="https://phoenix.arize.com/">Arize Phoenix</Link>
            </strong>{" "}
            is an observability tool from Arize AI with built-in evaluators. You
            can score spans, traces, and sessions in the same tool you use for
            debugging. Evaluators can be LLM-based, code-based, or built-in, and
            reviewers can label traces by hand in the UI.
          </p>
          <div className="screenshot-wrap">
            <img
              src={ArizePhoenixUI}
              alt="Arize Phoenix UI showing traces, evaluation metrics, and agent analysis"
            />
          </div>

          <h4 style={{ color: "black" }}>
            Evaluate Traces Directly Within Your Observability Tool
          </h4>
          <p>
            Phoenix can score traces, spans, and sessions inside the
            observability UI, so you do not need to export data to a separate
            evaluation tool. A project evaluator scores new spans, traces, or
            sessions as they arrive.
          </p>

          <h4 style={{ color: "black" }}>
            Familiar Ground for Teams Coming from Traditional ML Monitoring
          </h4>
          <p>
            Arize is a long-standing ML observability platform, and Phoenix
            carries that lineage. Teams that already use Arize for classical ML
            monitoring may find the evaluation workflow familiar.
          </p>

          <h4 style={{ color: "black" }}>
            Source-Available License and Hosted-Service Limits
          </h4>
          <p>
            Phoenix uses the Elastic License 2.0 (ELv2). The license does not
            allow offering the software to third parties as a hosted or managed
            service. Some features exist only on the commercial Arize AX
            platform. On AX, data retention is 15 days on the Free tier and 30
            days on Pro.
          </p>

          <ProsConsTable
            pros={[
              "Score traces, spans, and sessions in the observability UI, no data export needed",
              "Built-in evaluators, with human annotation in the UI",
              "Natural fit for teams already using Arize for traditional ML monitoring",
            ]}
            cons={[
              "Elastic License 2.0 restricts offering the software as a hosted or managed service",
              "Some features are available only on the commercial Arize AX platform",
            ]}
          />

          <div className="best-for">
            <strong>Best for:</strong> Teams already using Arize for traditional
            ML monitoring who want to extend that workflow to LLM and agent
            evaluation. Phoenix metrics are also available as pluggable scorers
            in MLflow.
          </div>

          <div className="product-faq">
            <details>
              <summary>Is Arize Phoenix open source?</summary>
              <p>
                Phoenix is source-available under the Elastic License 2.0
                (ELv2). The license allows free use but not offering the
                software as a hosted or managed service. It is not licensed
                under Apache 2.0 or MIT.
              </p>
            </details>
            <details>
              <summary>
                Can Phoenix evaluate agent traces, not just outputs?
              </summary>
              <p>
                Yes. Phoenix evaluators can score spans, traces, and sessions,
                so a tool call or retrieval step can be scored on its own.
              </p>
            </details>
            <details>
              <summary>
                How does Phoenix compare to MLflow for evaluation?
              </summary>
              <p>
                Both support trace-aware evaluation and multi-turn sessions.
                Phoenix centers its evaluators on the observability UI. MLflow
                pairs its scorer framework with tracing, judge alignment from
                human labels, and prompt optimization. MLflow also has a Phoenix
                scorer integration.
              </p>
            </details>
            <details>
              <summary>What is the data retention on Arize AX?</summary>
              <p>
                On Arize AX, retention is 15 days on the Free tier and 30 days
                on Pro. The pricing page does not state retention for the
                self-hosted release.
              </p>
            </details>
          </div>

          {/* ───── 5. LangSmith ───── */}
          <h2 id="langsmith" data-toc="5. LangSmith">
            5. LangSmith - LangChain's Hosted Evaluation Platform
          </h2>
          <p>
            <strong>
              <Link to="https://www.langchain.com/evaluation">LangSmith</Link>
            </strong>{" "}
            is the evaluation platform built by LangChain. It supports
            LLM-as-judge evaluators, pairwise comparison, and human review, plus
            online evaluators that run on traces and threads.
          </p>
          <div className="screenshot-wrap">
            <img
              src={LangsmithEvalUI}
              alt="LangSmith evaluation UI showing evaluation runs, scores, and dataset management"
            />
          </div>

          <h4 style={{ color: "black" }}>
            Thread-Level Evaluation and Annotation Queues
          </h4>
          <p>
            A thread is a collection of runs that form a multi-turn
            conversation. Online evaluators can run at the thread level to
            assess a whole conversation, such as coherence across turns.
            Annotation queues collect structured human feedback on single runs
            or on pairs of runs, with multiple reviewers per run.
          </p>

          <h4 style={{ color: "black" }}>Insights for Trace Patterns</h4>
          <p>
            Insights clusters traces to surface usage patterns, common agent
            behaviors, and failure modes.
          </p>

          <h4 style={{ color: "black" }}>Hosting and Pricing</h4>
          <p>
            LangSmith is not open source. Its SDK is MIT-licensed. The free
            Developer plan includes up to 5,000 base traces per month with
            14-day retention. The Plus plan is $39 per seat per month. Longer
            retention (180 days) is also available. Self-hosting is an
            Enterprise option, and LangSmith can run on your own Kubernetes
            cluster on that plan.
          </p>

          <ProsConsTable
            pros={[
              "Thread-level evaluation for multi-turn conversations",
              "Annotation queues for structured human review",
              "Native fit for LangChain and LangGraph applications",
            ]}
            cons={[
              "Not open source; self-hosting is an Enterprise option",
              "Per-seat pricing ($39 per seat per month on Plus) adds cost for reviewers who are not engineers",
            ]}
          />

          <div className="best-for">
            <strong>Best for:</strong> Teams building on LangChain or LangGraph
            that want a hosted evaluation platform.
          </div>

          <div className="product-faq">
            <details>
              <summary>Can I self-host LangSmith?</summary>
              <p>
                LangSmith offers managed cloud, bring-your-own-cloud, and
                self-hosted options. The Enterprise plan can run LangSmith on
                your own Kubernetes cluster.
              </p>
            </details>
            <details>
              <summary>How does LangSmith pricing work for evaluation?</summary>
              <p>
                The free Developer plan includes up to 5,000 base traces per
                month with 14-day retention. The Plus plan is $39 per seat per
                month. Longer retention (180 days) is also available.
              </p>
            </details>
            <details>
              <summary>
                What types of evaluators does LangSmith support?
              </summary>
              <p>
                LangSmith supports LLM-as-judge evaluators, pairwise comparison,
                human review through annotation queues, and online evaluators
                that run on traces and threads.
              </p>
            </details>
          </div>

          {/* How to Choose */}
          <h2 id="how-to-choose" data-toc="How to Choose">
            How to Choose the Right Framework
          </h2>
          <p>
            All five frameworks on this list can evaluate agent outputs. The
            difference lies in how flexible they are for your specific needs,
            and how well they support the full evaluation lifecycle from custom
            metrics to human feedback alignment.
          </p>

          <h4 style={{ color: "black" }}>
            How Much Metric Coverage Do You Actually Need?
          </h4>
          <p>
            Libraries like DeepEval and Ragas ship pre-built metric sets, but
            pre-built metrics rarely cover everything. Evaluate whether the
            framework makes it easy to add custom rule-based checks and LLM
            judges, and whether those custom metrics are treated as first-class
            objects with version management and reuse. The depth of custom
            metric support matters more than the number of pre-built ones as
            your evaluation suite matures.
          </p>

          <h4 style={{ color: "black" }}>
            Do You Need a Library or a Platform?
          </h4>
          <p>
            If you just need metrics you can run in a script or CI pipeline,
            DeepEval and Ragas are standalone libraries. If you need evaluation
            connected to tracing, visualization, online monitoring, and human
            feedback, you need a platform. Consider whether you want to assemble
            those capabilities yourself or use something that provides them out
            of the box.
          </p>

          <h4 style={{ color: "black" }}>
            How Will You Calibrate Your Automated Judges?
          </h4>
          <p>
            LLM judges are only as reliable as their alignment with human
            expectations. Without a way to collect human labels on a sample of
            outputs and adjust your judges accordingly, you risk optimizing for
            metrics that do not reflect real quality. Check whether the
            framework provides built-in human feedback collection and a
            mechanism to improve judges from those labels.
          </p>

          {/* Where MLflow Fits */}
          <h2 id="recommendation" data-toc="Where MLflow Fits">
            Where MLflow Fits
          </h2>
          <p>
            If you want one open source project for evaluation, tracing, and
            prompt optimization,{" "}
            <strong>
              <Link to="/">MLflow</Link>
            </strong>{" "}
            covers all three. It connects to DeepEval, Ragas, Arize Phoenix,
            TruLens, and Guardrails AI as scorers. Its{" "}
            <Link to={`${MLFLOW_GENAI_DOCS_URL}concepts/scorers/`}>
              <code>@scorer</code> decorator
            </Link>{" "}
            and{" "}
            <Link
              to={`${MLFLOW_GENAI_DOCS_URL}eval-monitor/scorers/llm-judge/custom-judges/create-custom-judge`}
            >
              <code>make_judge()</code>
            </Link>{" "}
            API help you define custom metrics, and the{" "}
            <Link
              to={`${MLFLOW_GENAI_DOCS_URL}eval-monitor/scorers/llm-judge/alignment/`}
            >
              <code>align()</code>
            </Link>{" "}
            API calibrates judges against human labels.
          </p>
          <p>
            MLflow is licensed under Apache 2.0.{" "}
            <Link to={`${MLFLOW_GENAI_DOCS_URL}eval-monitor/quickstart/`}>
              Get started with the Evaluation Quickstart
            </Link>
            .
          </p>

          <h4 style={{ color: "black" }}>Alternatives Worth Considering</h4>
          <p>
            <strong>DeepEval</strong> fits teams that want pytest integration
            with a library of pre-built metrics. <strong>Ragas</strong> is a
            common choice for RAG metrics. <strong>Arize Phoenix</strong> suits
            teams already running Arize for traditional ML who want to extend
            the same workflow to LLM evaluation. DeepEval, Ragas, and Phoenix
            all work with MLflow as scorers.
          </p>

          {/* Global FAQ */}
          <h2 id="faq" data-toc="FAQ">
            Frequently Asked Questions
          </h2>

          <h3>What is agent evaluation?</h3>
          <p>
            Agent evaluation is the process of systematically scoring how well
            an AI agent performs its tasks. Unlike traditional LLM evaluation,
            which focuses on output quality, agent evaluation also assesses
            intermediate steps: tool selection, reasoning chains, planning
            quality, and the overall trajectory from goal to completion. Good
            agent evaluation catches problems that output-only scoring misses,
            like an agent that arrives at the right answer through incorrect
            reasoning. Learn more on our{" "}
            <Link to="/llm-evaluation">LLM evaluation</Link> page.
          </p>

          <h3>
            What is the difference between output evaluation and trace-aware
            evaluation?
          </h3>
          <p>
            Output evaluation scores the final result of an agent against a
            reference or quality criteria. Trace-aware evaluation goes deeper,
            scoring every step the agent took, including tool calls, LLM
            invocations, and planning decisions. Trace-aware evaluation can
            identify the specific step where an agent went wrong, while output
            evaluation can only tell you that the final result was incorrect.
            See how MLflow implements trace-aware evaluation in the{" "}
            <Link to={`${MLFLOW_GENAI_DOCS_URL}eval-monitor/`}>
              Evaluation and Monitoring docs
            </Link>
            .
          </p>

          <h3>Can I use multiple evaluation frameworks together?</h3>
          <p>
            Yes, but each library has its own interface, data format, and result
            storage, and managing them separately becomes hard quickly. A
            platform like{" "}
            <Link to={`${MLFLOW_GENAI_DOCS_URL}eval-monitor/`}>MLflow</Link> can
            run metrics from several libraries through one interface, so you can
            use Ragas metrics for RAG and DeepEval metrics for agents in the
            same workflow.
          </p>

          <h3>How do I align LLM judges with human feedback?</h3>
          <p>
            LLM judge alignment is the process of calibrating automated judges
            so their scores match what human reviewers care about. You collect a
            sample of human labels, then run an optimizer that adjusts the judge
            until its outputs track those labels. Research methods such as{" "}
            <a href="https://www.databricks.com/blog/memalign-building-better-llm-judges-human-feedback-scalable-memory">
              MemAlign
            </a>{" "}
            formalize this process, so judge calibration is measurable rather
            than ad hoc. See the{" "}
            <Link
              to={`${MLFLOW_GENAI_DOCS_URL}eval-monitor/scorers/llm-judge/alignment/`}
            >
              MLflow judge alignment guide
            </Link>{" "}
            for a walkthrough.
          </p>

          <h3>How do I evaluate multi-turn agent conversations?</h3>
          <p>
            Multi-turn evaluation scores agent behavior across a full
            conversation, not just a single request and response. You check
            whether the agent carries context correctly across turns, asks good
            clarifying questions, recovers from earlier mistakes, and reaches
            the user's goal by the end of the session. MLflow, DeepEval, Ragas,
            Arize Phoenix, and LangSmith each document a multi-turn or
            conversation-level feature. See the{" "}
            <a href="https://mlflow.org/docs/latest/genai/eval-monitor/running-evaluation/multi-turn/">
              multi-turn evaluation guide
            </a>{" "}
            for MLflow examples.
          </p>

          <h3>
            Should I use LLM judges or deterministic metrics for agent
            evaluation?
          </h3>
          <p>
            Both have their place. Deterministic metrics (exact match, regex,
            code compilation) are fast, cheap, and reproducible, making them
            ideal for CI/CD gates. LLM judges handle nuanced quality dimensions
            like helpfulness, safety, and faithfulness that are hard to capture
            with rules. Most teams use deterministic metrics for basic
            correctness checks and LLM judges for higher-level quality
            assessment.
          </p>

          <h3>How often should I run agent evaluations?</h3>
          <p>
            At minimum, run offline evaluation on every code change that touches
            agent logic: prompt changes, tool additions, and model swaps. For
            production agents, online evaluation on a sample of live traffic
            catches quality drift that offline tests miss, because production
            queries behave differently from curated test sets.
          </p>

          {/* Related Resources */}
          <h2>Related Resources</h2>
          <div className="related-resources">
            <ul>
              <li>
                <Link to="/llm-evaluation">What is LLM Evaluation?</Link>
              </li>
              <li>
                <Link to="/articles/ai-agent-evaluations-a-developers-practical-guide">
                  AI Agent Evaluations: A Developer's Practical Guide
                </Link>
              </li>
              <li>
                <Link to={`${MLFLOW_GENAI_DOCS_URL}eval-monitor/quickstart/`}>
                  Evaluation Quickstart
                </Link>
              </li>
              <li>
                <Link to="/top-5-agent-observability-tools">
                  Top 5 Agent Observability Tools
                </Link>
              </li>
              <li>
                <Link to="/arize-phoenix-alternative">
                  MLflow vs Arize Phoenix: Detailed Comparison
                </Link>
              </li>
              <li>
                <Link to="/langsmith-alternative">
                  MLflow vs LangSmith: Detailed Comparison
                </Link>
              </li>
            </ul>
          </div>
        </div>

        <ArticleSidebar />
      </div>
    </>
  );
}
