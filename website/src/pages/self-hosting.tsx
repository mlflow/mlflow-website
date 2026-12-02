import { useState } from "react";
import Head from "@docusaurus/Head";
import Link from "@docusaurus/Link";
import { Highlight } from "prism-react-renderer";
import { Header } from "../components/Header/Header";
import { SocialLinksFooter } from "../components/SocialLinksFooter/SocialLinksFooter";
import { ArticleSidebar } from "../components/ArticleSidebar/ArticleSidebar";
import { MLFLOW_DOCS_URL, MLFLOW_GENAI_DOCS_URL } from "@site/src/constants";
import { CopyButton } from "../components/CodeSnippet/CopyButton";
import { customNightOwl, CODE_BG } from "../components/CodeSnippet/codeTheme";

const SEO_TITLE =
  "Self-Hosting MLflow: Open Source AI Observability on Your Infrastructure | MLflow";
const SEO_DESCRIPTION =
  "Self-host MLflow, the open source AI observability platform for LLM tracing and evaluation. Deploy with Docker, Kubernetes, or on AWS, Azure, and Google Cloud.";

const DOCS_SELF_HOSTING = MLFLOW_DOCS_URL + "self-hosting/";
const DOCS_TRACING_QUICKSTART = MLFLOW_GENAI_DOCS_URL + "tracing/quickstart/";

const faqs: {
  question: string;
  answer: React.ReactNode;
  answerText?: string;
}[] = [
  {
    question: "Is MLflow open source?",
    answer:
      "Yes. MLflow is licensed under Apache 2.0 and backed by the Linux Foundation. The entire platform — LLM tracing, evaluation, prompt management, the AI Gateway, and the web UI — lives in the open-source repository. There is no separate closed-source edition, and no feature is unlocked by a license key.",
  },
  {
    question: "Can I self-host MLflow?",
    answer: (
      <>
        Yes. A local server for personal use or small teams is one command,{" "}
        <code>mlflow server</code>. For production, MLflow ships guides for{" "}
        <Link href={DOCS_SELF_HOSTING + "kubernetes-helm"}>
          Kubernetes with the official Helm chart
        </Link>
        , <Link href={DOCS_SELF_HOSTING + "deploy-to-cloud/aws"}>AWS</Link>,{" "}
        <Link href={DOCS_SELF_HOSTING + "deploy-to-cloud/azure"}>Azure</Link>,
        and{" "}
        <Link href={DOCS_SELF_HOSTING + "deploy-to-cloud/gcp"}>
          Google Cloud
        </Link>
        , plus a ready-to-run Docker Compose bundle with PostgreSQL and
        S3-compatible storage.
      </>
    ),
    answerText:
      "Yes. A local server for personal use or small teams is one command, mlflow server. For production, MLflow ships guides for Kubernetes with the official Helm chart, AWS, Azure, and Google Cloud, plus a ready-to-run Docker Compose bundle with PostgreSQL and S3-compatible storage.",
  },
  {
    question: "Is self-hosted MLflow free?",
    answer:
      "Yes. MLflow is open source under Apache 2.0, so the software costs nothing: every feature, from tracing and LLM judges to the AI Gateway and workspaces, is included. You pay only for your own infrastructure and for the LLM calls your applications and judge models make. There are no per-seat, per-trace, or per-evaluation fees.",
  },
  {
    question: "What does a self-hosted MLflow deployment need?",
    answer: (
      <>
        Three components: the <strong>MLflow server</strong> (serves the web UI
        and REST API), a <strong>backend store</strong> (SQLite by default;
        PostgreSQL or MySQL for production), and an{" "}
        <strong>artifact store</strong> (local filesystem by default; S3, GCS,
        or Azure Blob for production). All three are pluggable, so you can start
        on a single host and scale by swapping the stores. See the{" "}
        <Link href={DOCS_SELF_HOSTING + "architecture/"}>
          architecture documentation
        </Link>{" "}
        for details.
      </>
    ),
    answerText:
      "Three components: the MLflow server (serves the web UI and REST API), a backend store (SQLite by default; PostgreSQL or MySQL for production), and an artifact store (local filesystem by default; S3, GCS, or Azure Blob for production). All three are pluggable, so you can start on a single host and scale by swapping the stores.",
  },
  {
    question: "How do I secure a self-hosted MLflow server?",
    answer: (
      <>
        MLflow includes{" "}
        <Link href={DOCS_SELF_HOSTING + "security/basic-http-auth"}>
          username and password authentication
        </Link>
        ,{" "}
        <Link href={DOCS_SELF_HOSTING + "security/sso"}>
          single sign-on (SSO)
        </Link>
        ,{" "}
        <Link href={DOCS_SELF_HOSTING + "security/role-based-access-control"}>
          role-based access control
        </Link>
        , and a built-in{" "}
        <Link href={DOCS_SELF_HOSTING + "security/network"}>
          network protection
        </Link>{" "}
        middleware against cross-site and DNS-rebinding attacks.
      </>
    ),
    answerText:
      "MLflow includes username and password authentication, single sign-on (SSO), role-based access control, and a built-in network protection middleware against cross-site and DNS-rebinding attacks.",
  },
  {
    question: "Can I use a self-hosted MLflow server for LLM tracing?",
    answer: (
      <>
        Yes. Enable tracing with one line — for example{" "}
        <code>mlflow.openai.autolog()</code> — and traces from your LLM
        application or AI agent appear in the same MLflow UI you already host.
        The <Link href={DOCS_TRACING_QUICKSTART}>tracing quickstart</Link> shows
        the full flow, and{" "}
        <Link href="/llm-tracing">LLM tracing with MLflow</Link> covers the
        concepts.
      </>
    ),
    answerText:
      "Yes. Enable tracing with one line — for example mlflow.openai.autolog() — and traces from your LLM application or AI agent appear in the same MLflow UI you already host. The tracing quickstart shows the full flow.",
  },
  {
    question:
      "How is self-hosting MLflow different from Databricks Managed MLflow?",
    answer:
      "It is the same platform with different operations. Self-hosting runs MLflow on infrastructure you choose and control, from your laptop to an on-prem Kubernetes cluster. Databricks Managed MLflow is the same tracking and observability surface operated by Databricks as part of its platform. Many teams prototype self-hosted and later keep the same experiments and traces when they adopt the managed version.",
  },
  {
    question: "How do I upgrade or migrate a self-hosted MLflow server?",
    answer: (
      <>
        Follow the{" "}
        <Link href={DOCS_SELF_HOSTING + "migration"}>upgrade guide</Link> for
        version-to-version upgrade steps. If you started with the default
        file-based storage, the{" "}
        <Link href={DOCS_SELF_HOSTING + "migrate-from-file-store"}>
          file store migration guide
        </Link>{" "}
        moves your experiments into a database backend. Common questions are
        covered in{" "}
        <Link href={DOCS_SELF_HOSTING + "troubleshooting"}>
          Troubleshooting & FAQs
        </Link>
        .
      </>
    ),
    answerText:
      "Follow the upgrade guide for version-to-version upgrade steps. If you started with the default file-based storage, the file store migration guide moves your experiments into a database backend. Common questions are covered in Troubleshooting & FAQs.",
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
    "Open-source AI observability platform: LLM tracing, evaluation, prompt management, and an AI Gateway, self-hosted on your own infrastructure.",
  url: "https://mlflow.org/self-hosting",
  license: "https://www.apache.org/licenses/LICENSE-2.0",
};

function CodeBlock({
  code,
  language = "python",
  label = "python",
}: {
  code: string;
  language?: string;
  label?: string;
}) {
  return (
    <div
      className="rounded-lg border border-white/10 overflow-hidden"
      style={{ backgroundColor: CODE_BG, margin: "8px 0 24px" }}
    >
      <div className="flex items-center justify-between px-3 py-1.5 border-b border-white/10 bg-white/5">
        <span className="text-xs text-white/50 font-mono">{label}</span>
        <CopyButton code={code} />
      </div>
      <div className="p-3 overflow-x-auto">
        <Highlight theme={customNightOwl} code={code} language={language}>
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
            <tr
              key={i}
              style={{
                borderBottom: "1px solid #e5e7eb",
                backgroundColor: i % 2 === 0 ? "#ffffff" : "#f9fafb",
              }}
            >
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

export default function SelfHosting() {
  const [openFaqIndex, setOpenFaqIndex] = useState<number | null>(0);

  return (
    <>
      <Head>
        <title>{SEO_TITLE}</title>
        <meta name="description" content={SEO_DESCRIPTION} />
        <meta property="og:title" content={SEO_TITLE} />
        <meta property="og:description" content={SEO_DESCRIPTION} />
        <meta property="og:type" content="website" />
        <meta property="og:url" content="https://mlflow.org/self-hosting" />
        <link rel="canonical" href="https://mlflow.org/self-hosting" />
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
          <h1>Self-Hosting MLflow</h1>

          <p>
            <strong>Self-hosting MLflow</strong> means running the complete open
            source AI engineering platform — LLM tracing and observability,
            evaluation with LLM judges, prompt management, and the AI Gateway —
            on infrastructure you control: your laptop, an on-premises cluster,
            Kubernetes, or any cloud.
          </p>

          <p>
            MLflow is 100% open source under the <strong>Apache 2.0</strong>{" "}
            license and backed by the Linux Foundation. Every feature runs in
            the server you host: there is no separate enterprise edition, and
            nothing is unlocked by a license key.
          </p>

          <p style={{ fontSize: "14px", color: "#6b7280" }}>
            Last updated: December 2, 2026
          </p>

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
                <a href="#quickstart">Start a self-hosted server</a>
              </li>
              <li style={{ marginBottom: "8px" }}>
                <a href="#deployment-options">Deployment options</a>
              </li>
              <li style={{ marginBottom: "8px" }}>
                <a href="#features">What you get</a>
              </li>
              <li style={{ marginBottom: "8px" }}>
                <a href="#architecture">How a deployment fits together</a>
              </li>
              <li style={{ marginBottom: "8px" }}>
                <a href="#open-source">
                  Open source, complete, no license keys
                </a>
              </li>
              <li style={{ marginBottom: "0" }}>
                <a href="#faq">FAQ</a>
              </li>
            </ul>
          </div>

          <h2 id="quickstart" data-toc="Quickstart">
            Start a Self-Hosted MLflow Server
          </h2>

          <p>
            The fastest way to run a self-hosted MLflow server is one command
            with <code>uv</code>, which runs the MLflow server without
            installing anything permanently:
          </p>

          <CodeBlock code={"uvx mlflow server"} language="bash" label="bash" />

          <p>
            This starts the MLflow server and UI at{" "}
            <code>http://localhost:5000</code> with a SQLite backend store,
            which is suitable for personal use and small teams. With{" "}
            <code>pip</code>, the equivalent is:
          </p>

          <CodeBlock
            code={"pip install --upgrade mlflow\nmlflow server"}
            language="bash"
            label="bash"
          />

          <p>
            From your application, point the MLflow client at the server and
            enable tracing with one line:
          </p>

          <CodeBlock
            code={
              'import mlflow\n\nmlflow.set_tracking_uri("http://localhost:5000")\nmlflow.openai.autolog()  # or another autolog integration'
            }
          />

          <p>
            The <Link href={DOCS_TRACING_QUICKSTART}>tracing quickstart</Link>{" "}
            walks through the full flow in under ten minutes, and the{" "}
            <Link href={DOCS_SELF_HOSTING}>self-hosting overview</Link> covers
            first-run details such as the default SQLite backend and secure
            installs.
          </p>

          <h2 id="deployment-options" data-toc="Deployment options">
            Where Can You Deploy MLflow?
          </h2>

          <p>
            The same MLflow server runs anywhere Python runs. Pick the option
            that matches how much infrastructure you want to operate:
          </p>

          <Table
            head={["Where you run it", "Best for", "Guide"]}
            rows={[
              [
                <strong key="a">Local, single command</strong>,
                "Trying MLflow, personal use, small teams",
                <Link key="a2" href={DOCS_SELF_HOSTING}>
                  Self-Hosting Overview
                </Link>,
              ],
              [
                <strong key="b">Docker Compose</strong>,
                "A single machine with PostgreSQL and S3-compatible object storage",
                <a
                  key="b2"
                  href="https://github.com/mlflow/mlflow/tree/master/docker-compose"
                >
                  Docker Compose bundle
                </a>,
              ],
              [
                <strong key="c">Kubernetes</strong>,
                "Production deployments at scale",
                <Link key="c2" href={DOCS_SELF_HOSTING + "kubernetes-helm"}>
                  Kubernetes Helm Deployment
                </Link>,
              ],
              [
                <strong key="d">AWS</strong>,
                "Production on AWS infrastructure",
                <Link key="d2" href={DOCS_SELF_HOSTING + "deploy-to-cloud/aws"}>
                  Deploying MLflow to AWS
                </Link>,
              ],
              [
                <strong key="e">Azure</strong>,
                "Production on Azure infrastructure",
                <Link
                  key="e2"
                  href={DOCS_SELF_HOSTING + "deploy-to-cloud/azure"}
                >
                  Deploying MLflow to Azure
                </Link>,
              ],
              [
                <strong key="f">Google Cloud</strong>,
                "Production on Google Cloud infrastructure",
                <Link key="f2" href={DOCS_SELF_HOSTING + "deploy-to-cloud/gcp"}>
                  Deploying MLflow to Google Cloud
                </Link>,
              ],
            ]}
          />

          <p>
            The{" "}
            <Link href={DOCS_SELF_HOSTING + "deploy-to-cloud/"}>
              cloud deployment overview
            </Link>{" "}
            compares the cloud guides, and the{" "}
            <Link href={DOCS_SELF_HOSTING + "job-containers"}>
              job containers guide
            </Link>{" "}
            covers running code-based scorers in Docker containers without
            network access.
          </p>

          <h2 id="features" data-toc="What you get">
            What You Get with a Self-Hosted MLflow Server
          </h2>

          <div className="grid-2">
            <div className="card">
              <h3>LLM Tracing and Observability</h3>
              <p>
                One-line autologging for OpenAI, Anthropic, LangChain,
                LangGraph, CrewAI, and more. Inspect every span of an agent run
                — inputs, outputs, latency, and token cost — in the MLflow UI
                you host.
              </p>
              <p>
                <Link href="/llm-tracing">Learn about LLM tracing →</Link>
              </p>
            </div>
            <div className="card">
              <h3>Evaluation with LLM Judges</h3>
              <p>
                Built-in judges for retrieval quality, groundedness, and
                correctness, plus custom scorers and human feedback. Run them
                over datasets and compare scores across runs.
              </p>
              <p>
                <Link href="/llm-evaluation">Learn about LLM evaluation →</Link>
              </p>
            </div>
            <div className="card">
              <h3>Prompt Management</h3>
              <p>
                Version prompt templates, compare and evaluate them, and
                optimize prompts automatically — all stored in your own backend.
              </p>
              <p>
                <Link href={MLFLOW_GENAI_DOCS_URL + "prompt-registry/"}>
                  Explore the prompt registry →
                </Link>
              </p>
            </div>
            <div className="card">
              <h3>AI Gateway</h3>
              <p>
                A self-hosted gateway for LLM providers with unified
                authentication, rate limiting, cost tracking, and fallback
                routing across models.
              </p>
              <p>
                <Link href={MLFLOW_GENAI_DOCS_URL + "governance/ai-gateway/"}>
                  Explore the AI Gateway →
                </Link>
              </p>
            </div>
          </div>

          <p>
            Self-hosted deployments also include{" "}
            <Link href={DOCS_SELF_HOSTING + "workspaces/"}>
              multi-tenant workspaces
            </Link>{" "}
            with workspace-level permissions, and the security options covered
            below.
          </p>

          <h2 id="architecture" data-toc="Architecture">
            How a Self-Hosted Deployment Fits Together
          </h2>

          <p>
            A self-hosted MLflow deployment has three components, and each one
            is pluggable, so you can start small and scale without changing your
            application:
          </p>

          <Table
            head={["Component", "What it does", "Options"]}
            rows={[
              [
                <strong key="a">MLflow server</strong>,
                "Serves the web UI and the REST API",
                "Single host, Docker, Kubernetes",
              ],
              [
                <strong key="b">Backend store</strong>,
                "Stores experiments, runs, traces, prompts, and model metadata",
                "SQLite (default), PostgreSQL, MySQL",
              ],
              [
                <strong key="c">Artifact store</strong>,
                "Stores large artifacts such as model weights and images",
                "Local filesystem, S3, GCS, Azure Blob Storage",
              ],
            ]}
          />

          <p>
            A single server with SQLite and the local filesystem is enough to
            start. As usage grows, point the backend store at a PostgreSQL
            cluster and the artifact store at object storage — your experiments,
            traces, and prompts move with you. The{" "}
            <Link href={DOCS_SELF_HOSTING + "architecture/"}>
              architecture documentation
            </Link>{" "}
            explains each component and its options in depth.
          </p>

          <h2 id="open-source" data-toc="Open source">
            Open Source, Complete, No License Keys
          </h2>

          <p>
            MLflow is developed in the open under the Apache 2.0 license and
            backed by the Linux Foundation, with over 60 million monthly
            downloads. When you self-host, you run the same server the rest of
            the community runs — tracing, evaluation, prompt management, the AI
            Gateway, workspaces, SSO, and role-based access control are all part
            of the open source codebase. There is no feature matrix to audit and
            no license key to renew.
          </p>

          <div className="info-box">
            <p>
              <strong>
                If you would rather not operate it yourself, Databricks offers
                managed MLflow
              </strong>{" "}
              as part of its platform — the same experiments, traces, and
              prompts, run for you.{" "}
              <Link href={DOCS_SELF_HOSTING}>
                Read the self-hosting documentation →
              </Link>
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
              <Link href={DOCS_SELF_HOSTING}>Self-Hosting Documentation</Link>
            </li>
            <li>
              <Link href={DOCS_SELF_HOSTING + "architecture/"}>
                MLflow Server Architecture
              </Link>
            </li>
            <li>
              <Link href={DOCS_SELF_HOSTING + "deploy-to-cloud/"}>
                Deploying MLflow to Cloud
              </Link>
            </li>
            <li>
              <Link href={DOCS_SELF_HOSTING + "kubernetes-helm"}>
                Kubernetes Helm Deployment
              </Link>
            </li>
            <li>
              <Link href={DOCS_TRACING_QUICKSTART}>
                MLflow Tracing Quickstart
              </Link>
            </li>
            <li>
              <Link href="/llm-tracing">LLM Tracing</Link>
            </li>
            <li>
              <Link href="/llm-observability">LLM Observability</Link>
            </li>
            <li>
              <Link href="/genai">MLflow for Agents and LLMs</Link>
            </li>
          </ul>
        </div>

        <ArticleSidebar />
        <SocialLinksFooter />
      </div>
    </>
  );
}
