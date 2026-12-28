# Set up MLflow

> Runnable steps for a coding agent (or a person) to add MLflow tracing and evaluation to a GenAI app. MLflow is open source and self-hosted: there is no account to create and no MLflow API key. Everything below runs on the local machine.

Fastest path: run `curl -LsSf https://mlflow.org/wizard/setup.sh | sh` in the app's repo. It configures the tracking backend (Databricks, or an existing MLflow server via `--tracking-uri`), creates or selects an experiment, and launches a coding agent (Claude Code, Codex or OpenCode, or prints manual steps) to add `mlflow-tracing` and instrument the app. The manual steps follow.

## 1. Install MLflow

Python 3.11 or newer. Add `mlflow` with the project's package manager:

```bash
uv add mlflow        # uv
poetry add mlflow    # poetry
pip install mlflow   # pip
```

If the app only needs to send traces to an existing server, the lightweight `mlflow-tracing` package installs faster (`uv add mlflow-tracing` or `pip install mlflow-tracing`). It covers step 3 only; the local server (step 2) and `mlflow.genai.evaluate` (step 4) need the full `mlflow` package.

## 2. Start a tracking server

```bash
mlflow server --port 5000
```

The server stores data in a local SQLite file and serves the UI at http://localhost:5000. Without installing anything first, `uvx mlflow server --port 5000` also works.

## 3. Turn on tracing

Point the app at the server once at startup, then enable automatic tracing for the app's framework:

```python
import mlflow

mlflow.set_tracking_uri("http://localhost:5000")
mlflow.set_experiment("my-app")

mlflow.openai.autolog()  # or mlflow.langchain.autolog(), mlflow.anthropic.autolog(), ...
```

Each integration is listed at https://mlflow.org/docs/latest/genai/tracing/integrations/. To trace your own functions, decorate them:

```python
@mlflow.trace
def answer(question: str) -> str: ...
```

Run the app once and check that a trace appears under the experiment's Traces tab in the UI.

## 4. Run a first evaluation

```python
import mlflow
from mlflow.genai.scorers import Correctness, scorer

mlflow.set_tracking_uri("http://localhost:5000")
mlflow.set_experiment("my-app")


def predict_fn(question: str) -> str:
    return answer(question)  # call your app here


@scorer
def is_concise(outputs: str) -> bool:
    return len(outputs.split()) <= 50


results = mlflow.genai.evaluate(
    data=[
        {
            "inputs": {"question": "What is MLflow?"},
            "expectations": {"expected_response": "An open source AI engineering platform"},
        },
    ],
    predict_fn=predict_fn,
    scorers=[Correctness(), is_concise],
)
```

`Correctness` is a built-in LLM judge. By default it calls OpenAI `gpt-4o-mini`, so it needs `OPENAI_API_KEY`; pass `model=`, such as `Correctness(model="anthropic:/claude-sonnet-4-20250514")`, to use another provider. `is_concise` is plain code and needs no key. Results appear under the experiment's Evaluations tab.

## 5. Give your coding agent MLflow skills and MCP

- MLflow Skills teach coding agents how to instrument, debug and evaluate with MLflow. Install them with `npx skills add mlflow/skills` (source: https://github.com/mlflow/skills).
- The MLflow MCP server lets an agent search traces, compare runs and log feedback: https://mlflow.org/docs/latest/genai/mcp/

## More

- Tracing quickstart: https://mlflow.org/docs/latest/genai/tracing/quickstart/
- Evaluation quickstart: https://mlflow.org/docs/latest/genai/eval-monitor/quickstart
- Self-hosting for teams (database, artifact store, auth): https://mlflow.org/docs/latest/self-hosting/
- Full documentation index: https://mlflow.org/docs/latest/llms.txt
