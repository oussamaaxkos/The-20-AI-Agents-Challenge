# Agent 18: Evaluation & Observability

Agent 18 investigates incidents with LangGraph and evaluates its report. It
records local execution metrics in `observability/runs.jsonl` and can send
LangChain/LangGraph traces to LangSmith.

## Configure LangSmith

1. In LangSmith, connect an existing agent or create an external agent. Use its
   **Agent ID** (not its display name) and select the environment for traces.
2. Add the following to `agent18/.env`, keeping your existing `GROQ_API_KEY`:

   ```dotenv
   LANGSMITH_TRACING=true
   LANGSMITH_API_KEY=your-workspace-api-key
   LANGSMITH_AGENT_ID=your-agent-id
   LANGSMITH_AGENT_ENVIRONMENT=local
   ```

   If your workspace is outside the US, also set `LANGSMITH_ENDPOINT` to the
   API URL for your region. See `.env.example` for the expected variables.
3. Run the application or evaluation. LangChain and LangGraph traces are sent
   automatically to the selected LangSmith agent and environment.
4. Open that agent in LangSmith and select the configured environment to view
   traces.

When `LANGSMITH_TRACING` is disabled or omitted, the agent continues to record
local metrics only. The LangSmith traces include model inputs and outputs, so
avoid sending sensitive incident data unless your workspace is approved for it.

## Run

From the `agent18` directory:

```powershell
python main.py
```

Run the evaluation suite with:

```powershell
python -m evaluation.runner
```
