# Agent 20 — Production-Ready AI Research Assistant

A stateful, production-grade AI research assistant built with **LangGraph**, **Groq**, **Qdrant**, **SQLite**, **Pydantic Guardrails**, and **FastAPI**.

## Architecture

- **Orchestration:** LangGraph stateful ReAct workflow (`START -> agent <-> tools -> END`)
- **LLM:** Groq (`ChatGroq` via `openai/gpt-oss-120b`)
- **RAG Knowledge Base:** Embedded local Qdrant vector store with recursive chunking
- **Persistent Memory:** Session-isolated conversation checkpoints via `SqliteSaver`
- **Tools:** Safe AST math evaluator, UTC clock, and RAG document retrieval
- **Security:** Input validation, prompt injection detection, session ID sanitization, and output API-key redaction
- **API & Deployment:** FastAPI REST server, Pytest unit suite (27 tests), and Docker containerization

## Project Structure

```text
agent20/
├── app/
│   ├── agent/          # ResearchAgent interface & Groq LLM factory
│   ├── graph/          # LangGraph state & ReAct workflow
│   ├── memory/         # SQLite checkpointer
│   ├── rag/            # Embedded Qdrant vector store & chunk ingestion
│   ├── security/       # Input/output guardrails & injection protection
│   ├── tools/          # Research tools (RAG search, calculator, UTC time)
│   └── config.py       # Centralized Pydantic settings
├── tests/              # Isolated Pytest unit & API test suite
├── api.py              # FastAPI endpoints
├── main.py             # Uvicorn entrypoint
├── Dockerfile          # Production container definition
├── requirements.txt    # Python dependencies
└── .env.example        # Environment configuration template