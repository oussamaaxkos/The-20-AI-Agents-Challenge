from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from app.agent.core import ResearchAgent
from app.config import settings
from app.rag import ingest_texts
from app.security import SecurityViolationError

app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description="Production-Ready AI Research Assistant with LangGraph, Qdrant RAG, SQLite Memory, and Security Guardrails.",
)

_agent: ResearchAgent | None = None


def get_agent() -> ResearchAgent:
    """Lazy singleton accessor for the ResearchAgent."""
    global _agent
    if _agent is None:
        _agent = ResearchAgent()
    return _agent


class ChatRequest(BaseModel):
    query: str = Field(..., description="User question or research prompt")
    session_id: str = Field(default="default", description="Conversation session ID")


class ChatResponse(BaseModel):
    session_id: str
    response: str


class DocumentUploadRequest(BaseModel):
    texts: list[str] = Field(..., min_length=1, description="List of text documents to index")
    source: str = Field(default="uploaded_doc", description="Source label for citations")


class DocumentUploadResponse(BaseModel):
    chunks_indexed: int
    source: str


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "app": settings.APP_NAME,
        "version": settings.APP_VERSION,
    }


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    try:
        agent = get_agent()
        answer = agent.run(query=request.query, session_id=request.session_id)
        return ChatResponse(session_id=request.session_id, response=answer)
    except SecurityViolationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Agent execution failed: {exc}") from exc


@app.post("/documents/upload", response_model=DocumentUploadResponse)
def upload_documents(request: DocumentUploadRequest):
    metadatas = [{"source": request.source} for _ in request.texts]
    chunks = ingest_texts(request.texts, metadatas=metadatas)
    return DocumentUploadResponse(chunks_indexed=chunks, source=request.source)


@app.get("/sessions/{session_id}")
def get_session_history(session_id: str):
    agent = get_agent()
    return {
        "session_id": session_id,
        "messages": agent.get_history(session_id=session_id),
    }