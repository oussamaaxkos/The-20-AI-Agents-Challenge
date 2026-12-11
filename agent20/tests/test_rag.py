from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams
import app.rag.vector_store as vs_module
from app.config import settings
from app.tools.research_tools import search_documents


def _in_memory_qdrant() -> QdrantClient:
    client = QdrantClient(":memory:")
    client.create_collection(
        collection_name=settings.QDRANT_COLLECTION,
        vectors_config=VectorParams(size=settings.VECTOR_DIM, distance=Distance.COSINE),
    )
    return client


def test_ingest_and_search_documents_end_to_end(monkeypatch):
    client = _in_memory_qdrant()
    monkeypatch.setattr(vs_module, "get_qdrant_client", lambda: client)

    count = vs_module.ingest_texts(
        [
            "RAG reduces hallucinations in clinical question answering.",
            "PostgreSQL is a relational database management system.",
        ],
        metadatas=[{"source": "healthcare_rag.pdf"}, {"source": "db_notes.txt"}],
    )
    assert count == 2

    output = search_documents.invoke({"query": "RAG in clinical healthcare"})
    assert "[1] (Source: healthcare_rag.pdf)" in output
    assert "RAG reduces hallucinations in clinical question answering." in output


def test_search_documents_tool_handles_empty_kb(monkeypatch):
    client = _in_memory_qdrant()
    monkeypatch.setattr(vs_module, "get_qdrant_client", lambda: client)

    output = search_documents.invoke({"query": "Unknown topic"})
    assert output == "No relevant documents found in the knowledge base."