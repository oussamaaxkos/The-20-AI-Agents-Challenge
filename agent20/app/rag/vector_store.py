import hashlib
import re
import uuid
import numpy as np
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from app.config import settings

_client: QdrantClient | None = None


def _embed_text(text: str, dim: int = settings.VECTOR_DIM) -> list[float]:
    """Generate a normalized dense vector via feature hashing (zero heavy deps)."""
    vec = np.zeros(dim, dtype=np.float32)
    tokens = re.findall(r"\w+", text.lower())
    for token in tokens:
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        idx = int.from_bytes(digest[:4], "big") % dim
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        vec[idx] += sign
    norm = float(np.linalg.norm(vec))
    if norm > 0:
        vec /= norm
    return vec.tolist()


def get_qdrant_client() -> QdrantClient:
    """Return a singleton local QdrantClient and ensure the collection exists."""
    global _client
    if _client is None:
        _client = QdrantClient(path=settings.QDRANT_PATH)
        existing = {c.name for c in _client.get_collections().collections}
        if settings.QDRANT_COLLECTION not in existing:
            _client.create_collection(
                collection_name=settings.QDRANT_COLLECTION,
                vectors_config=VectorParams(
                    size=settings.VECTOR_DIM,
                    distance=Distance.COSINE,
                ),
            )
    return _client


def ingest_texts(texts: list[str], metadatas: list[dict] | None = None) -> int:
    """Split raw texts into chunks and upsert them into Qdrant."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.CHUNK_SIZE,
        chunk_overlap=settings.CHUNK_OVERLAP,
    )
    docs = splitter.create_documents(texts, metadatas=metadatas)
    if not docs:
        return 0

    client = get_qdrant_client()
    points = [
        PointStruct(
            id=str(uuid.uuid4()),
            vector=_embed_text(doc.page_content),
            payload={
                "page_content": doc.page_content,
                "source": (doc.metadata or {}).get("source", "unknown"),
                **(doc.metadata or {}),
            },
        )
        for doc in docs
    ]
    client.upsert(collection_name=settings.QDRANT_COLLECTION, points=points)
    return len(points)


def retrieve_documents(query: str, k: int = 3) -> list[Document]:
    """Retrieve the top-k most relevant document chunks from Qdrant."""
    client = get_qdrant_client()
    response = client.query_points(
        collection_name=settings.QDRANT_COLLECTION,
        query=_embed_text(query),
        limit=k,
    )
    results = []
    for hit in response.points:
        payload = dict(hit.payload or {})
        content = payload.pop("page_content", "")
        results.append(Document(page_content=content, metadata=payload))
    return results