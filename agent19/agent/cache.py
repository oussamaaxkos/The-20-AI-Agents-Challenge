
import sqlite3
import json
import numpy as np

from sentence_transformers import SentenceTransformer

class SemanticCache:

    def __init__(
        self,
        db_path="semantic_cache.db",
        similarity_threshold=0.90
    ):
        self.db_path = db_path
        self.similarity_threshold = similarity_threshold

        self.embedding_model = SentenceTransformer(
            "all-MiniLM-L6-v2"
        )

        self._initialize_database()

    def _connect(self):
        return sqlite3.connect(self.db_path)

    def _initialize_database(self):

        with self._connect() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS cache (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    query TEXT NOT NULL,
                    embedding TEXT NOT NULL,
                    answer TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)

    def _get_embedding(self, query):
        embedding = self.embedding_model.encode(
            query,
            normalize_embeddings=True
        )

        return embedding.tolist()

    def get(self, query, model_name):

        query_embedding = np.array(
            self._get_embedding(query)
        )

        with self._connect() as conn:

            rows = conn.execute(
                """
                SELECT embedding, answer
                FROM cache
                WHERE model_name = ?
                """,
                (model_name,)
            ).fetchall()
  
        best_answer = None
        best_score = -1.0

        for stored_embedding, answer in rows:

            if not answer or not answer.strip():
                continue

            stored_vector = np.array(
                json.loads(stored_embedding)
            )


            similarity = float(
                np.dot(query_embedding, stored_vector)
            )

            if similarity > best_score:
                best_score = similarity
                best_answer = answer

        if (best_score >= self.similarity_threshold and best_answer is not None):
            return {
                "hit": True,
                "answer": best_answer,
                "similarity": best_score
            }

        return {
            "hit": False,
            "answer": None,
            "similarity": best_score
        }

    def store(self, query, answer, model_name):

        if not answer or not answer.strip():
            print("Skipping cache: empty answer.")
            return

        embedding = self._get_embedding(query)

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO cache (
                    query,
                    embedding,
                    answer,
                    model_name
                )
                VALUES (?, ?, ?, ?)
                """,
                (
                    query,
                    json.dumps(embedding),
                    answer,
                    model_name
                )
            )
