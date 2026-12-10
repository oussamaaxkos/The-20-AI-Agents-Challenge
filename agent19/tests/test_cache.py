import numpy as np
from agent.cache import SemanticCache



class FakeEmbeddingModel:
    """ Fake embeddings to test caching without downloading a model. """

    def encode(self, text, normalize_embeddings=True):
        vectors = {
            "What is RAG": [1.0,0.0,0.0],
            "Explain RAG": [0.99,0.1,0.0],
            "What is Python": [0.0,0.0,1.0]
        }

        vector = np.array(vectors.get(text, [0.0,1.0,0.0]))

        if normalize_embeddings:
            vector = vector / np.linalg.norm(vector)

