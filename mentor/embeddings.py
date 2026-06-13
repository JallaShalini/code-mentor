from typing import List

from sentence_transformers import SentenceTransformer


class Embeddings:
    MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

    def __init__(self, model_name: str = None):
        self.model_name = model_name or self.MODEL_NAME
        self.model = SentenceTransformer(self.model_name)

    def _to_vector(self, vector):
        if hasattr(vector, "tolist"):
            return vector.tolist()
        if isinstance(vector, list):
            return vector
        return [float(x) for x in vector]

    def embed_documents(self, documents: List[str]) -> List[List[float]]:
        if not isinstance(documents, list):
            raise ValueError("documents must be a list of strings")

        embeddings = self.model.encode(documents, convert_to_numpy=False, show_progress_bar=False)
        return [self._to_vector(vector) for vector in embeddings]

    def embed_query(self, query: str) -> List[float]:
        if not isinstance(query, str):
            raise ValueError("query must be a string")
        embedding = self.model.encode(query, convert_to_numpy=False, show_progress_bar=False)
        if isinstance(embedding, list):
            return self._to_vector(embedding)
        return self._to_vector(embedding)
