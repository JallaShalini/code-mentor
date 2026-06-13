from typing import Any, Dict, List, Optional

from mentor.embeddings import Embeddings
from mentor.vector_store import ChromaVectorStore


class Retriever:
    def __init__(
        self,
        repo_path: str,
        persist_directory: Optional[str] = None,
        collection_name: Optional[str] = None,
        embedder: Optional[Embeddings] = None,
    ):
        self.embedder = embedder or Embeddings()
        self.vector_store = ChromaVectorStore(
            repo_path=repo_path,
            persist_directory=persist_directory,
            collection_name=collection_name,
        )

    def retrieve(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        if not isinstance(query, str) or not query.strip():
            return []

        query_embedding = self.embedder.embed_query(query)
        query_result = self.vector_store.query(query_embedding=query_embedding, top_k=top_k)
        return self._format_results(query_result)

    def _format_results(self, query_result: Dict[str, Any]) -> List[Dict[str, Any]]:
        documents = query_result.get("documents") or [[]]
        metadatas = query_result.get("metadatas") or [[]]
        distances = query_result.get("distances") or [[]]

        if not documents or not documents[0]:
            return []

        flattened_documents = documents[0]
        flattened_metadatas = metadatas[0] if metadatas and metadatas[0] else [{}] * len(flattened_documents)
        flattened_distances = distances[0] if distances and distances[0] else [None] * len(flattened_documents)

        results: List[Dict[str, Any]] = []
        for code_text, metadata, distance in zip(flattened_documents, flattened_metadatas, flattened_distances):
            score = self._distance_to_similarity(distance)
            results.append(
                {
                    "code_text": code_text,
                    "metadata": metadata,
                    "similarity_score": score,
                }
            )

        return results

    @staticmethod
    def _distance_to_similarity(distance: Optional[float]) -> float:
        if distance is None:
            return 0.0
        return 1.0 / (1.0 + distance)

    def close(self) -> None:
        self.vector_store.close()
