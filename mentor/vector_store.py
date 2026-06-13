import hashlib
from pathlib import Path
from typing import Dict, List, Optional

from chromadb import Client
from chromadb.config import Settings

from config.settings import CHROMA_DB_PATH, DEFAULT_COLLECTION


class ChromaVectorStore:
    def __init__(
        self,
        repo_path: str,
        persist_directory: Optional[str] = None,
        collection_name: Optional[str] = None,
    ):
        self.repo_path = Path(repo_path)
        self.persist_directory = persist_directory or CHROMA_DB_PATH
        self.collection_name = collection_name or self._build_collection_name()
        self.client = self._create_client()
        self.collection = self._load_or_create_collection()

    def _create_client(self) -> Client:
        settings = Settings(
            is_persistent=True,
            persist_directory=str(Path(self.persist_directory).resolve()),
        )
        return Client(settings=settings)

    def _build_collection_name(self) -> str:
        repo_identifier = self.repo_path.resolve().as_posix().encode("utf-8")
        repo_hash = hashlib.sha256(repo_identifier).hexdigest()[:16]
        return f"{DEFAULT_COLLECTION}_{repo_hash}"

    def collection_exists(self) -> bool:
        return any(getattr(c, "name", None) == self.collection_name for c in self.client.list_collections())

    def _load_or_create_collection(self):
        if self.collection_exists():
            return self.client.get_collection(self.collection_name)
        return self.client.create_collection(name=self.collection_name)

    def add_chunks(self, chunks: List[Dict], embeddings: List[List[float]]):
        if len(chunks) != len(embeddings):
            raise ValueError("Number of chunks and embeddings must match")

        ids = [f"{self.collection_name}-{i}" for i in range(len(chunks))]
        documents = [chunk["code_text"] for chunk in chunks]
        metadatas = [
            {
                "file_path": chunk["file_path"],
                "start_line": chunk["start_line"],
                "end_line": chunk["end_line"],
                "symbol_name": chunk.get("symbol_name"),
                "chunk_type": chunk.get("chunk_type"),
            }
            for chunk in chunks
        ]

        self.collection.add(
            ids=ids,
            metadatas=metadatas,
            documents=documents,
            embeddings=embeddings,
        )

    def query(self, query_embedding: List[float], top_k: int = 3) -> Dict:
        result = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            include=["metadatas", "documents", "distances"],
        )
        return result

    def get_document_count(self) -> int:
        return self.collection.count()

    def close(self):
        self.client.close()
