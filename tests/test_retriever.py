from pathlib import Path

from mentor.embeddings import Embeddings
from mentor.retriever import Retriever


class DummyEmbeddings(Embeddings):
    def __init__(self, vector: list[float]):
        self.vector = vector

    def embed_query(self, query: str) -> list[float]:
        return self.vector


def test_retriever_returns_formatted_chunks(tmp_path):
    repo_path = Path(__file__).resolve().parents[1] / "sample_repo"
    db_dir = tmp_path / "chroma_db"
    retriever = Retriever(
        repo_path=str(repo_path),
        persist_directory=str(db_dir),
        collection_name="retriever_test_collection",
        embedder=DummyEmbeddings([0.1] * 384),
    )

    # Seed the vector store with a sample chunk.
    retriever.vector_store.add_chunks(
        [
            {
                "file_path": "sample_repo/utils.py",
                "start_line": 1,
                "end_line": 3,
                "symbol_name": "format_date",
                "chunk_type": "function",
                "code_text": "def format_date(dt): return dt.isoformat()",
            }
        ],
        [[0.1] * 384],
    )

    results = retriever.retrieve("format date", top_k=1)
    assert len(results) == 1
    assert results[0]["code_text"] == "def format_date(dt): return dt.isoformat()"
    assert results[0]["metadata"]["symbol_name"] == "format_date"
    assert isinstance(results[0]["similarity_score"], float)

    retriever.close()


def test_retriever_returns_empty_on_no_results(tmp_path):
    repo_path = Path(__file__).resolve().parents[1] / "sample_repo"
    db_dir = tmp_path / "chroma_db_empty"
    retriever = Retriever(
        repo_path=str(repo_path),
        persist_directory=str(db_dir),
        collection_name="retriever_empty_collection",
        embedder=DummyEmbeddings([0.2] * 384),
    )

    results = retriever.retrieve("no match", top_k=1)
    assert results == []

    retriever.close()
