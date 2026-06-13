from pathlib import Path

from mentor.vector_store import ChromaVectorStore


def test_vector_store_persistence_and_reuse(tmp_path):
    repo_path = Path(__file__).resolve().parents[1] / "sample_repo"
    db_dir = tmp_path / "chroma_db"
    store = ChromaVectorStore(repo_path=str(repo_path), persist_directory=str(db_dir), collection_name="test_collection")

    chunks = [
        {
            "file_path": "sample_repo/utils.py",
            "start_line": 1,
            "end_line": 3,
            "symbol_name": "format_date",
            "chunk_type": "function",
            "code_text": "def format_date(dt): pass",
        }
    ]
    embeddings = [[0.1] * 384]

    store.add_chunks(chunks, embeddings)
    count_after = store.get_document_count()
    assert count_after == 1

    store.close()

    store2 = ChromaVectorStore(repo_path=str(repo_path), persist_directory=str(db_dir), collection_name="test_collection")
    count_after_reopen = store2.get_document_count()
    assert count_after_reopen == 1

    query_result = store2.query([0.1] * 384, top_k=1)
    assert query_result["ids"]
    assert query_result["metadatas"]
    assert query_result["documents"]

    store2.close()
