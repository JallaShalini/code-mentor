from pathlib import Path
from unittest.mock import patch

import pytest

from rag_engine import RAGEngine


def test_rag_engine_query_repository_end_to_end(tmp_path):
    repo_path = Path(__file__).resolve().parents[1] / "sample_repo"
    db_dir = tmp_path / "chroma_db"

    with patch("rag_engine.OllamaClient.generate", return_value="This is the answer."):
        engine = RAGEngine(
            repo_path=str(repo_path),
            persist_directory=str(db_dir),
            collection_name="rag_test_collection",
        )

        indexed = engine.index_repository()
        assert indexed > 0

        result = engine.query_repository("Find bugs in sample_repo")
        assert result["query"] == "Find bugs in sample_repo"
        assert result["explanation"] == "This is the answer."
        assert isinstance(result["references"], list)
        assert result["confidence"] == 0.95

        assert all("file" in ref and "start_line" in ref and "end_line" in ref for ref in result["references"])

        engine.close()


def test_rag_engine_returns_empty_response_on_no_retrieval(tmp_path):
    repo_path = Path(__file__).resolve().parents[1] / "sample_repo"
    db_dir = tmp_path / "chroma_db_empty"

    with patch("rag_engine.Retriever.retrieve", return_value=[]), patch("rag_engine.RAGEngine._find_direct_matches", return_value=[]):
        engine = RAGEngine(
            repo_path=str(repo_path),
            persist_directory=str(db_dir),
            collection_name="rag_test_empty_collection",
        )

        result = engine.query_repository("Nonexistent query")
        assert result["query"] == "Nonexistent query"
        assert result["explanation"] == "No relevant code chunks found."
        assert result["references"] == []
        assert result["confidence"] == 0.0

        engine.close()


@pytest.mark.parametrize(
    "query, expected_file, expected_start, expected_end",
    [
        ("Explain format_date usage", "sample_repo/utils.py", 4, 8),
        ("How is User validated?", "sample_repo/models.py", 18, 21),
        ("Explain database connection setup", "sample_repo/app.py", 14, 15),
        ("What does test_user_creation_no_email verify?", "sample_repo/tests/test_user.py", 8, 12),
    ],
)
def test_rag_engine_returns_exact_repository_references(tmp_path, query, expected_file, expected_start, expected_end):
    repo_path = Path(__file__).resolve().parents[1] / "sample_repo"
    db_dir = tmp_path / "chroma_db_refs"

    with patch("rag_engine.Retriever.retrieve", return_value=[]), patch("rag_engine.OllamaClient.generate", return_value="Reference answer."):
        engine = RAGEngine(
            repo_path=str(repo_path),
            persist_directory=str(db_dir),
            collection_name="rag_test_refs_collection",
        )

        result = engine.query_repository(query)

        assert result["query"] == query
        assert result["explanation"] == "Reference answer."
        assert result["confidence"] == 0.95
        assert any(
            ref["file"].endswith(expected_file) and ref["start_line"] == expected_start and ref["end_line"] == expected_end
            for ref in result["references"]
        ), f"Expected reference {expected_file}:{expected_start}-{expected_end} not found in {result['references']}"

        engine.close()
