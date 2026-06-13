import pytest
from pathlib import Path
from unittest.mock import patch

from rag_engine import RAGEngine


@pytest.mark.parametrize(
    "query, expected_file, expected_start, expected_end",
    [
        ("What does format_date() do?", "sample_repo/utils.py", 4, 8),
        ("Why does test_user_creation_no_email fail?", "sample_repo/tests/test_user.py", 8, 12),
        ("How is the User model validated?", "sample_repo/models.py", 18, 21),
        ("What's the bug in process_order()?", "sample_repo/app.py", 27, 35),
        ("Explain database connection setup", "sample_repo/app.py", 14, 15),
    ],
)
def test_mentor_project_queries_return_expected_references(tmp_path, query, expected_file, expected_start, expected_end):
    repo_path = Path(__file__).resolve().parents[1] / "sample_repo"
    db_dir = tmp_path / "chroma_db_project_tests"

    with patch("rag_engine.Retriever.retrieve", return_value=[]), patch("rag_engine.OllamaClient.generate", return_value="Stubbed mentor answer."):
        engine = RAGEngine(
            repo_path=str(repo_path),
            persist_directory=str(db_dir),
            collection_name="rag_test_project_collection",
        )

        result = engine.query_repository(query)
        engine.close()

    assert result["query"] == query
    assert result["explanation"] == "Stubbed mentor answer."
    assert result["confidence"] == 0.95
    assert any(
        Path(ref["file"]).name == Path(expected_file).name
        and ref["start_line"] == expected_start
        and ref["end_line"] == expected_end
        for ref in result["references"]
    ), f"Expected reference {expected_file}:{expected_start}-{expected_end} not found in {result['references']}"
