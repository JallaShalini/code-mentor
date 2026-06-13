from pathlib import Path

from mentor.chunker import parse_repository


def test_chunker_extracts_symbols_and_metadata():
    repo_path = Path(__file__).resolve().parents[1] / "sample_repo"
    chunks = parse_repository(repo_path)

    format_chunk = next((c for c in chunks if c["symbol_name"] == "format_date"), None)
    process_chunk = next((c for c in chunks if c["symbol_name"] == "process_order"), None)
    user_chunk = next((c for c in chunks if c["symbol_name"] == "User"), None)

    assert format_chunk is not None, "format_date chunk missing"
    assert process_chunk is not None, "process_order chunk missing"
    assert user_chunk is not None, "User class chunk missing"

    assert format_chunk["chunk_type"] == "function"
    assert process_chunk["chunk_type"] == "function"
    assert user_chunk["chunk_type"] == "class"

    assert format_chunk["file_path"].endswith("sample_repo/utils.py")
    assert process_chunk["file_path"].endswith("sample_repo/app.py")
    assert user_chunk["file_path"].endswith("sample_repo/models.py")

    assert format_chunk["start_line"] < format_chunk["end_line"]
    assert process_chunk["start_line"] < process_chunk["end_line"]
    assert user_chunk["start_line"] < user_chunk["end_line"]
