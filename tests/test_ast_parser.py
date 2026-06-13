from pathlib import Path

from mentor.ast_parser import parse_repository


def test_ast_parser_finds_sample_repo_nodes():
    repo_path = Path(__file__).resolve().parents[1] / "sample_repo"
    chunks = parse_repository(repo_path)

    assert any("format_date" in chunk["code_text"] for chunk in chunks), "format_date() chunk not found"
    assert any("process_order" in chunk["code_text"] for chunk in chunks), "process_order() chunk not found"
    assert any("class User" in chunk["code_text"] for chunk in chunks), "User class chunk not found"

    utils_chunks = [chunk for chunk in chunks if chunk["file_path"].endswith("sample_repo/utils.py")]
    assert utils_chunks, "No chunks found for sample_repo/utils.py"
    assert all(isinstance(chunk["start_line"], int) and isinstance(chunk["end_line"], int) for chunk in utils_chunks)
