import importlib.util
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from mentor.schemas import MentorResponse


def load_mentor_cli_module():
    path = Path(__file__).resolve().parents[1] / "mentor.py"
    spec = importlib.util.spec_from_file_location("mentor_cli", str(path))
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_mentor_cli_outputs_json_and_valid_schema(capsys):
    mentor_cli = load_mentor_cli_module()
    repo_path = Path(__file__).resolve().parents[1] / "sample_repo"
    args = [
        "--repo",
        str(repo_path),
        "--query",
        "What does format_date() do?",
        "--json",
    ]

    with patch.object(mentor_cli.RAGEngine, "index_repository", return_value=4), patch.object(
        mentor_cli.RAGEngine,
        "query_repository",
        return_value={
            "query": "What does format_date() do?",
            "explanation": "Formats a datetime object into a string.",
            "references": [
                {
                    "file": str(repo_path / "utils.py"),
                    "start_line": 4,
                    "end_line": 8,
                }
            ],
            "confidence": 0.95,
        },
    ):
        exit_code = mentor_cli.main(args)
        captured = capsys.readouterr()

    assert exit_code == 0
    assert captured.out.strip() != ""

    output = json.loads(captured.out)
    validated = MentorResponse.model_validate(output)
    assert validated.query == "What does format_date() do?"
    assert validated.explanation.startswith("Formats a datetime object")
    assert len(validated.references) == 1
    assert Path(validated.references[0].file).name == "utils.py"
    assert validated.references[0].start_line == 4
    assert validated.references[0].end_line == 8
    assert 0.0 <= validated.confidence <= 1.0


def test_mentor_cli_no_python_files_returns_error(tmp_path, capsys):
    mentor_cli = load_mentor_cli_module()
    repo_path = tmp_path / "empty_repo"
    repo_path.mkdir()
    (repo_path / "README.md").write_text("No Python here")

    args = ["--repo", str(repo_path), "--query", "Test query", "--json"]
    exit_code = mentor_cli.main(args)
    captured = capsys.readouterr()

    assert exit_code == 1
    assert "No Python code chunks found in repository" in captured.err
    assert captured.out == ""


def test_mentor_cli_invalid_repo_returns_error(capsys):
    mentor_cli = load_mentor_cli_module()
    args = ["--repo", "./nonexistent_path", "--query", "Test query", "--json"]

    exit_code = mentor_cli.main(args)
    captured = capsys.readouterr()

    assert exit_code == 1
    assert "Error: invalid repository path" in captured.err
    assert captured.out == ""
