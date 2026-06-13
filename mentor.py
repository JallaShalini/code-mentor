from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Iterable, Optional

from mentor.llm_client import OllamaClientError
from mentor.schemas import MentorResponse
from rag_engine import RAGEngine


def parse_arguments(argv: Optional[Iterable[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Code Mentor CLI for repository code explanation"
    )
    parser.add_argument(
        "--repo",
        required=True,
        help="Path to the repository or Python file to analyze",
    )
    parser.add_argument(
        "--query",
        required=True,
        help="User query to answer using repository code",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output the mentor response as JSON",
    )
    parser.add_argument(
        "--output",
        choices=["json", "text"],
        help="Output format for the mentor response",
    )
    parser.add_argument(
        "--collection",
        help="Optional ChromaDB collection name to use for indexing and retrieval",
    )
    parser.add_argument(
        "--model",
        help="Optional Ollama model override",
    )
    return parser.parse_args(args=list(argv) if argv else None)


def print_json(response: dict) -> None:
    validated = MentorResponse.model_validate(response)
    print(validated.model_dump_json(indent=2))


def print_text(response: dict) -> None:
    validated = MentorResponse.model_validate(response)
    print(f"Query: {validated.query}")
    print(f"Explanation: {validated.explanation}")
    print("References:")
    for reference in validated.references:
        print(f" - {reference.file}:{reference.start_line}-{reference.end_line}")
    print(f"Confidence: {validated.confidence:.2f}")


def main(argv: Optional[Iterable[str]] = None) -> int:
    args = parse_arguments(argv)
    repo_path = Path(args.repo)

    if not repo_path.exists() or not (repo_path.is_dir() or (repo_path.is_file() and repo_path.suffix == ".py")):
        print(f"Error: invalid repository path '{args.repo}'", file=sys.stderr)
        return 1

    llm_client = None
    if args.model:
        from mentor.llm_client import OllamaClient
        llm_client = OllamaClient(model_name=args.model)

    engine = RAGEngine(
        repo_path=args.repo,
        collection_name=args.collection,
        llm_client=llm_client,
    )
    try:
        engine.index_repository()
        result = engine.query_repository(args.query)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except OllamaClientError as exc:
        print(f"Error: ollama unavailable: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    finally:
        try:
            engine.close()
        except Exception:
            pass

    output_format = "json" if args.json or args.output == "json" else "text"
    if output_format == "json":
        print_json(result)
    else:
        print_text(result)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
