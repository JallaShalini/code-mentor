import re
from pathlib import Path
from tree_sitter import Language, Parser
import tree_sitter_python

PY_LANGUAGE = Language(tree_sitter_python.language())

NODE_TYPE_TO_CHUNK_TYPE = {
    "function_definition": "function",
    "class_definition": "class",
    "decorated_definition": "decorated function",
}

CHUNK_NODE_TYPES = set(NODE_TYPE_TO_CHUNK_TYPE)


def _walk_nodes(node):
    if node.type == "decorated_definition":
        yield node
        return

    if node.type in CHUNK_NODE_TYPES:
        yield node

    for child in node.children:
        yield from _walk_nodes(child)


def _extract_symbol_name(node, source_text):
    chunk_text = source_text[node.start_byte:node.end_byte]
    if node.type == "class_definition":
        match = re.search(r"^class\s+([A-Za-z_][A-Za-z0-9_]*)", chunk_text, re.MULTILINE)
        return match.group(1) if match else ""

    match = re.search(r"^\s*def\s+([A-Za-z_][A-Za-z0-9_]*)", chunk_text, re.MULTILINE)
    return match.group(1) if match else ""


def _build_chunk(node, path, source_text):
    return {
        "file_path": path.as_posix(),
        "start_line": node.start_point[0] + 1,
        "end_line": node.end_point[0] + 1,
        "symbol_name": _extract_symbol_name(node, source_text),
        "chunk_type": NODE_TYPE_TO_CHUNK_TYPE.get(node.type, "unknown"),
        "code_text": source_text[node.start_byte:node.end_byte],
    }


def parse_file(file_path):
    path = Path(file_path)
    source_text = path.read_text(encoding="utf-8")
    parser = Parser()
    parser.language = PY_LANGUAGE
    tree = parser.parse(source_text.encode("utf-8"))

    return [_build_chunk(node, path, source_text) for node in _walk_nodes(tree.root_node)]


def parse_repository(repo_path):
    root = Path(repo_path)
    if root.is_file() and root.suffix == ".py":
        return parse_file(root)

    chunks = []
    for path in sorted(root.rglob("*.py")):
        if "venv" in path.parts:
            continue
        chunks.extend(parse_file(path))
    return chunks
