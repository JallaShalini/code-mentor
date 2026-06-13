from pathlib import Path
from tree_sitter import Language, Parser
import tree_sitter_python

PY_LANGUAGE = Language(tree_sitter_python.language())
CHUNK_NODE_TYPES = {"function_definition", "class_definition", "decorated_definition"}


def _walk_nodes(node):
    if node.type == "decorated_definition":
        yield node
        return

    if node.type in CHUNK_NODE_TYPES:
        yield node

    for child in node.children:
        yield from _walk_nodes(child)


def parse_file(file_path):
    path = Path(file_path)
    source = path.read_text(encoding="utf-8")
    parser = Parser()
    parser.language = PY_LANGUAGE
    tree = parser.parse(source.encode("utf8"))
    chunks = []

    for node in _walk_nodes(tree.root_node):
        chunk_text = source[node.start_byte:node.end_byte]
        chunks.append({
            "file_path": path.as_posix(),
            "start_line": node.start_point[0] + 1,
            "end_line": node.end_point[0] + 1,
            "code_text": chunk_text,
        })

    return chunks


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
