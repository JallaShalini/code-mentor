# Code Mentor

CLI tool for repository-aware code review using Retrieval-Augmented Generation (RAG).

This project is designed to parse Python repositories, build embeddings from AST-based code chunks, and query a local LLM via Ollama.

## Project Overview

`Code Mentor` is a Python-based CLI application that performs repository-aware code review using a Retrieval-Augmented Generation pipeline. It extracts AST-based code chunks from Python projects, indexes them in a local ChromaDB vector store, and uses embeddings plus an LLM to answer developer questions with source references.

## Architecture

The application is built around a modular RAG architecture:

- `chunker` extracts code chunks and AST metadata from Python files.
- `embeddings` converts text chunks into vector embeddings.
- `vector_store` persists embeddings and retrieval indexes via ChromaDB.
- `retriever` finds top-k relevant code snippets for a user query.
- `llm_client` forwards prompts to a local Ollama LLM and returns model answers.
- `rag_engine` orchestrates the end-to-end query flow and formats responses.

See `docs/architecture.md` for a detailed architecture overview.

## Folder Structure

- `mentor.py` - CLI entry point and command parsing
- `rag_engine.py` - main RAG orchestration logic
- `config/` - environment and settings management
- `mentor/` - application modules:
  - `chunker.py`
  - `embeddings.py`
  - `retriever.py`
  - `vector_store.py`
  - `llm_client.py`
  - `prompts.py`
  - `schemas.py`
  - `utils.py`
- `chroma_db/` - ChromaDB persistent data directory
- `sample_repo/` - sample repository used for tests and demo queries
- `tests/` - automated test suite
- `docs/` - project documentation
- `scripts/` - helper shell scripts for environment and development

## Installation

1. Clone the repository:

```bash
git clone https://github.com/<your-org>/code-mentor.git
cd code-mentor
```

2. Create the Python virtual environment and install dependencies:

```bash
./scripts/create_venv.sh
```

3. Verify installation by running help:

```bash
./scripts/dev_start.sh
```

## Virtual Environment Setup

Use the provided script to create and activate the venv:

```bash
./scripts/create_venv.sh
```

If you need to activate manually on Windows PowerShell:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Ollama Setup

`Code Mentor` uses a local Ollama instance to run the language model.

1. Install Ollama from https://ollama.com.
2. Run the Ollama daemon and make sure it is accessible at `http://host.docker.internal:11434`.
3. Set `OLLAMA_BASE_URL` in `.env` if needed.

## Docker Setup

Build the application image:

```bash
docker build -t code-mentor .
```

Run the service locally with Docker Compose:

```bash
docker compose up -d mentor
```

Inspect service status:

```bash
docker compose ps
```

## Usage Examples

Run the CLI with a sample question:

```bash
python mentor.py --query "What design patterns are used in the sample repository?"
```

Use JSON output for structured responses:

```bash
python mentor.py --query "How does the sample repo handle error cases?" --output json
```

You can also use the shorthand flag:

```bash
python mentor.py --query "How does the sample repo handle error cases?" --json
```

## Testing

Run the full test suite:

```bash
./scripts/run_tests.sh
```

Run a specific test file:

```bash
pytest tests/test_mentor_cli.py
```

## Environment Variables

The project supports the following environment variables:

- `CHROMA_DB_PATH`: local path for the ChromaDB store
- `DEFAULT_COLLECTION`: default ChromaDB collection name
- `LLM_MODEL`: Ollama model identifier
- `OLLAMA_BASE_URL`: Ollama API base URL

If you add a `.env` file, ensure these variables are set for Docker Compose or local execution.

## Troubleshooting

- If `venv` activation fails, recreate it with `python -m venv venv`.
- If Ollama is unreachable, verify the daemon is running and `OLLAMA_BASE_URL` is correct.
- If Docker Compose fails, remove generated containers and retry:

```bash
docker compose down --remove-orphans
docker compose up -d mentor
```

## Future Improvements

- Add a browser-based UI for query input and source browsing.
- Support additional repository languages beyond Python.
- Add automatic embedding refresh and incremental updates.
- Add multi-model support for hybrid retrieval and reasoning.
