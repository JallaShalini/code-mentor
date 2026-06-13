# Architecture

The `Code Mentor` system is built as a modular Retrieval-Augmented Generation (RAG) application for repository-aware code review.

## Core Architecture

- `mentor.py`
  - CLI entrypoint handling user queries, flags, and output formatting.
- `rag_engine.py`
  - Orchestrates retrieval, prompt construction, LLM invocation, and result validation.
- `mentor/chunker.py`
  - Extracts AST-aware code chunks from Python repositories.
- `mentor/embeddings.py`
  - Converts text chunks into vector representations using sentence transformers.
- `mentor/vector_store.py`
  - Stores and retrieves embeddings in ChromaDB.
- `mentor/retriever.py`
  - Searches the vector store for the most relevant code snippets.
- `mentor/llm_client.py`
  - Sends prompts to a local Ollama model and retrieves answers.

## Data Flow

1. CLI query is parsed in `mentor.py`.
2. `RAGEngine` retrieves relevant chunks from ChromaDB.
3. Retrieved context is formatted into a prompt.
4. `LLMClient` submits the prompt to Ollama.
5. The model response is validated and returned with references.

## System Diagram

```text
User Query
   |
   v
mentor.py (CLI)
   |
   v
rag_engine.py
   |         ┌────────────────────┐
   |         |  LLM: Ollama       |
   |         v                    |
retriever.py ────────────────────>
   |
   v
vector_store.py (ChromaDB)
   |
   v
mentor/chunker.py + mentor/embeddings.py
```

## Deployment Layers

- Local CLI: run directly with Python.
- Docker: containerized service with a mounted repo volume.
- Compose: orchestration with environment variables and health checks.
