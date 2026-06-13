# API Design

This document describes the CLI and internal API patterns used by `Code Mentor`.

## CLI Interface

`mentor.py` exposes the main user interface:

- `--repo`: path to the repository or Python file to analyze.
- `--query` or `-q`: the question to ask about the repository.
- `--json`: output the mentor response as JSON.
- `--output`: output format, e.g. `json` or `text`.
- `--collection`: optional ChromaDB collection name.
- `--model`: optional Ollama model override.

Example usage:

```bash
python mentor.py --repo sample_repo --query "What does the sample repo do?" --output json
```

## Internal APIs

### `RAGEngine`

- `RAGEngine.run(query: str, output: str = "text")`
  - Retrieves relevant context.
  - Builds prompts.
  - Calls the LLM.
  - Returns a structured result.

### `Retriever`

- `Retriever.get_relevant_chunks(query: str, top_k: int)`
  - Returns ranked code chunk references and text.

### `LLMClient`

- `LLMClient.generate(prompt: str, model: str)`
  - Sends the prompt to Ollama.
  - Returns the generated text.

### `VectorStore`

- `VectorStore.add_documents(documents)`
  - Inserts chunk embeddings into ChromaDB.
- `VectorStore.similarity_search(query_embedding, top_k)`
  - Retrieves top matching chunks.

## Extension Points

- `prompts.py` can be extended with new prompt templates.
- `llm_client.py` can swap Ollama for another local or remote API.
- `vector_store.py` can be swapped to another backend if desired.
