# RAG Pipeline

The RAG pipeline in `Code Mentor` connects repository search with local LLM reasoning.

## Pipeline Steps

1. Repository Analysis
   - The code base is parsed by `mentor/chunker.py`.
   - Python files are split into AST-aware chunks that preserve structure and context.

2. Embedding Creation
   - `mentor/embeddings.py` encodes each chunk into vector form.
   - These embeddings are stored in ChromaDB for fast similarity search.

3. Retrieval
   - A user query is converted into an embedding.
   - `mentor/retriever.py` performs similarity search over the vector store.
   - Top-ranked code chunks are returned for context.

4. Prompt Assembly
   - The retrieved chunks are assembled into a prompt template.
   - `mentor/prompts.py` may include instructions and reference formatting.

5. Generation
   - `mentor/llm_client.py` forwards the prompt to the local Ollama model.
   - The model returns an answer based on retrieved repository context.

6. Validation and Output
   - The engine wraps the response in a structured schema.
   - References to source files are included for traceability.

## Workflow Diagram

```text
[Query] -> [Retriever] -> [Top Chunks] -> [Prompt Generator] -> [LLM] -> [Answer]
                                           ^
                                           |
                                   [ChromaDB Vector Store]
```
