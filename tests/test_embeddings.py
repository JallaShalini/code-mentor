from mentor.embeddings import Embeddings


def test_embeddings_generate_document_and_query_vectors():
    embedder = Embeddings()
    docs = ["def add(a, b): return a + b", "class User: pass"]
    doc_vectors = embedder.embed_documents(docs)
    query_vector = embedder.embed_query("How do I add two numbers?")

    assert len(doc_vectors) == len(docs)
    assert all(len(vec) == len(doc_vectors[0]) for vec in doc_vectors), "Document vectors should have consistent dimensions"
    assert len(query_vector) == len(doc_vectors[0])
    assert all(isinstance(x, float) for x in query_vector), "Query embedding should be a vector of floats"
