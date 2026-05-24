"""
retriever.py
------------
Searches the FAISS index to find chunks most relevant to the user's question.

HOW IT WORKS:
1. User question → embedding model → question vector
2. FAISS compares question vector against all stored chunk vectors
3. Returns top-K most similar chunks (cosine similarity)
4. Those chunks become the "context" for the LLM answer
"""


def retrieve_chunks(vectorstore, query: str, top_k: int = 5) -> list:
    """
    Find the top-K most relevant chunks for a given query.

    Args:
        vectorstore : FAISS index (from vectorstore.py)
        query       : User's question as a string
        top_k       : How many chunks to retrieve (default: 5)

    Returns:
        List of Document objects, most relevant first.
        Each has .page_content (text) and .metadata (filename, page).
    """
    if vectorstore is None:
        print("[ERROR] No vectorstore available.")
        return []

    try:
        results = vectorstore.similarity_search(query, k=top_k)
        print(f"[INFO] Retrieved {len(results)} chunks for: '{query[:50]}...'")
        for i, doc in enumerate(results):
            print(f"  [{i+1}] {doc.metadata.get('filename','?')} p.{doc.metadata.get('page','?')}")
        return results
    except Exception as e:
        print(f"[ERROR] Retrieval failed: {e}")
        return []


def format_context(chunks: list) -> str:
    """
    Join retrieved chunks into a single context string for the LLM.
    Each chunk is labelled with its source so the LLM can cite it.

    Args:
        chunks: List of retrieved Document objects

    Returns:
        Formatted string injected into the LLM prompt.
    """
    if not chunks:
        return "No relevant context found in the uploaded documents."

    parts = []
    for i, doc in enumerate(chunks, start=1):
        filename = doc.metadata.get("filename", "unknown")
        page     = doc.metadata.get("page", "?")
        text     = doc.page_content.strip()
        parts.append(f"[Source {i} | {filename} | Page {page}]\n{text}")

    return "\n\n---\n\n".join(parts)
