"""
vectorstore.py
--------------
Converts text chunks into vectors (embeddings) and stores them in FAISS.

HOW IT WORKS:
1. Each chunk of text → embedding model → a list of numbers (vector)
2. All vectors stored in FAISS index on disk
3. At query time: question → vector → find nearest chunk vectors → retrieve text

MERGE BEHAVIOUR:
  Uploading a 2nd PDF does NOT delete the 1st one.
  New chunks are merged into the existing FAISS index automatically.
"""

import os
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

# ── Config ─────────────────────────────────────────────────────────────────────
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"  # ~90 MB, downloads once
VECTORSTORE_DIR = "data/vectorstore"                          # saved to disk here


def get_embeddings() -> HuggingFaceEmbeddings:
    """Load the embedding model (cached locally after first download)."""
    print(f"[INFO] Loading embedding model: {EMBEDDING_MODEL}")
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def build_vectorstore(chunks: list) -> FAISS:
    """
    Embed chunks and store in FAISS index.
    Merges into existing index if one already exists on disk.

    Args:
        chunks: List of Document objects from chunker.chunk_documents()

    Returns:
        FAISS vectorstore ready for similarity search.
    """
    if not chunks:
        raise ValueError("No chunks to embed.")

    embeddings = get_embeddings()
    os.makedirs(VECTORSTORE_DIR, exist_ok=True)
    existing = load_vectorstore()

    if existing is not None:
        # MERGE: add new chunks to existing index (old PDFs preserved)
        print(f"[INFO] Merging {len(chunks)} new chunks into existing index...")
        new_vs = FAISS.from_documents(chunks, embeddings)
        existing.merge_from(new_vs)
        existing.save_local(VECTORSTORE_DIR)
        print(f"[INFO] Merged index saved → {VECTORSTORE_DIR}")
        return existing
    else:
        # FRESH: create new index from scratch
        print(f"[INFO] Creating new FAISS index from {len(chunks)} chunks...")
        vs = FAISS.from_documents(chunks, embeddings)
        vs.save_local(VECTORSTORE_DIR)
        print(f"[INFO] New index saved → {VECTORSTORE_DIR}")
        return vs


def load_vectorstore() -> FAISS:
    """
    Load existing FAISS index from disk (if it exists).

    Returns:
        FAISS vectorstore, or None if no index found.
    """
    index_path = os.path.join(VECTORSTORE_DIR, "index.faiss")
    if not os.path.exists(index_path):
        return None
    try:
        embeddings = get_embeddings()
        print(f"[INFO] Loading saved FAISS index from {VECTORSTORE_DIR}")
        return FAISS.load_local(
            VECTORSTORE_DIR,
            embeddings,
            allow_dangerous_deserialization=True,  # required by LangChain 0.2+
        )
    except Exception as e:
        print(f"[WARNING] Could not load index: {e}")
        return None
