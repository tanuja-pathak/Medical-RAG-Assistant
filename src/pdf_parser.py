"""
pdf_parser.py
-------------
Loads PDF files and extracts text page by page.
Uses LangChain's PyPDFLoader which wraps the pypdf library.

HOW IT WORKS:
- Gradio gives us a temp file path when user uploads a PDF
- We pass those paths directly to PyPDFLoader
- Returns one Document object per page (with filename + page number in metadata)
"""

import os
from langchain_community.document_loaders import PyPDFLoader


def load_pdfs(file_paths: list) -> list:
    """
    Load one or more PDF files and return a list of Document objects.

    Args:
        file_paths: List of file paths (comes directly from Gradio upload).

    Returns:
        List of Document objects. Each Document has:
            .page_content  → extracted text
            .metadata      → {"filename": "...", "page": 1}
    """
    all_docs = []

    for path in file_paths:
        # Handle Gradio file objects (have .name) or plain strings
        if hasattr(path, "name"):
            path = path.name

        if not os.path.exists(path):
            print(f"[WARNING] Skipping missing file: {path}")
            continue

        try:
            print(f"[INFO] Loading: {os.path.basename(path)}")
            loader = PyPDFLoader(path)
            docs   = loader.load()

            for doc in docs:
                # Store clean filename for citations
                doc.metadata["filename"] = os.path.basename(path)
                # Make page number 1-indexed (PyPDF uses 0-indexed)
                doc.metadata["page"] = doc.metadata.get("page", 0) + 1

            all_docs.extend(docs)
            print(f"[INFO] → {len(docs)} pages extracted")

        except Exception as e:
            print(f"[ERROR] Could not load {path}: {e}")

    print(f"[INFO] Total pages loaded: {len(all_docs)}")
    return all_docs
