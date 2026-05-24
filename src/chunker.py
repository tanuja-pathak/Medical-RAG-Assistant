"""
chunker.py
----------
Splits large pages into smaller overlapping text chunks.

WHY CHUNKING?
- LLMs have a limited context window (can't read 300 pages at once)
- Smaller chunks = more precise retrieval from FAISS
- Overlap = prevents losing context at chunk boundaries

EXAMPLE:
  Page text: "...blood pressure is measured... ...values above 130/80..."
  Chunk 1:   "...blood pressure is measured..."
  Chunk 2:   "...is measured... values above 130/80..."  ← overlaps with chunk 1
"""

from langchain.text_splitter import RecursiveCharacterTextSplitter


def chunk_documents(docs: list, chunk_size: int = 1500, chunk_overlap: int = 200) -> list:
    """
    Split Document objects into smaller overlapping chunks.

    Args:
        docs          : List of Documents from pdf_parser.load_pdfs()
        chunk_size    : Max characters per chunk (default: 500)
        chunk_overlap : Characters shared between adjacent chunks (default: 100)

    Returns:
        List of smaller Document objects.
        Each chunk keeps the original metadata (filename, page number)
        so citations still work after splitting.
    """
    if not docs:
        print("[WARNING] No documents to chunk.")
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        # Try splitting on paragraphs → sentences → words → characters
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,
    )

    chunks = splitter.split_documents(docs)
    print(f"[INFO] {len(docs)} pages → {len(chunks)} chunks")
    return chunks
