"""
citations.py
------------
Formats retrieved document chunks into a readable citation block
shown below each answer in the chat.

EXAMPLE OUTPUT:
  ### 📚 Sources

  **[1]** `WHO_Hypertension.pdf` — Page **14**
  > Elevated blood pressure (≥130/80 mmHg) is classified as hypertension...

  **[2]** `Harrison_Medicine.pdf` — Page **287**
  > Most hypertensive patients remain asymptomatic for years...
"""


def format_citations(chunks: list) -> str:
    """
    Build a markdown citation block from retrieved chunks.

    Args:
        chunks: List of Document objects from retriever.retrieve_chunks()

    Returns:
        Markdown string with numbered sources, filenames, pages, and excerpts.
    """
    if not chunks:
        return "_No sources retrieved._"

    lines = ["### 📚 Sources\n"]
    seen  = set()  # track (filename, page) to flag duplicates

    for i, doc in enumerate(chunks, start=1):
        filename = doc.metadata.get("filename", "Unknown")
        page     = doc.metadata.get("page", "?")
        key      = (filename, page)

        # Short excerpt — first 200 characters of the chunk
        excerpt = doc.page_content.strip().replace("\n", " ")[:200]
        if len(doc.page_content) > 200:
            excerpt += "…"

        note = " *(same page)*" if key in seen else ""
        seen.add(key)

        lines.append(
            f"**[{i}]** `{filename}` — Page **{page}**{note}\n"
            f"> {excerpt}\n"
        )

    return "\n".join(lines)
