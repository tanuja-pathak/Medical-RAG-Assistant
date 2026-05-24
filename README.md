# 🏥 Medical RAG Assistant

Ask questions about any medical PDF — WHO guidelines, research papers,
textbooks. Answers are generated **only from your uploaded documents**
with page-level citations.

---

## 📁 Project Structure

```
MedRAG/
├── app.py                  ← Run this (Gradio UI + main logic)
├── requirements.txt
├── README.md
├── src/
│   ├── __init__.py
│   ├── pdf_parser.py       ← Load & parse PDFs (PyPDF)
│   ├── chunker.py          ← Split pages into overlapping chunks
│   ├── vectorstore.py      ← Embed chunks + store in FAISS
│   ├── retriever.py        ← Similarity search over FAISS
│   ├── llm_chain.py        ← Prompt template + HuggingFace LLM
│   └── citations.py        ← Format source citations for display
└── data/
    └── vectorstore/        ← FAISS index saved here automatically
```


---

## 🖥️ How to Use

1. **Upload PDFs** in the left panel (WHO guidelines, research papers, etc.)
2. Click **⚙️ Process PDFs** — parses, chunks, embeds, indexes
3. **Ask questions** in the chat — e.g. *"What are symptoms of hypertension?"*
4. See **answer + citations** with filename and page number

---

## ⚙️ Configuration

| What | File 
|------|------|
| Embedding model | `src/vectorstore.py` |
| LLM model | `src/llm_chain.py` |
| Chunk size | `src/chunker.py` |
| Top-K retrieval | `app.py` |


---

## 🧠 RAG Pipeline

```
Upload PDF
    ↓ pdf_parser.py     Extract text page by page
    ↓ chunker.py        Split into 500-char overlapping chunks
    ↓ vectorstore.py    Embed with MiniLM → store in FAISS (saved to disk)

Ask question
    ↓ retriever.py      Embed question → find top-5 similar chunks
    ↓ llm_chain.py      Inject chunks into prompt → flan-t5-base generates answer
    ↓ citations.py      Show filename + page for each source chunk
    ↓ Gradio UI         Display answer + citations in chat
```

---

