"""
app.py  —  Medical RAG Assistant
---------------------------------
Main entry point. Wires all modules together into a Gradio chat UI.

FIXES INCLUDED:
  ✅ server_name="127.0.0.1"  → fixes macOS localhost error
  ✅ No shutil / data/uploads  → Gradio temp paths used directly
  ✅ PDF merge                 → uploading new PDFs keeps old ones in index
  ✅ Auto LLM task detection   → works with T5 and Mistral/BioMistral

HOW TO RUN:
  python app.py
  Open → http://127.0.0.1:7860
"""

import os
import gradio as gr

from src.pdf_parser  import load_pdfs
from src.chunker     import chunk_documents
from src.vectorstore import build_vectorstore, load_vectorstore
from src.retriever   import retrieve_chunks, format_context
from src.llm_chain   import build_llm, build_rag_chain, generate_answer
from src.citations   import format_citations

# ── Globals loaded once at startup ────────────────────────────────────────────
_rag_chain   = None   # prompt + LLM chain
_vectorstore = None   # FAISS index


def initialise_llm():
    """Load the LLM once. Slow on first run (downloads model ~250 MB)."""
    global _rag_chain
    if _rag_chain is None:
        print("[INFO] Initialising LLM chain...")
        _rag_chain = build_rag_chain(build_llm())
        print("[INFO] LLM chain ready.")


def process_pdfs(files):
    """
    Runs when user clicks 'Process PDFs'.
    Gradio passes uploaded files as objects with a .name (temp path).
    No copying needed — we use the temp paths directly.
    """
    global _vectorstore

    if not files:
        return "⚠️ Please upload at least one PDF file first."

    file_paths = [f if isinstance(f, str) else f.name for f in files]

    # Step 1: Parse
    docs = load_pdfs(file_paths)
    if not docs:
        return "❌ Could not extract text. Make sure PDFs are not scanned images."

    # Step 2: Chunk
    chunks = chunk_documents(docs)
    if not chunks:
        return "❌ Chunking failed. Try adjusting chunk size."

    # Step 3: Embed + store in FAISS (merges with existing index)
    try:
        _vectorstore = build_vectorstore(chunks)
    except Exception as e:
        return f"❌ Failed to build vector index: {e}"

    names = [os.path.basename(f) for f in file_paths]
    return (
        f"✅ Processed **{len(names)}** file(s): {', '.join(names)}\n\n"
        f"📄 Pages: **{len(docs)}** → Chunks: **{len(chunks)}**\n\n"
        "Ask your questions in the chat below ➤"
    )


def chat(message, history):
    global _vectorstore, _rag_chain

    if not message.strip():
        return "", history

    if _vectorstore is None:
        _vectorstore = load_vectorstore()

    if _vectorstore is None:
        reply = (
            "⚠️ No documents indexed yet.\n\n"
            "Please upload one or more PDFs and click **⚙️ Process PDFs** first."
        )
        history.append({"role": "user", "content": message})
        history.append({"role": "assistant", "content": reply})
        return "", history

    if _rag_chain is None:
        initialise_llm()

    chunks = retrieve_chunks(_vectorstore, message, top_k=10)
    context = format_context(chunks)
    answer = generate_answer(_rag_chain, context, message)
    citations = format_citations(chunks)

    history.append({"role": "user", "content": message})
    history.append({"role": "assistant", "content": f"{answer}\n\n---\n{citations}"})
    return "", history

def preload_test_pdf():
    global _vectorstore
    test_path = "data/uploads/who_hypertension.pdf"
    
    if not os.path.exists(test_path):
        print(f"[WARNING] Test PDF not found: {test_path}")
        return "⚠️ Test PDF not found at data/uploads/who_hypertension.pdf"
    
    print(f"[INFO] Preloading test PDF: {test_path}")
    docs = load_pdfs([test_path])
    if not docs:
        return "❌ Could not extract text from test PDF."
    chunks = chunk_documents(docs)
    _vectorstore = build_vectorstore(chunks)
    print(f"[INFO] Test PDF loaded → {len(chunks)} chunks indexed.")
    return (
        f"✅ Preloaded **who_hypertension.pdf**\n\n"
        f"📄 Pages: **{len(docs)}** → Chunks: **{len(chunks)}**\n\n"
        "You can ask questions directly, or upload more PDFs above ➤"
    )

# ── Gradio UI ──────────────────────────────────────────────────────────────────
with gr.Blocks(
    title="Medical RAG Assistant",
    theme=gr.themes.Soft(primary_hue="teal"),
) as demo:

    gr.Markdown(
        "# 🏥 Medical RAG Assistant\n"
        "Upload medical PDFs → click **Process PDFs** → ask questions.\n"
        "Answers are grounded in your documents with page-level citations."
    )

    with gr.Row():
        with gr.Column(scale=1):
            pdf_upload  = gr.File(
                label="📄 Upload Medical PDFs",
                file_types=[".pdf"],
                file_count="multiple",
            )
            process_btn = gr.Button("⚙️ Process PDFs", variant="primary")
            status_box  = gr.Markdown("_Upload PDFs above, then click Process._")

        with gr.Column(scale=2):
            chatbot = gr.Chatbot(label="Chat", height=460, bubble_full_width=False, type="messages")
            msg_box = gr.Textbox(
                placeholder="e.g. What are the symptoms of hypertension?",
                label="Your Question",
                lines=2,
            )
            with gr.Row():
                send_btn  = gr.Button("Send ➤", variant="primary")
                clear_btn = gr.Button("🗑 Clear Chat")

    # Wire up buttons
    process_btn.click(fn=process_pdfs, inputs=[pdf_upload], outputs=[status_box])
    send_btn.click(fn=chat, inputs=[msg_box, chatbot], outputs=[msg_box, chatbot])
    msg_box.submit(fn=chat, inputs=[msg_box, chatbot], outputs=[msg_box, chatbot])
    clear_btn.click(fn=lambda: ([], ""), outputs=[chatbot, msg_box])
    demo.load(fn=preload_test_pdf, outputs=[status_box])

    gr.Markdown(
        "_⚠️ For educational purposes only. "
        "Always consult a qualified medical professional._"
    )


if __name__ == "__main__":
    initialise_llm()
    preload_test_pdf()
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=True,
    )