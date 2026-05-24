"""
llm_chain.py
------------
Loads the LLM and builds the RAG chain (prompt + model).

KEY FIX — AUTO-DETECTS MODEL TYPE:
  T5 / Flan-T5  → "text2text-generation"  (encoder-decoder)
  Mistral / LLaMA / GPT → "text-generation" (causal/decoder-only)

  Without this detection, using BioMistral with "text2text-generation"
  causes: "MistralForCausalLM is not supported for text2text-generation"

DEFAULT MODEL: google/flan-t5-base (~250 MB, CPU-friendly, no API key needed)
"""

from langchain_huggingface import HuggingFacePipeline
from langchain.prompts import PromptTemplate
from transformers import pipeline as hf_pipeline

# Models that use "text-generation" (decoder-only / causal LMs)
CAUSAL_KEYWORDS = ["mistral", "biomistral", "llama", "gpt", "falcon",
                   "bloom", "opt", "phi", "gemma", "mpt"]

PROMPT_TEMPLATE = """You are a medical assistant. Extract and summarize the relevant information from the context to answer the question. Be specific and include numbers, ranges, and tables if present.

Context:
{context}

Question: {question}

Answer (be specific, include all relevant numbers and ranges):"""


def _get_task(model_name: str) -> str:
    """Return the correct pipeline task for the given model name."""
    name = model_name.lower()
    for keyword in CAUSAL_KEYWORDS:
        if keyword in name:
            print(f"[INFO] Causal model detected → using 'text-generation'")
            return "text-generation"
    print(f"[INFO] Encoder-decoder model detected → using 'text2text-generation'")
    return "text2text-generation"


def build_llm(model_name: str = "google/flan-t5-large") -> HuggingFacePipeline:
    """
    Download and wrap a HuggingFace model as a LangChain LLM.

    Args:
        model_name: Any HuggingFace model ID.
            Fast/small : "google/flan-t5-base"          (~250 MB)
            Better     : "google/flan-t5-large"         (~800 MB)
            Medical    : "BioMistral/BioMistral-7B"     (~14 GB, needs lots of RAM)

    Returns:
        LangChain HuggingFacePipeline wrapper.
    """
    print(f"[INFO] Loading LLM: {model_name}")
    task = _get_task(model_name)

    kwargs = dict(model=model_name, max_new_tokens=512, do_sample=False)
    if task == "text-generation":
        kwargs["return_full_text"] = False  # don't repeat the prompt in output

    pipe = hf_pipeline(task, **kwargs)
    print(f"[INFO] LLM loaded successfully.")
    return HuggingFacePipeline(pipeline=pipe)


def build_rag_chain(llm: HuggingFacePipeline):
    """
    Combine the prompt template and LLM into a runnable chain.
    Uses LangChain Expression Language (LCEL): prompt | llm

    Args:
        llm: LangChain LLM from build_llm()

    Returns:
        Runnable chain — call with {"context": ..., "question": ...}
    """
    prompt = PromptTemplate(
        input_variables=["context", "question"],
        template=PROMPT_TEMPLATE,
    )
    return prompt | llm


def generate_answer(chain, context: str, question: str) -> str:
    """
    Run the RAG chain and return the answer string.

    Args:
        chain    : Chain from build_rag_chain()
        context  : Formatted context from retriever.format_context()
        question : User's question

    Returns:
        Generated answer string.
    """
    try:
        result = chain.invoke({"context": context, "question": question})
        if isinstance(result, str):
            return result.strip()
        if isinstance(result, dict):
            return str(result.get("generated_text", result.get("text", result))).strip()
        return str(result).strip()
    except Exception as e:
        return f"[ERROR] Could not generate answer: {e}"
