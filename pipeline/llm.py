"""
pipeline/llm.py
---------------
Sets up the Ollama LLM via LangChain and exposes a function to
build the full RAG chain (prompt | llm).
"""

from langchain_ollama import OllamaLLM

from .augmentation import RAG_PROMPT
from .utils import print_section


def build_llm_chain(model: str = "mistral:7b"):
    """
    Connect to a locally-running Ollama model and return a runnable chain.

    Args:
        model: any model name recognised by your local Ollama installation
               e.g. 'mistral:7b', 'llama3', 'phi3', 'gemma:7b'

    Returns:
        A LangChain runnable: RAG_PROMPT | OllamaLLM(model=model)

    Raises:
        ConnectionError-like errors if Ollama is not running locally.
    """
    print_section("LLM", f"Connecting to Ollama model: '{model}' ...")
    llm = OllamaLLM(model=model)
    chain = RAG_PROMPT | llm
    print_section("LLM", "Chain ready")
    return chain
