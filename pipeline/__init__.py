"""
pipeline/__init__.py
--------------------
Public API of the pipeline package.

Import the RAGPipeline class directly:
    from pipeline import RAGPipeline
"""

from .pipeline import RAGPipeline
from .loader import load_pdfs
from .splitter import split_documents
from .embeddings import EmbeddingManager
from .vector_store import VectorStore
from .retriever import Retriever
from .augmentation import build_context, RAG_PROMPT
from .llm import build_llm_chain

__all__ = [
    "RAGPipeline",
    "load_pdfs",
    "split_documents",
    "EmbeddingManager",
    "VectorStore",
    "Retriever",
    "build_context",
    "RAG_PROMPT",
    "build_llm_chain",
]
