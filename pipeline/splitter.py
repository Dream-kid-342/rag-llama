"""
pipeline/splitter.py
--------------------
Splits loaded documents into overlapping chunks suitable for embedding.
"""

from typing import List, Any

from langchain.text_splitter import RecursiveCharacterTextSplitter

from .utils import print_section


def split_documents(
    documents: List[Any],
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> List[Any]:
    """
    Split a list of LangChain Documents into smaller overlapping chunks.

    Args:
        documents    : list of Document objects from the loader
        chunk_size   : maximum characters per chunk
        chunk_overlap: number of characters to overlap between consecutive chunks

    Returns:
        List of Document chunks.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", " ", ""],
    )
    chunks = splitter.split_documents(documents)
    print_section(
        "Splitter",
        f"{len(documents)} pages → {len(chunks)} chunks "
        f"(size={chunk_size}, overlap={chunk_overlap})",
    )
    return chunks
