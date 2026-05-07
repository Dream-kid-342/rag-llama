"""
pipeline/augmentation.py
-------------------------
Builds the context string from retrieved chunks and defines the
RAG prompt template passed to the LLM.
"""

from typing import Any, Dict, List

# Use langchain_core directly to avoid version-mismatch issues with langchain.prompts
from langchain_core.prompts import PromptTemplate


RAG_PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template="""You are a helpful assistant. Use ONLY the context below to answer the question.
If the answer is not contained in the context, say "I don't have enough information to answer that."

Context:
{context}

Question: {question}

Answer:""",
)


def build_context(retrieved_docs: List[Dict[str, Any]]) -> str:
    """
    Concatenate retrieved chunks into a single context string for the LLM.

    Each chunk is prefixed with its source file, page number, and
    similarity score so the model can reference them if needed.

    Args:
        retrieved_docs: output of Retriever.retrieve()

    Returns:
        A formatted multi-chunk context string.
    """
    if not retrieved_docs:
        return "No relevant documents found."

    parts = []
    for doc in retrieved_docs:
        source = doc["metadata"].get("source_file", "unknown")
        page   = doc["metadata"].get("page", "?")
        score  = doc["similarity_score"]
        parts.append(
            f"[Source: {source} | Page: {page} | Score: {score:.3f}]\n"
            f"{doc['content']}"
        )

    return "\n\n---\n\n".join(parts)
