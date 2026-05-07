"""
pipeline/retriever.py
---------------------
Embeds a user query and fetches the most relevant document chunks
from the vector store.
"""

from typing import Any, Dict, List

from .embeddings import EmbeddingManager
from .vector_store import VectorStore
from .utils import print_section


class Retriever:
    """
    Converts a natural-language query into an embedding, queries ChromaDB,
    and returns the top-K most similar document chunks with metadata.
    """

    def __init__(self, vector_store: VectorStore, embedding_manager: EmbeddingManager):
        self.vector_store = vector_store
        self.embedding_manager = embedding_manager

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        score_threshold: float = 0.0,
    ) -> List[Dict[str, Any]]:
        """
        Retrieve relevant chunks for *query*.

        Args:
            query           : natural-language search question
            top_k           : number of chunks to fetch from ChromaDB
            score_threshold : minimum cosine similarity score (0 – 1)

        Returns:
            List of dicts, each containing:
                rank            : position in result list (1-indexed)
                id              : ChromaDB document id
                content         : raw text of the chunk
                metadata        : source file, page number, etc.
                similarity_score: cosine similarity (1 - distance)
        """
        print_section("Retriever", f"Query: '{query}' | top_k={top_k}")

        query_emb = self.embedding_manager.embed([query])[0]
        raw = self.vector_store.query(query_emb, top_k=top_k)

        retrieved: List[Dict[str, Any]] = []
        if raw["documents"] and raw["documents"][0]:
            for rank, (doc_id, doc, meta, dist) in enumerate(
                zip(
                    raw["ids"][0],
                    raw["documents"][0],
                    raw["metadatas"][0],
                    raw["distances"][0],
                ),
                start=1,
            ):
                score = 1 - dist  # ChromaDB returns cosine distance; convert to similarity
                if score >= score_threshold:
                    retrieved.append(
                        {
                            "rank": rank,
                            "id": doc_id,
                            "content": doc,
                            "metadata": meta,
                            "similarity_score": score,
                        }
                    )

        print_section("Retriever", f"Retrieved {len(retrieved)} chunk(s)")
        return retrieved
