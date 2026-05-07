"""
pipeline/vector_store.py
------------------------
Manages persistent storage and similarity search of document embeddings
using ChromaDB.
"""

import os
import uuid
from typing import Any, Dict, List

import numpy as np
import chromadb

from .utils import print_section


class VectorStore:
    """
    Wraps a ChromaDB persistent collection for storing and querying embeddings.
    """

    def __init__(
        self,
        collection_name: str = "pdf_documents",
        persist_dir: str = "./data/vector_store",
    ):
        os.makedirs(persist_dir, exist_ok=True)
        self.client = chromadb.PersistentClient(path=persist_dir)
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"description": "PDF document embeddings for RAG"},
        )
        print_section(
            "VectorStore",
            f"Collection '{collection_name}' — {self.collection.count()} docs stored",
        )

    def add_documents(self, chunks: List[Any], embeddings: np.ndarray):
        """
        Insert document chunks and their embeddings into the collection.

        Args:
            chunks     : list of LangChain Document objects
            embeddings : numpy array of shape (len(chunks), embedding_dim)
        """
        if len(chunks) != len(embeddings):
            raise ValueError(
                f"Mismatch: {len(chunks)} chunks vs {len(embeddings)} embeddings"
            )

        ids, metadatas, texts, vecs = [], [], [], []
        for i, (chunk, emb) in enumerate(zip(chunks, embeddings)):
            ids.append(f"doc_{uuid.uuid4().hex[:8]}_{i}")

            meta = dict(chunk.metadata)
            meta["doc_index"] = i
            meta["content_length"] = len(chunk.page_content)
            metadatas.append(meta)

            texts.append(chunk.page_content)
            vecs.append(emb.tolist())

        self.collection.add(
            ids=ids,
            metadatas=metadatas,
            embeddings=vecs,
            documents=texts,
        )
        print_section(
            "VectorStore",
            f"Added {len(chunks)} chunks — total: {self.collection.count()}",
        )

    def query(self, query_embedding: np.ndarray, top_k: int = 5) -> Dict:
        """
        Run a nearest-neighbour search against the stored embeddings.

        Returns the raw ChromaDB result dict with keys:
            ids, documents, metadatas, distances
        """
        return self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=top_k,
        )
