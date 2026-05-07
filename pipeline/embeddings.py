"""
pipeline/embeddings.py
----------------------
Generates dense vector embeddings using a local SentenceTransformer model.
The model is downloaded once and cached on disk for subsequent runs.
"""

import os
from typing import List

import numpy as np
from sentence_transformers import SentenceTransformer

from .utils import print_section


class EmbeddingManager:
    """
    Wraps a SentenceTransformer model for generating text embeddings.

    The model is loaded from *model_dir* if it already exists locally,
    otherwise it is downloaded from HuggingFace Hub and saved there.
    """

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        model_dir: str = "./models",
    ):
        self.model_name = model_name
        self.model_path = os.path.join(model_dir, model_name)
        os.makedirs(model_dir, exist_ok=True)

        if os.path.exists(self.model_path):
            print_section("Embeddings", f"Loading from cache: {self.model_path}")
            self.model = SentenceTransformer(self.model_path)
        else:
            print_section("Embeddings", f"Downloading '{model_name}' ...")
            self.model = SentenceTransformer(model_name)
            self.model.save(self.model_path)
            print_section("Embeddings", f"Saved to: {self.model_path}")

        dim = self.model.get_sentence_embedding_dimension()
        print_section("Embeddings", f"Model ready — dimension: {dim}")

    def embed(self, texts: List[str]) -> np.ndarray:
        """Return an (N, dim) numpy array of embeddings for *texts*."""
        return self.model.encode(texts, show_progress_bar=True)
