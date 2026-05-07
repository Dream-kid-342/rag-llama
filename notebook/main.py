import numpy as np
from sentence_transformers import SentenceTransformer
# import chromadb
# from chromadb.config import Settings
import uuid
from typing import List, Dict,Any, Tuple
from sklearn.metrics.pairwise import cosine_similarity


class EmbeddingManager:
    """Handles Document embedding generation using SentenceTransformer"""
    def __init__(self, model_name: str="all-MiniLM-L6-v2"):
        """
        Initialize the EmbeddingManager
        Args:
            model_name:HuggingFace model name for sentence embedding
        """
        self.model_name = model_name
        self.model = None
        self._load_model()

    def _load_model(self):
        """Load Sentence Transformer model"""
        try:
            print(f"Loading Sentence Transformer model: {self.model_name}")
            self.model = SentenceTransformer(self.model_name)
            print(f"Model Loaded Successfully, Embedding dimentions: {self.model.get_sentence_embedding_dimension()}")
        except Exception as e:
            print(f"Error Loading model: {self.model_name}: {e}")
            raise

    def generate_emdeddings(self, texts: List[str]) -> np.ndarray:
        """
        Generate embeddings for a list of texts
        Args:
            texts: List of texts to embed
        Returns:
            numpy array of embeddings with shape (len(texts), embedding_dim)

        """
        if not self.model:
            raise ValueError("No model loaded")

        print(f"Generating embeddinngs for {len(texts)} texts...")
        emdeddings = self.model.encode(texts, show_progress_bar=True)
        print(f"Embedding shape: {emdeddings.shape}")
        return emdeddings



## Initialize the embdedding Manager
embedding_manager = EmbeddingManager()
print(embedding_manager)
