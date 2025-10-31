"""
Embedding generation module using Sentence Transformers.
"""
from typing import List
from sentence_transformers import SentenceTransformer
import streamlit as st

from ..config import EMBEDDING_MODEL_NAME


class EmbeddingGenerator:
    """Handles text embedding generation."""
    
    def __init__(self):
        self._model = None
    
    @property
    def model(self) -> SentenceTransformer:
        """Lazy load embedding model."""
        if self._model is None:
            with st.spinner(f"Loading embedding model ({EMBEDDING_MODEL_NAME})..."):
                self._model = SentenceTransformer(EMBEDDING_MODEL_NAME)
        return self._model
    
    def create_embeddings(self, texts: List[str]) -> List[List[float]]:
        """
        Create embeddings for a list of texts.
        
        Args:
            texts: List of text strings
            
        Returns:
            List of embedding vectors
        """
        try:
            embeddings = self.model.encode(texts, show_progress_bar=False)
            return embeddings.tolist()
        except Exception as e:
            st.error(f"Error creating embeddings: {e}")
            return []
    
    def create_single_embedding(self, text: str) -> List[float]:
        """
        Create embedding for a single text.
        
        Args:
            text: Input text string
            
        Returns:
            Embedding vector
        """
        try:
            embedding = self.model.encode([text])[0]
            return embedding.tolist()
        except Exception as e:
            st.error(f"Error creating embedding: {e}")
            return []
