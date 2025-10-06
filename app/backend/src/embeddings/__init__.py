"""
Text embeddings and vector generation module
"""

from .embedding_service import EmbeddingService
from .embed import embed_texts, embed_single_text, get_embedding_dimension

__all__ = ["EmbeddingService", "embed_texts", "embed_single_text", "get_embedding_dimension"]
