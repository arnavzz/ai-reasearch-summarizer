"""
Text embedding functions using sentence-transformers
"""

from typing import List, Union, Optional
import numpy as np
from sentence_transformers import SentenceTransformer
import logging

logger = logging.getLogger(__name__)

# Global model instance for reuse
_model_cache = {}

def get_embedding_model(model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> SentenceTransformer:
    """
    Get or load a sentence transformer model
    
    Args:
        model_name: Name of the sentence-transformer model
        
    Returns:
        Loaded SentenceTransformer model
    """
    if model_name not in _model_cache:
        logger.info(f"Loading embedding model: {model_name}")
        _model_cache[model_name] = SentenceTransformer(model_name)
        logger.info(f"Model loaded successfully. Dimension: {_model_cache[model_name].get_sentence_embedding_dimension()}")
    
    return _model_cache[model_name]

def embed_texts(texts: List[str], 
                model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
                batch_size: int = 32,
                normalize_embeddings: bool = True) -> List[np.ndarray]:
    """
    Generate embeddings for a list of texts
    
    Args:
        texts: List of text strings to embed
        model_name: Name of the sentence-transformer model to use
        batch_size: Batch size for processing
        normalize_embeddings: Whether to normalize embeddings (recommended for cosine similarity)
        
    Returns:
        List of numpy arrays containing embeddings
        
    Raises:
        ValueError: If texts list is empty
        RuntimeError: If embedding generation fails
    """
    if not texts:
        raise ValueError("Input texts list cannot be empty")
    
    if not all(isinstance(text, str) for text in texts):
        raise ValueError("All inputs must be strings")
    
    try:
        model = get_embedding_model(model_name)
        
        # Generate embeddings
        embeddings = model.encode(
            texts,
            batch_size=batch_size,
            convert_to_numpy=True,
            normalize_embeddings=normalize_embeddings,
            show_progress_bar=len(texts) > 100  # Show progress for large batches
        )
        
        # Convert to list of individual arrays
        embedding_list = [embeddings[i] for i in range(len(embeddings))]
        
        logger.info(f"Generated {len(embedding_list)} embeddings with shape {embedding_list[0].shape}")
        
        return embedding_list
        
    except Exception as e:
        logger.error(f"Failed to generate embeddings: {str(e)}")
        raise RuntimeError(f"Embedding generation failed: {str(e)}")

def embed_single_text(text: str, 
                     model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
                     normalize_embeddings: bool = True) -> np.ndarray:
    """
    Generate embedding for a single text
    
    Args:
        text: Text string to embed
        model_name: Name of the sentence-transformer model to use
        normalize_embeddings: Whether to normalize embedding
        
    Returns:
        Numpy array containing the embedding
    """
    embeddings = embed_texts([text], model_name, normalize_embeddings=normalize_embeddings)
    return embeddings[0]

def get_embedding_dimension(model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> int:
    """
    Get the embedding dimension for a model
    
    Args:
        model_name: Name of the sentence-transformer model
        
    Returns:
        Embedding dimension
    """
    model = get_embedding_model(model_name)
    return model.get_sentence_embedding_dimension()

def compute_similarity(embedding1: np.ndarray, embedding2: np.ndarray) -> float:
    """
    Compute cosine similarity between two embeddings
    
    Args:
        embedding1: First embedding vector
        embedding2: Second embedding vector
        
    Returns:
        Cosine similarity score (-1 to 1)
    """
    # Normalize vectors if not already normalized
    norm1 = np.linalg.norm(embedding1)
    norm2 = np.linalg.norm(embedding2)
    
    if norm1 == 0 or norm2 == 0:
        return 0.0
    
    return np.dot(embedding1, embedding2) / (norm1 * norm2)

def batch_compute_similarities(query_embedding: np.ndarray, 
                              embeddings: List[np.ndarray]) -> List[float]:
    """
    Compute similarities between a query embedding and a list of embeddings
    
    Args:
        query_embedding: Query embedding vector
        embeddings: List of embedding vectors to compare against
        
    Returns:
        List of similarity scores
    """
    similarities = []
    for embedding in embeddings:
        similarity = compute_similarity(query_embedding, embedding)
        similarities.append(similarity)
    
    return similarities

# Shape validation functions
def validate_embedding_shape(embedding: np.ndarray, expected_dim: Optional[int] = None) -> bool:
    """
    Validate embedding shape
    
    Args:
        embedding: Embedding array to validate
        expected_dim: Expected embedding dimension
        
    Returns:
        True if shape is valid
    """
    if not isinstance(embedding, np.ndarray):
        return False
    
    if len(embedding.shape) != 1:
        return False
    
    if expected_dim is not None and embedding.shape[0] != expected_dim:
        return False
    
    return True

def validate_embeddings_batch(embeddings: List[np.ndarray]) -> bool:
    """
    Validate a batch of embeddings have consistent shapes
    
    Args:
        embeddings: List of embedding arrays
        
    Returns:
        True if all embeddings have consistent shapes
    """
    if not embeddings:
        return False
    
    expected_dim = embeddings[0].shape[0]
    
    for embedding in embeddings:
        if not validate_embedding_shape(embedding, expected_dim):
            return False
    
    return True
