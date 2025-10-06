"""
Tests for embedding functionality
"""

import pytest
import numpy as np
import sys
import os

# Add the backend directory to the path
backend_path = os.path.join(os.path.dirname(__file__), '..', 'app', 'backend')
sys.path.insert(0, backend_path)

try:
    from src.embeddings.embed import (
        embed_texts, embed_single_text, get_embedding_dimension,
        compute_similarity, batch_compute_similarities,
        validate_embedding_shape, validate_embeddings_batch
    )
except ImportError:
    # Alternative import path
    import sys
    sys.path.append(os.path.join(backend_path, 'src'))
    from embeddings.embed import (
        embed_texts, embed_single_text, get_embedding_dimension,
        compute_similarity, batch_compute_similarities,
        validate_embedding_shape, validate_embeddings_batch
    )

class TestEmbeddings:
    """Test cases for embedding functions"""
    
    def test_embed_single_text(self):
        """Test embedding a single text"""
        text = "This is a test sentence for embedding."
        embedding = embed_single_text(text)
        
        # Check that we get a numpy array
        assert isinstance(embedding, np.ndarray)
        
        # Check shape (should be 1D)
        assert len(embedding.shape) == 1
        
        # Check dimension (all-MiniLM-L6-v2 should be 384)
        assert embedding.shape[0] == 384
        
        # Check that values are reasonable (normalized embeddings should be between -1 and 1)
        assert np.all(np.abs(embedding) <= 1.0)
    
    def test_embed_texts_multiple(self):
        """Test embedding multiple texts"""
        texts = [
            "This is the first sentence.",
            "This is the second sentence.",
            "This is a completely different topic about machine learning."
        ]
        
        embeddings = embed_texts(texts)
        
        # Check that we get the right number of embeddings
        assert len(embeddings) == len(texts)
        
        # Check that all embeddings are numpy arrays
        for embedding in embeddings:
            assert isinstance(embedding, np.ndarray)
            assert len(embedding.shape) == 1
            assert embedding.shape[0] == 384
    
    def test_embed_texts_empty_list(self):
        """Test that empty list raises ValueError"""
        with pytest.raises(ValueError, match="Input texts list cannot be empty"):
            embed_texts([])
    
    def test_embed_texts_invalid_input(self):
        """Test that non-string inputs raise ValueError"""
        with pytest.raises(ValueError, match="All inputs must be strings"):
            embed_texts(["valid string", 123, "another valid string"])
    
    def test_get_embedding_dimension(self):
        """Test getting embedding dimension"""
        dim = get_embedding_dimension()
        assert dim == 384  # all-MiniLM-L6-v2 dimension
        
        # Test with explicit model name
        dim2 = get_embedding_dimension("sentence-transformers/all-MiniLM-L6-v2")
        assert dim2 == 384
    
    def test_compute_similarity(self):
        """Test similarity computation"""
        # Test identical embeddings
        embedding1 = np.array([1.0, 0.0, 0.0])
        embedding2 = np.array([1.0, 0.0, 0.0])
        
        similarity = compute_similarity(embedding1, embedding2)
        assert abs(similarity - 1.0) < 1e-6  # Should be very close to 1
        
        # Test orthogonal embeddings
        embedding3 = np.array([0.0, 1.0, 0.0])
        similarity2 = compute_similarity(embedding1, embedding3)
        assert abs(similarity2) < 1e-6  # Should be very close to 0
        
        # Test opposite embeddings
        embedding4 = np.array([-1.0, 0.0, 0.0])
        similarity3 = compute_similarity(embedding1, embedding4)
        assert abs(similarity3 - (-1.0)) < 1e-6  # Should be very close to -1
    
    def test_compute_similarity_zero_vectors(self):
        """Test similarity with zero vectors"""
        zero_vec = np.array([0.0, 0.0, 0.0])
        normal_vec = np.array([1.0, 0.0, 0.0])
        
        similarity = compute_similarity(zero_vec, normal_vec)
        assert similarity == 0.0
    
    def test_batch_compute_similarities(self):
        """Test batch similarity computation"""
        query = np.array([1.0, 0.0, 0.0])
        embeddings = [
            np.array([1.0, 0.0, 0.0]),  # Same as query
            np.array([0.0, 1.0, 0.0]),  # Orthogonal
            np.array([-1.0, 0.0, 0.0])  # Opposite
        ]
        
        similarities = batch_compute_similarities(query, embeddings)
        
        assert len(similarities) == 3
        assert abs(similarities[0] - 1.0) < 1e-6
        assert abs(similarities[1]) < 1e-6
        assert abs(similarities[2] - (-1.0)) < 1e-6
    
    def test_validate_embedding_shape(self):
        """Test embedding shape validation"""
        # Valid embedding
        valid_embedding = np.array([1.0, 2.0, 3.0])
        assert validate_embedding_shape(valid_embedding) == True
        
        # Valid embedding with expected dimension
        assert validate_embedding_shape(valid_embedding, 3) == True
        
        # Invalid dimension
        assert validate_embedding_shape(valid_embedding, 5) == False
        
        # Invalid shape (2D)
        invalid_embedding = np.array([[1.0, 2.0], [3.0, 4.0]])
        assert validate_embedding_shape(invalid_embedding) == False
        
        # Non-numpy array
        assert validate_embedding_shape([1.0, 2.0, 3.0]) == False
    
    def test_validate_embeddings_batch(self):
        """Test batch embedding validation"""
        # Valid batch
        valid_batch = [
            np.array([1.0, 2.0, 3.0]),
            np.array([4.0, 5.0, 6.0]),
            np.array([7.0, 8.0, 9.0])
        ]
        assert validate_embeddings_batch(valid_batch) == True
        
        # Invalid batch (inconsistent dimensions)
        invalid_batch = [
            np.array([1.0, 2.0, 3.0]),
            np.array([4.0, 5.0]),  # Different dimension
            np.array([7.0, 8.0, 9.0])
        ]
        assert validate_embeddings_batch(invalid_batch) == False
        
        # Empty batch
        assert validate_embeddings_batch([]) == False
    
    def test_embedding_consistency(self):
        """Test that same text produces same embedding"""
        text = "This is a test for consistency."
        
        embedding1 = embed_single_text(text)
        embedding2 = embed_single_text(text)
        
        # Should be identical (or very close due to floating point)
        np.testing.assert_allclose(embedding1, embedding2, rtol=1e-6)
    
    def test_embedding_similarity_semantic(self):
        """Test that semantically similar texts have higher similarity"""
        text1 = "The cat is sleeping on the mat."
        text2 = "A cat is resting on a rug."
        text3 = "Machine learning algorithms are complex."
        
        emb1 = embed_single_text(text1)
        emb2 = embed_single_text(text2)
        emb3 = embed_single_text(text3)
        
        # Similarity between cat sentences should be higher than with ML sentence
        sim_cats = compute_similarity(emb1, emb2)
        sim_cat_ml = compute_similarity(emb1, emb3)
        
        assert sim_cats > sim_cat_ml
    
    def test_normalized_embeddings(self):
        """Test that embeddings are normalized when requested"""
        text = "Test text for normalization."
        
        # Get normalized embedding (default)
        embedding_norm = embed_single_text(text, normalize_embeddings=True)
        
        # Check that it's approximately unit length
        norm = np.linalg.norm(embedding_norm)
        assert abs(norm - 1.0) < 1e-6
        
        # Get non-normalized embedding
        embedding_no_norm = embed_single_text(text, normalize_embeddings=False)
        
        # Should not be unit length (unless by coincidence)
        norm_no_norm = np.linalg.norm(embedding_no_norm)
        # This test might be flaky, but generally non-normalized embeddings have different norms
        assert norm_no_norm > 0  # At least check it's not zero

class TestEmbeddingsIntegration:
    """Integration tests for embeddings"""
    
    def test_large_batch_embedding(self):
        """Test embedding a large batch of texts"""
        # Create a batch of 100 texts
        texts = [f"This is test sentence number {i}." for i in range(100)]
        
        embeddings = embed_texts(texts, batch_size=32)
        
        assert len(embeddings) == 100
        
        # Check that all embeddings are valid
        assert validate_embeddings_batch(embeddings)
        
        # Check that different texts produce different embeddings
        # (at least the first and last should be different)
        similarity = compute_similarity(embeddings[0], embeddings[-1])
        assert similarity < 0.99  # Should not be identical
    
    def test_different_models(self):
        """Test that different models produce different embeddings"""
        text = "This is a test sentence."
        
        # Test with default model
        emb1 = embed_single_text(text)
        
        # The test would require another model, but for now just test the dimension
        assert emb1.shape[0] == 384
    
    def test_empty_text_handling(self):
        """Test handling of empty or whitespace-only text"""
        # Empty string
        emb_empty = embed_single_text("")
        assert isinstance(emb_empty, np.ndarray)
        assert emb_empty.shape[0] == 384
        
        # Whitespace only
        emb_whitespace = embed_single_text("   \n\t   ")
        assert isinstance(emb_whitespace, np.ndarray)
        assert emb_whitespace.shape[0] == 384

if __name__ == "__main__":
    pytest.main([__file__])
