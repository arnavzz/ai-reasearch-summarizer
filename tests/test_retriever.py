"""
Tests for retrieval functionality
"""

import pytest
import tempfile
import shutil
import os
import sys
from unittest.mock import Mock, patch

# Add the backend directory to the path
backend_path = os.path.join(os.path.dirname(__file__), '..', 'app', 'backend')
sys.path.insert(0, backend_path)

try:
    from src.retrieval.retriever import (
        DocumentRetriever, HybridRetriever, RetrievalResult, 
        BM25Index, CrossEncoderReranker
    )
    from src.index.faiss_index import FAISSIndex, IndexedChunk
except ImportError:
    # Alternative import path
    sys.path.append(os.path.join(backend_path, 'src'))
    from retrieval.retriever import (
        DocumentRetriever, HybridRetriever, RetrievalResult, 
        BM25Index, CrossEncoderReranker
    )
    from index.faiss_index import FAISSIndex, IndexedChunk

class TestBM25Index:
    """Test cases for BM25 sparse retrieval"""
    
    def setup_method(self):
        """Set up test fixtures"""
        self.temp_dir = tempfile.mkdtemp()
        self.bm25_index = BM25Index(os.path.join(self.temp_dir, "bm25_test"))
    
    def teardown_method(self):
        """Clean up test fixtures"""
        shutil.rmtree(self.temp_dir, ignore_errors=True)
    
    def create_test_chunks(self):
        """Create test chunks for indexing"""
        chunks = [
            IndexedChunk(
                chunk_id="chunk-1",
                paper_id="paper-1",
                section_id="sec-1",
                heading="Machine Learning",
                page_start=1,
                page_end=1,
                text="Machine learning algorithms are used for pattern recognition and data analysis."
            ),
            IndexedChunk(
                chunk_id="chunk-2",
                paper_id="paper-1",
                section_id="sec-2",
                heading="Deep Learning",
                page_start=2,
                page_end=2,
                text="Deep learning uses neural networks with multiple layers for complex pattern recognition."
            ),
            IndexedChunk(
                chunk_id="chunk-3",
                paper_id="paper-2",
                section_id="sec-1",
                heading="Natural Language Processing",
                page_start=1,
                page_end=1,
                text="Natural language processing enables computers to understand and process human language."
            )
        ]
        return chunks
    
    def test_bm25_initialization(self):
        """Test BM25 index initialization"""
        assert self.bm25_index.index is not None
        assert self.bm25_index.query_parser is not None
        
        stats = self.bm25_index.get_statistics()
        assert stats['total_documents'] == 0
    
    def test_add_chunks_to_bm25(self):
        """Test adding chunks to BM25 index"""
        chunks = self.create_test_chunks()
        
        # Add chunks
        self.bm25_index.add_chunks(chunks)
        
        # Check statistics
        stats = self.bm25_index.get_statistics()
        assert stats['total_documents'] == 3
    
    def test_bm25_search(self):
        """Test BM25 search functionality"""
        chunks = self.create_test_chunks()
        self.bm25_index.add_chunks(chunks)
        
        # Search for machine learning
        results = self.bm25_index.search("machine learning", top_k=2)
        
        assert len(results) > 0
        assert len(results) <= 2
        
        # Results should be (chunk_id, score) tuples
        for chunk_id, score in results:
            assert isinstance(chunk_id, str)
            assert isinstance(score, (int, float))
            assert score > 0
    
    def test_bm25_empty_query(self):
        """Test BM25 with empty query"""
        chunks = self.create_test_chunks()
        self.bm25_index.add_chunks(chunks)
        
        results = self.bm25_index.search("", top_k=5)
        assert len(results) == 0
        
        results = self.bm25_index.search("   ", top_k=5)
        assert len(results) == 0
    
    def test_text_cleaning(self):
        """Test text cleaning for BM25"""
        # Test heading removal
        text_with_heading = "[Introduction] This is some content about machine learning."
        cleaned = self.bm25_index._clean_text(text_with_heading)
        assert "[Introduction]" not in cleaned
        assert "machine learning" in cleaned
        
        # Test normalization
        messy_text = "This   has    multiple\n\tspaces and\ttabs."
        cleaned = self.bm25_index._clean_text(messy_text)
        assert "  " not in cleaned  # No double spaces
        assert cleaned == cleaned.lower()  # Lowercase

class TestCrossEncoderReranker:
    """Test cases for cross-encoder reranker"""
    
    def setup_method(self):
        """Set up test fixtures"""
        # Use a mock model to avoid downloading
        self.reranker = CrossEncoderReranker()
        self.reranker.enabled = False  # Disable by default for testing
    
    def create_test_chunks(self):
        """Create test chunks"""
        chunks = [
            IndexedChunk(
                chunk_id="chunk-1",
                paper_id="paper-1",
                section_id="sec-1",
                heading="ML",
                page_start=1,
                page_end=1,
                text="Machine learning is a subset of artificial intelligence."
            ),
            IndexedChunk(
                chunk_id="chunk-2",
                paper_id="paper-1",
                section_id="sec-2",
                heading="DL",
                page_start=2,
                page_end=2,
                text="Deep learning uses neural networks for pattern recognition."
            )
        ]
        return chunks
    
    def test_reranker_disabled(self):
        """Test reranker when disabled"""
        chunks = self.create_test_chunks()
        
        results = self.reranker.rerank("machine learning", chunks, top_k=2)
        
        assert len(results) == 2
        for chunk, score in results:
            assert isinstance(chunk, IndexedChunk)
            assert score == 0.0  # Should be 0 when disabled
    
    @patch('src.retrieval.retriever.CrossEncoder')
    def test_reranker_enabled(self, mock_cross_encoder):
        """Test reranker when enabled with mocked model"""
        # Mock the cross-encoder model
        mock_model = Mock()
        mock_model.predict.return_value = [0.9, 0.7]  # Mock scores
        mock_cross_encoder.return_value = mock_model
        
        # Enable reranker
        self.reranker.model = mock_model
        self.reranker.enabled = True
        
        chunks = self.create_test_chunks()
        results = self.reranker.rerank("machine learning", chunks, top_k=2)
        
        assert len(results) == 2
        
        # Should be sorted by score (descending)
        assert results[0][1] >= results[1][1]
        assert results[0][1] == 0.9
        assert results[1][1] == 0.7

class TestHybridRetriever:
    """Test cases for hybrid retrieval system"""
    
    def setup_method(self):
        """Set up test fixtures"""
        self.temp_dir = tempfile.mkdtemp()
        
        # Create mock FAISS index
        self.mock_faiss_index = Mock(spec=FAISSIndex)
        self.mock_faiss_index.get_statistics.return_value = {
            'total_chunks': 0,
            'total_papers': 0
        }
        
        # Create hybrid retriever with BM25 disabled for simpler testing
        self.retriever = HybridRetriever(
            faiss_index=self.mock_faiss_index,
            bm25_index_dir=os.path.join(self.temp_dir, "bm25"),
            enable_bm25=False,  # Disable for unit testing
            enable_reranker=False
        )
    
    def teardown_method(self):
        """Clean up test fixtures"""
        shutil.rmtree(self.temp_dir, ignore_errors=True)
    
    def create_mock_search_results(self):
        """Create mock FAISS search results"""
        from src.index.faiss_index import SearchResult
        
        chunks = [
            IndexedChunk(
                chunk_id="chunk-1",
                paper_id="paper-1",
                section_id="sec-1",
                heading="Introduction",
                page_start=1,
                page_end=1,
                text="Machine learning is important for AI."
            ),
            IndexedChunk(
                chunk_id="chunk-2",
                paper_id="paper-1",
                section_id="sec-2",
                heading="Methods",
                page_start=2,
                page_end=2,
                text="We use deep learning techniques."
            )
        ]
        
        results = [
            SearchResult(chunk=chunks[0], score=0.9, rank=1),
            SearchResult(chunk=chunks[1], score=0.7, rank=2)
        ]
        
        return results
    
    def test_hybrid_retriever_initialization(self):
        """Test hybrid retriever initialization"""
        assert self.retriever.faiss_index == self.mock_faiss_index
        assert self.retriever.enable_bm25 == False
        assert self.retriever.enable_reranker == False
        assert self.retriever.dense_weight == 0.7
        assert self.retriever.sparse_weight == 0.3
    
    def test_dense_retrieval_only(self):
        """Test retrieval with only dense (FAISS) search"""
        # Mock FAISS search results
        mock_results = self.create_mock_search_results()
        self.mock_faiss_index.search.return_value = mock_results
        
        # Perform retrieval
        results = self.retriever.retrieve("machine learning", k=2)
        
        # Verify results
        assert len(results) <= 2
        assert all(isinstance(r, RetrievalResult) for r in results)
        
        # Check that FAISS was called
        self.mock_faiss_index.search.assert_called_once()
        
        # Check result properties
        if results:
            result = results[0]
            assert result.dense_score > 0
            assert result.sparse_score == 0  # BM25 disabled
            assert result.final_score > 0
            assert result.source_info is not None
            assert 'pages' in result.source_info
    
    def test_empty_query_handling(self):
        """Test handling of empty queries"""
        results = self.retriever.retrieve("", k=5)
        assert len(results) == 0
        
        results = self.retriever.retrieve("   ", k=5)
        assert len(results) == 0
    
    def test_retrieval_result_properties(self):
        """Test RetrievalResult properties"""
        chunk = IndexedChunk(
            chunk_id="test-chunk",
            paper_id="test-paper",
            section_id="test-section",
            heading="Test Heading",
            page_start=1,
            page_end=2,
            text="Test content"
        )
        
        result = RetrievalResult(
            chunk=chunk,
            dense_score=0.8,
            sparse_score=0.6,
            hybrid_score=0.7,
            rank=1
        )
        
        # Check source info is populated
        assert result.source_info is not None
        assert result.source_info['paper_id'] == "test-paper"
        assert result.source_info['pages'] == "1-2"
        
        # Test single page
        chunk.page_end = 1
        result2 = RetrievalResult(chunk=chunk, dense_score=0.5, rank=1)
        assert result2.source_info['pages'] == "1"
    
    def test_get_statistics(self):
        """Test getting retrieval statistics"""
        stats = self.retriever.get_statistics()
        
        assert 'dense_retrieval' in stats
        assert 'sparse_retrieval' in stats
        assert 'hybrid_config' in stats
        
        config = stats['hybrid_config']
        assert config['enable_bm25'] == False
        assert config['enable_reranker'] == False
        assert config['dense_weight'] == 0.7
        assert config['sparse_weight'] == 0.3

class TestDocumentRetriever:
    """Test cases for simplified document retriever interface"""
    
    def setup_method(self):
        """Set up test fixtures"""
        # Create mock FAISS index
        self.mock_faiss_index = Mock(spec=FAISSIndex)
        self.mock_faiss_index.get_statistics.return_value = {
            'total_chunks': 0,
            'total_papers': 0
        }
        
        # Create document retriever
        self.doc_retriever = DocumentRetriever(
            faiss_index=self.mock_faiss_index,
            enable_bm25=False,
            enable_reranker=False
        )
    
    def test_document_retriever_initialization(self):
        """Test document retriever initialization"""
        assert self.doc_retriever.hybrid_retriever is not None
        assert isinstance(self.doc_retriever.hybrid_retriever, HybridRetriever)
    
    def test_simple_retrieve_interface(self):
        """Test the simplified retrieve interface"""
        # Mock the hybrid retriever
        mock_retrieval_result = RetrievalResult(
            chunk=IndexedChunk(
                chunk_id="test-chunk",
                paper_id="test-paper",
                section_id="test-section",
                heading="Test",
                page_start=1,
                page_end=1,
                text="Test content"
            ),
            dense_score=0.8,
            sparse_score=0.0,
            hybrid_score=0.8,
            final_score=0.8,
            rank=1
        )
        
        # Mock the hybrid retriever's retrieve method
        self.doc_retriever.hybrid_retriever.retrieve = Mock(return_value=[mock_retrieval_result])
        
        # Test retrieval
        results = self.doc_retriever.retrieve("test query", k=5)
        
        # Verify results format
        assert len(results) == 1
        result = results[0]
        
        # Check required fields
        required_fields = [
            'chunk_id', 'paper_id', 'section_id', 'heading', 'text',
            'page_start', 'page_end', 'pages', 'score', 'rank', 'scores'
        ]
        
        for field in required_fields:
            assert field in result
        
        # Check specific values
        assert result['chunk_id'] == "test-chunk"
        assert result['paper_id'] == "test-paper"
        assert result['pages'] == "1"
        assert result['score'] == 0.8
        assert result['rank'] == 1
        
        # Check scores breakdown
        assert 'scores' in result
        scores = result['scores']
        assert 'dense' in scores
        assert 'sparse' in scores
        assert 'hybrid' in scores

class TestRetrievalIntegration:
    """Integration tests for retrieval system"""
    
    def setup_method(self):
        """Set up test fixtures"""
        self.temp_dir = tempfile.mkdtemp()
    
    def teardown_method(self):
        """Clean up test fixtures"""
        shutil.rmtree(self.temp_dir, ignore_errors=True)
    
    @pytest.mark.skipif(not os.getenv('RUN_INTEGRATION_TESTS'), 
                       reason="Integration tests require RUN_INTEGRATION_TESTS=1")
    def test_end_to_end_retrieval(self):
        """Test end-to-end retrieval with real indices"""
        # This would require setting up real FAISS and BM25 indices
        # For now, we'll create a mock test
        pass
    
    def test_retrieval_with_filters(self):
        """Test retrieval with paper and section filters"""
        # Mock FAISS index
        mock_faiss_index = Mock(spec=FAISSIndex)
        mock_faiss_index.get_statistics.return_value = {'total_chunks': 0, 'total_papers': 0}
        
        # Create retriever
        retriever = HybridRetriever(
            faiss_index=mock_faiss_index,
            enable_bm25=False,
            enable_reranker=False
        )
        
        # Mock search results
        mock_faiss_index.search.return_value = []
        
        # Test with filters
        results = self.retriever.retrieve(
            query="test",
            k=5,
            paper_ids=["paper-1", "paper-2"],
            section_ids=["sec-1"]
        )
        
        # Should handle filters gracefully
        assert isinstance(results, list)

if __name__ == "__main__":
    pytest.main([__file__])
