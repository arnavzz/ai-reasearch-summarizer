"""
Tests for FAISS index functionality
"""

import pytest
import tempfile
import shutil
import os
import sys
import numpy as np
from pathlib import Path

# Add the backend directory to the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'app', 'backend'))

from src.index.faiss_index import FAISSIndex, IndexedChunk, SearchResult
from src.chunking.text_chunker import Chunk

class TestFAISSIndex:
    """Test cases for FAISS index"""
    
    def setup_method(self):
        """Set up test fixtures"""
        # Create temporary directory for test index
        self.temp_dir = tempfile.mkdtemp()
        self.index_path = os.path.join(self.temp_dir, "test_index")
        
        # Create test index
        self.index = FAISSIndex(
            index_path=self.index_path,
            embedding_model="sentence-transformers/all-MiniLM-L6-v2",
            index_type="flat"
        )
    
    def teardown_method(self):
        """Clean up test fixtures"""
        self.index.close()
        shutil.rmtree(self.temp_dir, ignore_errors=True)
    
    def create_test_chunks(self) -> list:
        """Create test chunks for indexing"""
        chunks = [
            Chunk(
                chunk_id="chunk-1",
                section_id="sec-1",
                text="Machine learning is a subset of artificial intelligence that focuses on algorithms.",
                heading_context="Introduction",
                page_start=1,
                page_end=1,
                char_start=0,
                char_end=100,
                token_count=15,
                chunk_index=0
            ),
            Chunk(
                chunk_id="chunk-2",
                section_id="sec-2",
                text="Deep learning uses neural networks with multiple layers to learn complex patterns.",
                heading_context="Methods",
                page_start=2,
                page_end=2,
                char_start=0,
                char_end=100,
                token_count=14,
                chunk_index=0
            ),
            Chunk(
                chunk_id="chunk-3",
                section_id="sec-3",
                text="Natural language processing enables computers to understand human language.",
                heading_context="Applications",
                page_start=3,
                page_end=3,
                char_start=0,
                char_end=100,
                token_count=12,
                chunk_index=0
            )
        ]
        return chunks
    
    def test_index_initialization(self):
        """Test FAISS index initialization"""
        assert self.index.embedding_dim == 384
        assert self.index.index_type == "flat"
        assert self.index.chunk_count == 0
        assert self.index.index is not None
    
    def test_add_chunks(self):
        """Test adding chunks to the index"""
        chunks = self.create_test_chunks()
        
        # Add chunks
        self.index.add_chunks(
            chunks=chunks,
            paper_id="test-paper-1",
            paper_title="Test Paper",
            paper_authors=["Author 1", "Author 2"],
            paper_metadata={"year": 2023}
        )
        
        # Check that chunks were added
        assert self.index.chunk_count == 3
        assert self.index.index.ntotal == 3
        
        # Check statistics
        stats = self.index.get_statistics()
        assert stats['total_chunks'] == 3
        assert stats['total_papers'] == 1
    
    def test_search_functionality(self):
        """Test search functionality"""
        chunks = self.create_test_chunks()
        
        # Add chunks to index
        self.index.add_chunks(
            chunks=chunks,
            paper_id="test-paper-1",
            paper_title="Test Paper"
        )
        
        # Search for machine learning content
        results = self.index.search("machine learning algorithms", top_k=2)
        
        assert len(results) > 0
        assert len(results) <= 2
        
        # Check result structure
        for result in results:
            assert isinstance(result, SearchResult)
            assert isinstance(result.chunk, IndexedChunk)
            assert isinstance(result.score, float)
            assert isinstance(result.rank, int)
            
            # Check chunk data
            chunk = result.chunk
            assert chunk.chunk_id is not None
            assert chunk.paper_id == "test-paper-1"
            assert chunk.text is not None
    
    def test_search_with_text_query(self):
        """Test search with text query"""
        chunks = self.create_test_chunks()
        self.index.add_chunks(chunks, "test-paper-1", "Test Paper")
        
        # Search with text query
        results = self.index.search("neural networks deep learning", top_k=3)
        
        assert len(results) > 0
        
        # The chunk about deep learning should rank highly
        top_result = results[0]
        assert "neural networks" in top_result.chunk.text.lower() or "deep learning" in top_result.chunk.text.lower()
    
    def test_search_with_embedding_query(self):
        """Test search with embedding vector"""
        chunks = self.create_test_chunks()
        self.index.add_chunks(chunks, "test-paper-1", "Test Paper")
        
        # Create a query embedding
        from src.embeddings.embed import embed_single_text
        query_embedding = embed_single_text("artificial intelligence")
        
        # Search with embedding
        results = self.index.search(query_embedding, top_k=2)
        
        assert len(results) > 0
        assert len(results) <= 2
    
    def test_search_with_filters(self):
        """Test search with paper and section filters"""
        chunks = self.create_test_chunks()
        
        # Add chunks for two different papers
        self.index.add_chunks(chunks[:2], "paper-1", "Paper 1")
        self.index.add_chunks(chunks[2:], "paper-2", "Paper 2")
        
        # Search with paper filter
        results_paper1 = self.index.search("machine learning", paper_ids=["paper-1"])
        results_paper2 = self.index.search("machine learning", paper_ids=["paper-2"])
        
        # Check that results are filtered correctly
        for result in results_paper1:
            assert result.chunk.paper_id == "paper-1"
        
        for result in results_paper2:
            assert result.chunk.paper_id == "paper-2"
    
    def test_empty_index_search(self):
        """Test search on empty index"""
        results = self.index.search("test query", top_k=5)
        assert len(results) == 0
    
    def test_save_and_load_index(self):
        """Test saving and loading index"""
        chunks = self.create_test_chunks()
        
        # Add chunks and save
        self.index.add_chunks(chunks, "test-paper-1", "Test Paper")
        self.index.save_index()
        
        # Create new index and load
        new_index = FAISSIndex(
            index_path=self.index_path,
            embedding_model="sentence-transformers/all-MiniLM-L6-v2",
            index_type="flat"
        )
        
        new_index.load_index()
        
        # Check that data was loaded correctly
        assert new_index.chunk_count == 3
        assert new_index.index.ntotal == 3
        
        # Test search on loaded index
        results = new_index.search("machine learning", top_k=2)
        assert len(results) > 0
        
        new_index.close()
    
    def test_get_statistics(self):
        """Test getting index statistics"""
        # Empty index
        stats = self.index.get_statistics()
        assert stats['total_chunks'] == 0
        assert stats['total_papers'] == 0
        
        # Add some data
        chunks = self.create_test_chunks()
        self.index.add_chunks(chunks, "paper-1", "Paper 1")
        
        stats = self.index.get_statistics()
        assert stats['total_chunks'] == 3
        assert stats['total_papers'] == 1
        assert stats['embedding_dimension'] == 384
        assert stats['index_type'] == "flat"
        assert "paper-1" in stats['papers_stats']
        assert stats['papers_stats']['paper-1'] == 3
    
    def test_delete_paper(self):
        """Test deleting a paper from the index"""
        chunks = self.create_test_chunks()
        
        # Add chunks for two papers
        self.index.add_chunks(chunks[:2], "paper-1", "Paper 1")
        self.index.add_chunks(chunks[2:], "paper-2", "Paper 2")
        
        assert self.index.get_statistics()['total_papers'] == 2
        
        # Delete one paper
        self.index.delete_paper("paper-1")
        
        stats = self.index.get_statistics()
        assert stats['total_papers'] == 1
        assert "paper-1" not in stats['papers_stats']
        assert "paper-2" in stats['papers_stats']
    
    def test_rebuild_index(self):
        """Test rebuilding the index"""
        chunks = self.create_test_chunks()
        
        # Add chunks
        self.index.add_chunks(chunks, "paper-1", "Paper 1")
        original_count = self.index.chunk_count
        
        # Delete a paper (creates inconsistency between FAISS and SQLite)
        self.index.delete_paper("paper-1")
        
        # Rebuild index
        self.index.rebuild_index()
        
        # After rebuild, counts should be consistent
        stats = self.index.get_statistics()
        assert stats['total_chunks'] == self.index.index.ntotal
    
    def test_hnsw_index_type(self):
        """Test HNSW index type"""
        hnsw_index = FAISSIndex(
            index_path=os.path.join(self.temp_dir, "hnsw_index"),
            embedding_model="sentence-transformers/all-MiniLM-L6-v2",
            index_type="hnsw"
        )
        
        assert hnsw_index.index_type == "hnsw"
        
        # Add some chunks
        chunks = self.create_test_chunks()
        hnsw_index.add_chunks(chunks, "test-paper", "Test Paper")
        
        # Test search
        results = hnsw_index.search("machine learning", top_k=2)
        assert len(results) > 0
        
        hnsw_index.close()
    
    def test_invalid_index_type(self):
        """Test that invalid index type raises error"""
        with pytest.raises(ValueError, match="Unsupported index type"):
            FAISSIndex(
                index_path=os.path.join(self.temp_dir, "invalid_index"),
                index_type="invalid_type"
            )
    
    def test_context_manager(self):
        """Test using index as context manager"""
        chunks = self.create_test_chunks()
        
        with FAISSIndex(
            index_path=os.path.join(self.temp_dir, "context_index"),
            index_type="flat"
        ) as index:
            index.add_chunks(chunks, "test-paper", "Test Paper")
            results = index.search("machine learning", top_k=1)
            assert len(results) > 0
        
        # Index should be closed after context

class TestFAISSIndexIntegration:
    """Integration tests for FAISS index"""
    
    def setup_method(self):
        """Set up test fixtures"""
        self.temp_dir = tempfile.mkdtemp()
        self.index_path = os.path.join(self.temp_dir, "integration_index")
    
    def teardown_method(self):
        """Clean up test fixtures"""
        shutil.rmtree(self.temp_dir, ignore_errors=True)
    
    def test_large_scale_indexing(self):
        """Test indexing a larger number of chunks"""
        index = FAISSIndex(
            index_path=self.index_path,
            index_type="flat"
        )
        
        # Create 50 test chunks
        chunks = []
        for i in range(50):
            chunk = Chunk(
                chunk_id=f"chunk-{i}",
                section_id=f"sec-{i % 5}",
                text=f"This is test chunk number {i} about various topics in machine learning and AI.",
                heading_context=f"Section {i % 5}",
                page_start=i // 10 + 1,
                page_end=i // 10 + 1,
                char_start=0,
                char_end=100,
                token_count=15,
                chunk_index=i % 10
            )
            chunks.append(chunk)
        
        # Add chunks in batches
        for i in range(0, 50, 10):
            batch = chunks[i:i+10]
            index.add_chunks(batch, f"paper-{i//10}", f"Paper {i//10}")
        
        # Test statistics
        stats = index.get_statistics()
        assert stats['total_chunks'] == 50
        assert stats['total_papers'] == 5
        
        # Test search
        results = index.search("machine learning", top_k=10)
        assert len(results) == 10
        
        # Test that results are ranked by relevance
        scores = [result.score for result in results]
        assert scores == sorted(scores, reverse=True)  # Should be in descending order
        
        index.close()
    
    def test_persistence_across_sessions(self):
        """Test that index persists across different sessions"""
        # Session 1: Create and populate index
        index1 = FAISSIndex(index_path=self.index_path, index_type="flat")
        
        chunks = [
            Chunk("chunk-1", "sec-1", "Machine learning algorithms", "ML", 1, 1, 0, 50, 10, 0),
            Chunk("chunk-2", "sec-2", "Deep learning neural networks", "DL", 2, 2, 0, 50, 10, 0)
        ]
        
        index1.add_chunks(chunks, "persistent-paper", "Persistent Paper")
        index1.save_index()
        index1.close()
        
        # Session 2: Load existing index
        index2 = FAISSIndex(index_path=self.index_path, index_type="flat")
        index2.load_index()
        
        # Should have the same data
        stats = index2.get_statistics()
        assert stats['total_chunks'] == 2
        assert stats['total_papers'] == 1
        
        # Should be able to search
        results = index2.search("machine learning", top_k=1)
        assert len(results) > 0
        assert results[0].chunk.paper_id == "persistent-paper"
        
        index2.close()

if __name__ == "__main__":
    pytest.main([__file__])
