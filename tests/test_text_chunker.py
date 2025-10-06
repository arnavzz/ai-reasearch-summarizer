"""
Tests for Text Chunker functionality
"""

import pytest
import sys
import os
from unittest.mock import Mock

# Add the backend directory to the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'app', 'backend'))

from src.chunking.text_chunker import TextChunker, Chunk, ChunkedDocument
from src.parsing.pdf_parser import ParsedDocument, Section, Page, Heading

class TestTextChunker:
    """Test cases for TextChunker class"""
    
    def setup_method(self):
        """Set up test fixtures"""
        self.chunker = TextChunker(
            target_chunk_size=100,  # Smaller for testing
            overlap_size=20,
            min_chunk_size=30,
            max_chunk_size=150
        )
    
    def test_chunker_initialization(self):
        """Test TextChunker initialization with custom parameters"""
        chunker = TextChunker(
            target_chunk_size=300,
            overlap_size=30,
            min_chunk_size=50,
            max_chunk_size=500,
            preserve_sentences=False,
            include_heading_context=False
        )
        
        assert chunker.target_chunk_size == 300
        assert chunker.overlap_size == 30
        assert chunker.min_chunk_size == 50
        assert chunker.max_chunk_size == 500
        assert chunker.preserve_sentences == False
        assert chunker.include_heading_context == False
    
    def test_tokenization(self):
        """Test text tokenization"""
        text = "This is a test sentence. It has multiple words and punctuation!"
        tokens = self.chunker._tokenize(text)
        
        # Should tokenize words and punctuation separately
        assert len(tokens) > 10
        assert "This" in tokens
        assert "sentence" in tokens
        assert "." in tokens
        assert "!" in tokens
    
    def test_token_positions(self):
        """Test token position calculation"""
        text = "Hello world! How are you?"
        tokens = self.chunker._tokenize(text)
        positions = self.chunker._get_token_positions(text, tokens)
        
        assert len(positions) == len(tokens)
        
        # Check first token position
        assert positions[0]['token'] == 'Hello'
        assert positions[0]['start'] == 0
        assert positions[0]['end'] == 5
        
        # Check that positions are in order
        for i in range(1, len(positions)):
            assert positions[i]['start'] >= positions[i-1]['end']
    
    def test_prepare_chunk_text_with_heading(self):
        """Test chunk text preparation with heading context"""
        chunker = TextChunker(include_heading_context=True)
        
        heading = "1. Introduction"
        text = "This is the introduction content."
        
        result = chunker._prepare_chunk_text(heading, text)
        
        assert "[Introduction]" in result
        assert text in result
        assert result.startswith("[Introduction]")
    
    def test_prepare_chunk_text_without_heading(self):
        """Test chunk text preparation without heading context"""
        chunker = TextChunker(include_heading_context=False)
        
        heading = "1. Introduction"
        text = "This is the introduction content."
        
        result = chunker._prepare_chunk_text(heading, text)
        
        assert result == text
        assert "[Introduction]" not in result
    
    def test_chunk_text_only_small(self):
        """Test chunking small text that fits in one chunk"""
        text = "This is a short text that should fit in one chunk."
        chunks = self.chunker.chunk_text_only(text, "Test Heading")
        
        assert len(chunks) == 1
        assert chunks[0].text == "[Test Heading]\n\nThis is a short text that should fit in one chunk."
        assert chunks[0].token_count < self.chunker.target_chunk_size
        assert chunks[0].chunk_index == 0
    
    def test_chunk_text_only_large(self):
        """Test chunking large text that needs multiple chunks"""
        # Create a text that will definitely need multiple chunks
        words = ["word"] * 200  # 200 words should exceed target_chunk_size of 100
        text = " ".join(words)
        
        chunks = self.chunker.chunk_text_only(text, "Large Text")
        
        assert len(chunks) > 1
        
        # Check chunk properties
        for i, chunk in enumerate(chunks):
            assert chunk.chunk_index == i
            assert chunk.section_id == "raw-text"
            assert chunk.heading_context == "Large Text"
            assert "[Large Text]" in chunk.text
        
        # Check overlaps
        for i in range(1, len(chunks)):
            assert chunks[i].overlap_with_previous > 0
    
    def test_chunk_single_section_small(self):
        """Test chunking a single small section"""
        section = Section(
            section_id="sec-1",
            heading="Introduction",
            page=1,
            text="This is a small introduction section that fits in one chunk.",
            confidence=0.9
        )
        
        pages = [Page(1, "Page content", [], 100)]
        chunks = self.chunker._chunk_section(section, pages)
        
        assert len(chunks) == 1
        assert chunks[0].section_id == "sec-1"
        assert chunks[0].heading_context == "Introduction"
        assert "[Introduction]" in chunks[0].text
        assert chunks[0].page_start == 1
        assert chunks[0].page_end == 1
    
    def test_chunk_single_section_large(self):
        """Test chunking a single large section"""
        # Create a large section text
        large_text = " ".join(["sentence"] * 300)  # Large text
        
        section = Section(
            section_id="sec-2",
            heading="Methods",
            page=2,
            text=large_text,
            confidence=0.8
        )
        
        pages = [Page(2, "Page content", [], 100)]
        chunks = self.chunker._chunk_section(section, pages)
        
        assert len(chunks) > 1
        
        # Check that all chunks belong to the same section
        for chunk in chunks:
            assert chunk.section_id == "sec-2"
            assert chunk.heading_context == "Methods"
            assert "[Methods]" in chunk.text
    
    def test_chunk_document_multiple_sections(self):
        """Test chunking a document with multiple sections"""
        # Create sections
        sections = [
            Section("sec-1", "Abstract", 1, "Short abstract content.", confidence=0.9),
            Section("sec-2", "Introduction", 1, "Medium introduction content with more text to make it longer.", confidence=0.8),
            Section("sec-3", "Methods", 2, " ".join(["method"] * 150), confidence=0.7)  # Large section
        ]
        
        pages = [
            Page(1, "Page 1 content", [], 100),
            Page(2, "Page 2 content", [], 100)
        ]
        
        parsed_doc = ParsedDocument(
            paper_id="test-123",
            title="Test Paper",
            authors=["Test Author"],
            pages=pages,
            sections=sections,
            raw_text="Combined text",
            metadata={}
        )
        
        chunked_doc = self.chunker.chunk_document(parsed_doc)
        
        assert chunked_doc.paper_id == "test-123"
        assert chunked_doc.title == "Test Paper"
        assert chunked_doc.total_chunks > 0
        
        # Check that we have chunks from different sections
        section_ids = set(chunk.section_id for chunk in chunked_doc.chunks)
        assert "sec-1" in section_ids
        assert "sec-2" in section_ids
        assert "sec-3" in section_ids
    
    def test_page_range_calculation(self):
        """Test page range calculation for sections"""
        section = Section("sec-1", "Test", 2, "content", confidence=0.9)
        pages = [
            Page(1, "Page 1", [], 100),
            Page(2, "Page 2", [], 100),
            Page(3, "Page 3", [], 100)
        ]
        
        start_page, end_page = self.chunker._calculate_page_range(section, pages)
        
        assert start_page == 2  # Section starts on page 2
        assert end_page >= start_page  # End page should be >= start page
    
    def test_sentence_boundary_adjustment(self):
        """Test sentence boundary adjustment"""
        text = "First sentence. Second sentence. Third sentence. Fourth sentence."
        tokens = self.chunker._tokenize(text)
        positions = self.chunker._get_token_positions(text, tokens)
        
        # Test adjustment near a sentence boundary
        start_idx = 0
        end_idx = len(tokens) // 2  # Middle of text
        
        adjusted_end = self.chunker._adjust_for_sentence_boundary(
            text, positions, start_idx, end_idx
        )
        
        # Should return a valid index
        assert 0 <= adjusted_end <= len(tokens)
    
    def test_chunk_statistics(self):
        """Test chunk statistics calculation"""
        chunks = [
            Chunk("1", "sec-1", "text1", "heading1", 1, 1, 0, 10, 50, 0),
            Chunk("2", "sec-1", "text2", "heading1", 1, 1, 10, 20, 75, 1),
            Chunk("3", "sec-2", "text3", "heading2", 2, 2, 0, 15, 60, 0)
        ]
        
        chunked_doc = ChunkedDocument(
            paper_id="test",
            title="Test",
            total_chunks=3,
            chunks=chunks,
            chunking_config={}
        )
        
        stats = self.chunker.get_chunk_statistics(chunked_doc)
        
        assert stats['total_chunks'] == 3
        assert stats['avg_chunk_size'] == (50 + 75 + 60) / 3
        assert stats['min_chunk_size'] == 50
        assert stats['max_chunk_size'] == 75
        assert stats['total_tokens'] == 185
        assert stats['sections_chunked'] == 2  # sec-1 and sec-2
    
    def test_to_dict_conversion(self):
        """Test conversion of ChunkedDocument to dictionary"""
        chunks = [
            Chunk("1", "sec-1", "text1", "heading1", 1, 1, 0, 10, 50, 0)
        ]
        
        chunked_doc = ChunkedDocument(
            paper_id="test-123",
            title="Test Paper",
            total_chunks=1,
            chunks=chunks,
            chunking_config={'target_chunk_size': 100}
        )
        
        result_dict = self.chunker.to_dict(chunked_doc)
        
        assert result_dict['paper_id'] == "test-123"
        assert result_dict['title'] == "Test Paper"
        assert result_dict['total_chunks'] == 1
        assert len(result_dict['chunks']) == 1
        assert 'statistics' in result_dict
        assert 'chunking_config' in result_dict
        
        # Check chunk structure
        chunk_dict = result_dict['chunks'][0]
        assert chunk_dict['chunk_id'] == "1"
        assert chunk_dict['section_id'] == "sec-1"
        assert chunk_dict['text'] == "text1"
        assert chunk_dict['token_count'] == 50
    
    def test_empty_section_handling(self):
        """Test handling of empty sections"""
        section = Section("sec-1", "Empty", 1, "", confidence=0.5)
        pages = [Page(1, "Page content", [], 100)]
        
        chunks = self.chunker._chunk_section(section, pages)
        
        assert len(chunks) == 0  # Should return no chunks for empty section
    
    def test_whitespace_only_section(self):
        """Test handling of whitespace-only sections"""
        section = Section("sec-1", "Whitespace", 1, "   \n\t   ", confidence=0.5)
        pages = [Page(1, "Page content", [], 100)]
        
        chunks = self.chunker._chunk_section(section, pages)
        
        assert len(chunks) == 0  # Should return no chunks for whitespace-only section

class TestTextChunkerIntegration:
    """Integration tests for TextChunker"""
    
    def setup_method(self):
        """Set up test fixtures"""
        self.chunker = TextChunker()
    
    def test_realistic_document_chunking(self):
        """Test chunking a realistic document structure"""
        # Create a realistic document with multiple sections of varying sizes
        sections = [
            Section(
                "sec-1", 
                "Abstract", 
                1, 
                "This paper presents a novel approach to machine learning. We propose a new algorithm that improves accuracy by 15% over existing methods.",
                confidence=0.9
            ),
            Section(
                "sec-2",
                "1. Introduction",
                1,
                "Machine learning has become increasingly important in recent years. " * 50,  # Much longer section
                confidence=0.8
            ),
            Section(
                "sec-3",
                "2. Related Work",
                2,
                "Previous work in this area includes several important contributions. " * 80,  # Very long section
                confidence=0.7
            ),
            Section(
                "sec-4",
                "3. Conclusion",
                3,
                "In conclusion, our method shows significant improvements.",
                confidence=0.9
            )
        ]
        
        pages = [
            Page(1, "Page 1 content", [], 500),
            Page(2, "Page 2 content", [], 600),
            Page(3, "Page 3 content", [], 300)
        ]
        
        parsed_doc = ParsedDocument(
            paper_id="realistic-test",
            title="A Novel Machine Learning Approach",
            authors=["John Doe", "Jane Smith"],
            pages=pages,
            sections=sections,
            raw_text="Combined document text",
            metadata={}
        )
        
        # Chunk the document
        chunked_doc = self.chunker.chunk_document(parsed_doc)
        
        # Verify results
        assert chunked_doc.total_chunks > 0
        assert len(chunked_doc.chunks) == chunked_doc.total_chunks
        
        # Check that short sections become single chunks
        abstract_chunks = [c for c in chunked_doc.chunks if c.section_id == "sec-1"]
        assert len(abstract_chunks) == 1
        
        conclusion_chunks = [c for c in chunked_doc.chunks if c.section_id == "sec-4"]
        assert len(conclusion_chunks) == 1
        
        # Check that longer sections are split into multiple chunks
        intro_chunks = [c for c in chunked_doc.chunks if c.section_id == "sec-2"]
        related_work_chunks = [c for c in chunked_doc.chunks if c.section_id == "sec-3"]
        
        # At least one of these should have multiple chunks
        assert len(intro_chunks) > 1 or len(related_work_chunks) > 1
        
        # Verify all chunks have proper metadata
        for chunk in chunked_doc.chunks:
            assert chunk.chunk_id is not None
            assert chunk.section_id is not None
            assert chunk.text is not None
            assert chunk.token_count > 0
            assert chunk.page_start > 0
            assert chunk.page_end >= chunk.page_start
        
        # Get and verify statistics
        stats = self.chunker.get_chunk_statistics(chunked_doc)
        assert stats['total_chunks'] == chunked_doc.total_chunks
        assert stats['sections_chunked'] == 4
        assert stats['avg_chunk_size'] > 0
    
    def test_chunker_with_different_configurations(self):
        """Test chunker with different configuration parameters"""
        section = Section(
            "sec-1",
            "Test Section",
            1,
            "This is a test section with enough content to be split into multiple chunks when using small chunk sizes. " * 10,
            confidence=0.8
        )
        
        pages = [Page(1, "Page content", [], 100)]
        
        # Test with small chunks
        small_chunker = TextChunker(target_chunk_size=50, overlap_size=10)
        small_chunks = small_chunker._chunk_section(section, pages)
        
        # Test with large chunks
        large_chunker = TextChunker(target_chunk_size=200, overlap_size=20)
        large_chunks = large_chunker._chunk_section(section, pages)
        
        # Small chunker should produce more chunks
        assert len(small_chunks) > len(large_chunks)
        
        # Test without heading context
        no_heading_chunker = TextChunker(include_heading_context=False)
        no_heading_chunks = no_heading_chunker._chunk_section(section, pages)
        
        # Chunks without heading context should not contain section heading
        for chunk in no_heading_chunks:
            assert "[Test Section]" not in chunk.text

if __name__ == "__main__":
    pytest.main([__file__])
