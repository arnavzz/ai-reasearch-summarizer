"""
Tests for PDF Parser functionality
"""

import pytest
import os
import sys
import tempfile
from unittest.mock import Mock, patch
from io import BytesIO

# Add the backend directory to the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'app', 'backend'))

from src.parsing.pdf_parser import PDFParser, ParsedDocument, Section, Page, Heading

class TestPDFParser:
    """Test cases for PDFParser class"""
    
    def setup_method(self):
        """Set up test fixtures"""
        self.parser = PDFParser()
    
    def test_parser_initialization(self):
        """Test PDFParser initialization"""
        parser = PDFParser(min_section_length=200, page_fallback_size=3)
        assert parser.min_section_length == 200
        assert parser.page_fallback_size == 3
    
    def test_heading_pattern_matching(self):
        """Test heading pattern matching"""
        test_cases = [
            ("1. Introduction", True),
            ("2.1 Methods", True),
            ("Abstract", True),
            ("INTRODUCTION", True),
            ("I. Background", True),
            ("This is a regular sentence.", False),
            ("", False)
        ]
        
        for text, expected in test_cases:
            result = self.parser._matches_heading_pattern(text)
            assert result == expected, f"Failed for text: '{text}'"
    
    def test_heading_detection_in_line(self):
        """Test heading detection based on formatting"""
        # Mock font data for a heading (large, bold)
        heading_fonts = [
            {'text': 'Introduction', 'font': 'Arial-Bold', 'size': 16, 'flags': 16, 'color': 0}
        ]
        
        # Mock font data for regular text (smaller, not bold)
        regular_fonts = [
            {'text': 'This is regular text', 'font': 'Arial', 'size': 11, 'flags': 0, 'color': 0}
        ]
        
        # Test heading detection
        heading = self.parser._detect_heading_in_line(
            "Introduction", heading_fonts, 0, 1
        )
        assert heading is not None
        assert heading.heading == "Introduction"
        assert heading.is_bold == True
        assert heading.font_size == 16
        
        # Test regular text (should not be detected as heading)
        non_heading = self.parser._detect_heading_in_line(
            "This is regular text that should not be detected as a heading", 
            regular_fonts, 0, 1
        )
        assert non_heading is None
    
    def test_regex_heading_detection(self):
        """Test regex-based heading detection"""
        test_text = """
        This is some text.
        
        1. Introduction
        
        This is the introduction section with some content.
        
        2. Methods
        
        This section describes the methods used.
        
        Abstract
        
        This is the abstract section.
        """
        
        headings = self.parser._detect_regex_headings(test_text, 1)
        
        # Should detect numbered sections and "Abstract"
        heading_texts = [h.heading for h in headings]
        assert "1. Introduction" in heading_texts
        assert "2. Methods" in heading_texts
        assert "Abstract" in heading_texts
    
    def test_heading_deduplication(self):
        """Test heading deduplication"""
        headings = [
            Heading("Introduction", 0, 1, confidence=0.8),
            Heading("INTRODUCTION", 5, 1, confidence=0.7),  # Duplicate (different case)
            Heading("Methods", 100, 2, confidence=0.9),
            Heading("Introduction", 0, 1, confidence=0.6),  # Exact duplicate
        ]
        
        unique_headings = self.parser._deduplicate_headings(headings)
        
        # Should keep only unique headings
        assert len(unique_headings) == 2
        heading_texts = [h.heading for h in unique_headings]
        assert any("introduction" in h.lower() for h in heading_texts)
        assert "Methods" in heading_texts
    
    def test_page_based_sections_fallback(self):
        """Test fallback to page-based sections when no headings found"""
        # Create mock pages without headings
        pages = [
            Page(1, "Content of page 1", [], 100),
            Page(2, "Content of page 2", [], 100),
            Page(3, "Content of page 3", [], 100),
            Page(4, "Content of page 4", [], 100),
        ]
        
        parser = PDFParser(page_fallback_size=2)
        sections = parser._create_page_based_sections(pages)
        
        # Should create 2 sections (2 pages each)
        assert len(sections) == 2
        assert sections[0].heading == "Pages 1-2"
        assert sections[1].heading == "Pages 3-4"
        assert "page 1" in sections[0].text.lower()
        assert "page 4" in sections[1].text.lower()
    
    def test_title_author_extraction(self):
        """Test title and author extraction"""
        # Mock document with metadata
        mock_doc = Mock()
        
        # Test with metadata
        metadata = {
            'title': 'A Great Research Paper',
            'author': 'John Doe, Jane Smith and Bob Johnson'
        }
        
        pages = [
            Page(1, "A Great Research Paper\nJohn Doe, Jane Smith\nAbstract...", [], 100)
        ]
        
        title, authors = self.parser._extract_title_authors(mock_doc, pages, metadata)
        
        assert title == 'A Great Research Paper'
        assert len(authors) == 3
        assert 'John Doe' in authors
        assert 'Jane Smith' in authors
        assert 'Bob Johnson' in authors
    
    def test_section_text_extraction(self):
        """Test section text extraction across pages"""
        pages = [
            Page(1, "Title\nIntroduction\nThis is intro content.", [], 50),
            Page(2, "More intro content.\nMethods\nThis is methods content.", [], 60),
            Page(3, "Results\nThis is results content.", [], 40)
        ]
        
        # Extract text from page 1 to page 2
        section_text = self.parser._extract_section_text(pages, 1, 3, 0, -1)
        
        assert "intro content" in section_text.lower()
        assert "methods content" in section_text.lower()
        assert len(section_text) > 0
    
    def test_to_dict_conversion(self):
        """Test conversion of ParsedDocument to dictionary"""
        # Create a mock parsed document
        pages = [Page(1, "Sample text", [Heading("Title", 0, 1)], 50)]
        sections = [Section("sec-1", "Title", 1, "Sample text")]
        
        parsed_doc = ParsedDocument(
            paper_id="test-123",
            title="Test Paper",
            authors=["Test Author"],
            pages=pages,
            sections=sections,
            raw_text="Sample text",
            metadata={}
        )
        
        result_dict = self.parser.to_dict(parsed_doc)
        
        # Verify dictionary structure
        assert result_dict['paper_id'] == "test-123"
        assert result_dict['title'] == "Test Paper"
        assert result_dict['authors'] == ["Test Author"]
        assert len(result_dict['pages']) == 1
        assert len(result_dict['sections']) == 1
        assert result_dict['raw_text'] == "Sample text"
        
        # Verify page structure
        page_dict = result_dict['pages'][0]
        assert page_dict['page_num'] == 1
        assert page_dict['text'] == "Sample text"
        assert len(page_dict['headings']) == 1
        
        # Verify section structure
        section_dict = result_dict['sections'][0]
        assert section_dict['section_id'] == "sec-1"
        assert section_dict['heading'] == "Title"
        assert section_dict['page'] == 1
        assert section_dict['text'] == "Sample text"

class TestPDFParserIntegration:
    """Integration tests for PDF Parser"""
    
    def setup_method(self):
        """Set up test fixtures"""
        self.parser = PDFParser()
    
    @pytest.mark.skipif(not os.getenv('RUN_INTEGRATION_TESTS'), 
                       reason="Integration tests require RUN_INTEGRATION_TESTS=1")
    def test_parse_sample_pdf(self):
        """Test parsing a sample PDF file (requires actual PDF)"""
        # This test would require a sample PDF file
        # For now, we'll create a mock test
        pass
    
    def test_error_handling_invalid_file(self):
        """Test error handling for invalid file paths"""
        with pytest.raises(Exception):
            self.parser.parse("nonexistent_file.pdf")
    
    @patch('fitz.open')
    def test_parse_with_mock_document(self, mock_fitz_open):
        """Test parsing with a mocked PyMuPDF document"""
        # Create a mock document
        mock_doc = Mock()
        mock_doc.metadata = {
            'title': 'Test Paper',
            'author': 'Test Author'
        }
        mock_doc.page_count = 2
        
        # Create mock pages
        mock_page1 = Mock()
        mock_page1.get_text.return_value = {
            'blocks': [
                {
                    'type': 0,
                    'lines': [
                        {
                            'spans': [
                                {
                                    'text': 'Test Paper Title',
                                    'font': 'Arial-Bold',
                                    'size': 16,
                                    'flags': 16,
                                    'color': 0
                                }
                            ]
                        }
                    ]
                }
            ]
        }
        
        mock_page2 = Mock()
        mock_page2.get_text.return_value = {
            'blocks': [
                {
                    'type': 0,
                    'lines': [
                        {
                            'spans': [
                                {
                                    'text': 'This is the content of page 2.',
                                    'font': 'Arial',
                                    'size': 11,
                                    'flags': 0,
                                    'color': 0
                                }
                            ]
                        }
                    ]
                }
            ]
        }
        
        mock_doc.__getitem__ = lambda self, idx: [mock_page1, mock_page2][idx]
        mock_fitz_open.return_value = mock_doc
        
        # Test parsing
        result = self.parser.parse("test.pdf")
        
        # Verify results
        assert isinstance(result, ParsedDocument)
        assert result.title == 'Test Paper'
        assert len(result.pages) == 2
        assert len(result.sections) > 0
        
        # Verify mock was called
        mock_fitz_open.assert_called_once_with("test.pdf")
        mock_doc.close.assert_called_once()

if __name__ == "__main__":
    pytest.main([__file__])
