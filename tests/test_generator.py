"""
Tests for text generation and summarization functionality
"""

import pytest
import tempfile
import shutil
import os
import sys
import json
from unittest.mock import Mock, patch, MagicMock

# Add the backend directory to the path
backend_path = os.path.join(os.path.dirname(__file__), '..', 'app', 'backend')
sys.path.insert(0, backend_path)

try:
    from src.generator.generator import (
        TextGenerator, ResearchSummarizer, SummaryOutput, 
        SourceSnippet, PromptTemplates
    )
    from src.index.faiss_index import IndexedChunk
except ImportError:
    # Alternative import path
    sys.path.append(os.path.join(backend_path, 'src'))
    from generator.generator import (
        TextGenerator, ResearchSummarizer, SummaryOutput, 
        SourceSnippet, PromptTemplates
    )
    from index.faiss_index import IndexedChunk

class TestPromptTemplates:
    """Test cases for prompt templates"""
    
    def setup_method(self):
        """Set up test fixtures"""
        self.templates = PromptTemplates()
    
    def test_section_summary_template(self):
        """Test section summary template formatting"""
        template = self.templates.SECTION_SUMMARY_TEMPLATE
        
        formatted = template.format(
            section_heading="Introduction",
            content="This is the introduction content."
        )
        
        assert "Introduction" in formatted
        assert "This is the introduction content." in formatted
        assert "Summary:" in formatted
    
    def test_global_summary_template(self):
        """Test global summary template formatting"""
        template = self.templates.GLOBAL_SUMMARY_TEMPLATE
        
        formatted = template.format(
            title="Test Paper",
            section_summaries="- Introduction: Test intro\n- Methods: Test methods"
        )
        
        assert "Test Paper" in formatted
        assert "Introduction: Test intro" in formatted
        assert "TLDR" in formatted
        assert "KEY CONTRIBUTIONS" in formatted
    
    def test_extraction_template(self):
        """Test extraction template formatting"""
        template = self.templates.EXTRACTION_TEMPLATE
        
        formatted = template.format(
            content="This paper presents novel methods and significant results."
        )
        
        assert "novel methods" in formatted
        assert "KEY CONTRIBUTIONS" in formatted
        assert "METHODS" in formatted
    
    def test_tldr_template(self):
        """Test TLDR template formatting"""
        template = self.templates.TLDR_TEMPLATE
        
        formatted = template.format(
            title="Machine Learning Paper",
            content="This paper discusses ML algorithms."
        )
        
        assert "Machine Learning Paper" in formatted
        assert "ML algorithms" in formatted
        assert "TLDR:" in formatted

class TestTextGenerator:
    """Test cases for TextGenerator class"""
    
    def setup_method(self):
        """Set up test fixtures"""
        # Use a mock model to avoid downloading large models in tests
        self.generator = TextGenerator(model_name="mock-model")
        self.generator.pipeline = None  # Will be mocked
    
    def test_generator_initialization(self):
        """Test TextGenerator initialization"""
        generator = TextGenerator(
            model_name="test-model",
            max_length=256,
            temperature=0.5
        )
        
        assert generator.model_name == "test-model"
        assert generator.max_length == 256
        assert generator.temperature == 0.5
        assert isinstance(generator.templates, PromptTemplates)
    
    def test_clean_generated_text(self):
        """Test text cleaning functionality"""
        test_cases = [
            ("Summary: This is a test summary.", "This is a test summary."),
            ("TLDR: Short summary here.", "Short summary here."),
            ("  Multiple   spaces   here  ", "Multiple spaces here"),
            ("Generated: Output text here", "Output text here")
        ]
        
        for input_text, expected in test_cases:
            result = self.generator._clean_generated_text(input_text)
            assert result == expected
    
    @patch('src.generator.generator.pipeline')
    @patch('src.generator.generator.AutoTokenizer')
    @patch('src.generator.generator.AutoModelForSeq2SeqLM')
    def test_model_loading(self, mock_model, mock_tokenizer, mock_pipeline):
        """Test model loading with mocks"""
        # Mock the components
        mock_tokenizer.from_pretrained.return_value = Mock()
        mock_model.from_pretrained.return_value = Mock()
        mock_pipeline.return_value = Mock()
        
        # Test loading
        self.generator.load_model()
        
        # Verify mocks were called
        mock_tokenizer.from_pretrained.assert_called_once()
        mock_model.from_pretrained.assert_called_once()
        mock_pipeline.assert_called_once()
    
    def test_generate_text_with_mock(self):
        """Test text generation with mocked pipeline"""
        # Mock pipeline
        mock_pipeline = Mock()
        mock_pipeline.return_value = [{'generated_text': 'This is generated text.'}]
        self.generator.pipeline = mock_pipeline
        
        # Test generation
        result = self.generator.generate_text("Test prompt")
        
        assert result == "This is generated text."
        mock_pipeline.assert_called_once_with("Test prompt")
    
    def test_generate_section_summary(self):
        """Test section summary generation"""
        # Mock the generate_text method
        self.generator.generate_text = Mock(return_value="This section discusses machine learning algorithms.")
        
        result = self.generator.generate_section_summary(
            "Introduction",
            "This is a long introduction about machine learning..."
        )
        
        assert result == "This section discusses machine learning algorithms."
        self.generator.generate_text.assert_called_once()
    
    def test_generate_tldr(self):
        """Test TLDR generation"""
        # Mock the generate_text method
        self.generator.generate_text = Mock(return_value="This paper improves ML accuracy by 15%.")
        
        result = self.generator.generate_tldr(
            "Machine Learning Improvements",
            "This paper presents new algorithms..."
        )
        
        assert result == "This paper improves ML accuracy by 15%."
        self.generator.generate_text.assert_called_once()
    
    def test_extract_structured_info(self):
        """Test structured information extraction"""
        # Mock the generate_text method with structured output
        mock_output = """
        KEY CONTRIBUTIONS:
        - Novel algorithm design
        - Improved accuracy by 15%
        
        METHODS:
        - Deep learning approach
        - Cross-validation testing
        
        RESULTS:
        - 94% accuracy achieved
        - Outperformed baselines
        
        LIMITATIONS:
        - Limited to English text
        - Requires large datasets
        """
        
        self.generator.generate_text = Mock(return_value=mock_output)
        
        result = self.generator.extract_structured_info("Test content")
        
        # Check that structured info was parsed correctly
        assert 'contributions' in result
        assert 'methods' in result
        assert 'results' in result
        assert 'limitations' in result
        
        assert len(result['contributions']) > 0
        assert len(result['methods']) > 0
        assert len(result['results']) > 0
        assert len(result['limitations']) > 0
    
    def test_parse_structured_extraction(self):
        """Test parsing of structured extraction output"""
        test_text = """
        KEY CONTRIBUTIONS:
        - First contribution here
        - Second contribution here
        
        METHODS:
        - Method one
        - Method two
        
        RESULTS:
        - Result one
        - Result two
        
        LIMITATIONS:
        - Limitation one
        """
        
        result = self.generator._parse_structured_extraction(test_text)
        
        assert result['contributions'] == ['First contribution here', 'Second contribution here']
        assert result['methods'] == ['Method one', 'Method two']
        assert result['results'] == ['Result one', 'Result two']
        assert result['limitations'] == ['Limitation one']

class TestSourceSnippet:
    """Test cases for SourceSnippet dataclass"""
    
    def test_source_snippet_creation(self):
        """Test SourceSnippet creation"""
        snippet = SourceSnippet(
            text="Sample text content",
            paper_id="paper-123",
            section="Introduction",
            page_start=1,
            page_end=2,
            pages="1-2",
            score=0.85
        )
        
        assert snippet.text == "Sample text content"
        assert snippet.paper_id == "paper-123"
        assert snippet.section == "Introduction"
        assert snippet.pages == "1-2"
        assert snippet.score == 0.85

class TestSummaryOutput:
    """Test cases for SummaryOutput dataclass"""
    
    def test_summary_output_creation(self):
        """Test SummaryOutput creation and conversion"""
        source = SourceSnippet(
            text="Test source",
            paper_id="paper-1",
            section="Methods",
            page_start=2,
            page_end=2,
            pages="2",
            score=0.9
        )
        
        summary = SummaryOutput(
            paper_id="paper-1",
            title="Test Paper",
            tldr="This paper improves ML accuracy.",
            short_summary="This paper presents improvements to machine learning algorithms.",
            contributions=["Novel algorithm", "Improved accuracy"],
            methods=["Deep learning", "Cross-validation"],
            results=["94% accuracy", "Outperformed baselines"],
            limitations=["English only", "Large datasets required"],
            sources=[source],
            metadata={"authors": ["Author 1"]}
        )
        
        # Test conversion to dict
        summary_dict = asdict(summary)
        
        assert summary_dict['paper_id'] == "paper-1"
        assert summary_dict['title'] == "Test Paper"
        assert len(summary_dict['contributions']) == 2
        assert len(summary_dict['sources']) == 1
        assert summary_dict['sources'][0]['section'] == "Methods"

class TestResearchSummarizer:
    """Test cases for ResearchSummarizer class"""
    
    def setup_method(self):
        """Set up test fixtures"""
        # Create mocks
        self.mock_retriever = Mock()
        self.mock_generator = Mock()
        self.mock_faiss_index = Mock()
        
        # Create summarizer
        self.summarizer = ResearchSummarizer(
            retriever=self.mock_retriever,
            generator=self.mock_generator,
            faiss_index=self.mock_faiss_index
        )
    
    def test_summarizer_initialization(self):
        """Test ResearchSummarizer initialization"""
        assert self.summarizer.retriever == self.mock_retriever
        assert self.summarizer.generator == self.mock_generator
        assert self.summarizer.faiss_index == self.mock_faiss_index
    
    def test_get_paper_info(self):
        """Test getting paper information"""
        # Mock database cursor
        mock_cursor = Mock()
        mock_row = {
            'title': 'Test Paper',
            'authors': '["Author 1", "Author 2"]',
            'metadata': '{"year": 2023}'
        }
        mock_cursor.fetchone.return_value = mock_row
        
        # Mock database connection
        self.mock_faiss_index.conn.execute.return_value = mock_cursor
        
        # Test
        paper_info = self.summarizer._get_paper_info("test-paper-1")
        
        assert paper_info is not None
        assert paper_info['title'] == 'Test Paper'
        assert paper_info['authors'] == ["Author 1", "Author 2"]
        assert paper_info['metadata']['year'] == 2023
    
    def test_get_paper_info_not_found(self):
        """Test getting paper info when paper not found"""
        # Mock database cursor returning None
        mock_cursor = Mock()
        mock_cursor.fetchone.return_value = None
        self.mock_faiss_index.conn.execute.return_value = mock_cursor
        
        paper_info = self.summarizer._get_paper_info("nonexistent-paper")
        assert paper_info is None
    
    def test_extract_short_summary(self):
        """Test short summary extraction from generated text"""
        test_text = """
        TLDR: This paper improves ML accuracy.
        
        SHORT SUMMARY: This paper presents a novel approach to machine learning 
        that achieves significant improvements in accuracy and efficiency.
        
        KEY CONTRIBUTIONS:
        - Novel algorithm design
        - Improved performance
        """
        
        result = self.summarizer._extract_short_summary(test_text)
        
        assert "novel approach to machine learning" in result.lower()
        assert "accuracy and efficiency" in result.lower()
    
    def test_extract_short_summary_fallback(self):
        """Test short summary extraction fallback"""
        test_text = "This is a generated summary without clear structure. It has multiple sentences. This is the third sentence."
        
        result = self.summarizer._extract_short_summary(test_text)
        
        # Should use first few sentences as fallback
        assert "This is a generated summary" in result
        assert "multiple sentences" in result

class TestGeneratorIntegration:
    """Integration tests for generator (with mocked models)"""
    
    def setup_method(self):
        """Set up test fixtures"""
        self.temp_dir = tempfile.mkdtemp()
    
    def teardown_method(self):
        """Clean up test fixtures"""
        shutil.rmtree(self.temp_dir, ignore_errors=True)
    
    @patch('src.generator.generator.pipeline')
    @patch('src.generator.generator.AutoTokenizer')
    @patch('src.generator.generator.AutoModelForSeq2SeqLM')
    def test_end_to_end_summary_generation(self, mock_model, mock_tokenizer, mock_pipeline_class):
        """Test end-to-end summary generation with mocked components"""
        
        # Mock the pipeline
        mock_pipeline_instance = Mock()
        mock_pipeline_instance.return_value = [{'generated_text': 'Generated summary text.'}]
        mock_pipeline_class.return_value = mock_pipeline_instance
        
        # Mock tokenizer and model
        mock_tokenizer.from_pretrained.return_value = Mock()
        mock_model.from_pretrained.return_value = Mock()
        
        # Create generator
        generator = TextGenerator(model_name="mock-model")
        
        # Test text generation
        result = generator.generate_text("Test prompt")
        assert result == "Generated summary text."
    
    def test_error_handling(self):
        """Test error handling in generation"""
        # Create generator with invalid model
        generator = TextGenerator(model_name="nonexistent-model")
        
        # Mock pipeline to raise exception
        generator.pipeline = Mock()
        generator.pipeline.side_effect = Exception("Model error")
        
        # Test that error is handled gracefully
        result = generator.generate_text("Test prompt")
        assert "[Generation failed:" in result

if __name__ == "__main__":
    pytest.main([__file__])
