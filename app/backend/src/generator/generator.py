"""
Text Generation and Summarization using Open LLMs
"""

import os
import json
import logging
from typing import List, Dict, Any, Optional, Union
from dataclasses import dataclass, asdict
from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM
import re

from ..retrieval.retriever import DocumentRetriever
from ..index.faiss_index import FAISSIndex

logger = logging.getLogger(__name__)

@dataclass
class SourceSnippet:
    """Source snippet with attribution"""
    text: str
    paper_id: str
    section: str
    page_start: int
    page_end: int
    pages: str
    score: float

@dataclass
class SummaryOutput:
    """Structured summary output"""
    paper_id: str
    title: str
    tldr: str
    short_summary: str
    contributions: List[str]
    methods: List[str]
    results: List[str]
    limitations: List[str]
    sources: List[SourceSnippet]
    metadata: Dict[str, Any]

class PromptTemplates:
    """Prompt templates for different summarization tasks"""
    
    SECTION_SUMMARY_TEMPLATE = """
Summarize the following research paper section in 2-3 sentences. Focus on the key points and findings.

Section: {section_heading}
Content: {content}

Summary:"""

    GLOBAL_SUMMARY_TEMPLATE = """
Based on the following section summaries from a research paper, create a comprehensive summary.

Paper Title: {title}

Section Summaries:
{section_summaries}

Please provide a structured summary with the following components:

TLDR (1 sentence): 
SHORT SUMMARY (2-3 sentences):
KEY CONTRIBUTIONS (list 2-4 main contributions):
METHODS (list 2-3 key methods used):
RESULTS (list 2-3 main findings):
LIMITATIONS (list 1-2 limitations mentioned):

Structured Summary:"""

    EXTRACTION_TEMPLATE = """
Extract specific information from the following research paper content.

Content: {content}

Extract and list:
1. KEY CONTRIBUTIONS (what are the main contributions of this work?)
2. METHODS (what methods/approaches were used?)
3. RESULTS (what were the main findings/results?)
4. LIMITATIONS (what limitations are mentioned?)

Please format as lists with bullet points.

Extraction:"""

    TLDR_TEMPLATE = """
Create a single sentence TLDR (Too Long; Didn't Read) summary for this research paper.

Title: {title}
Content: {content}

The TLDR should capture the main contribution and finding in one clear sentence.

TLDR:"""

class TextGenerator:
    """
    Text generator using open LLMs for research paper summarization
    """
    
    def __init__(self, 
                 model_name: str = None,
                 max_length: int = 512,
                 min_length: int = 50,
                 temperature: float = 0.7,
                 do_sample: bool = True):
        """
        Initialize text generator
        
        Args:
            model_name: Model name (defaults to Flan-T5-base)
            max_length: Maximum generation length
            min_length: Minimum generation length
            temperature: Sampling temperature
            do_sample: Whether to use sampling
        """
        # Default to Flan-T5-base for good quality/speed balance
        self.model_name = model_name or os.getenv('SUMMARIZATION_MODEL', 'google/flan-t5-base')
        self.max_length = max_length
        self.min_length = min_length
        self.temperature = temperature
        self.do_sample = do_sample
        
        # Model components
        self.pipeline = None
        self.tokenizer = None
        self.model = None
        
        # Prompt templates
        self.templates = PromptTemplates()
        
        logger.info(f"Initialized TextGenerator with model: {self.model_name}")
    
    def load_model(self):
        """Load the text generation model"""
        if self.pipeline is not None:
            return
        
        try:
            logger.info(f"Loading model: {self.model_name}")
            
            # Load tokenizer and model
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name)
            
            # Create pipeline
            self.pipeline = pipeline(
                "text2text-generation",
                model=self.model,
                tokenizer=self.tokenizer,
                max_length=self.max_length,
                min_length=self.min_length,
                temperature=self.temperature,
                do_sample=self.do_sample,
                device=-1  # Use CPU (set to 0 for GPU if available)
            )
            
            logger.info("Model loaded successfully")
            
        except Exception as e:
            logger.error(f"Failed to load model {self.model_name}: {e}")
            raise
    
    def generate_text(self, prompt: str, max_length: Optional[int] = None) -> str:
        """
        Generate text from prompt
        
        Args:
            prompt: Input prompt
            max_length: Optional override for max length
            
        Returns:
            Generated text
        """
        if self.pipeline is None:
            self.load_model()
        
        try:
            # Use custom max_length if provided
            generation_kwargs = {}
            if max_length:
                generation_kwargs['max_length'] = max_length
            
            # Generate
            result = self.pipeline(prompt, **generation_kwargs)
            
            if isinstance(result, list) and len(result) > 0:
                generated_text = result[0]['generated_text']
            else:
                generated_text = str(result)
            
            # Clean up the generated text
            generated_text = self._clean_generated_text(generated_text)
            
            return generated_text
            
        except Exception as e:
            logger.error(f"Text generation failed: {e}")
            return f"[Generation failed: {str(e)}]"
    
    def _clean_generated_text(self, text: str) -> str:
        """Clean and format generated text"""
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text.strip())
        
        # Remove common artifacts
        text = re.sub(r'^(Summary:|TLDR:|Generated:|Output:)\s*', '', text, flags=re.IGNORECASE)
        
        return text.strip()
    
    def generate_section_summary(self, section_heading: str, content: str) -> str:
        """
        Generate summary for a single section
        
        Args:
            section_heading: Section heading
            content: Section content
            
        Returns:
            Section summary
        """
        # Truncate content if too long
        max_content_length = 2000  # Adjust based on model context length
        if len(content) > max_content_length:
            content = content[:max_content_length] + "..."
        
        prompt = self.templates.SECTION_SUMMARY_TEMPLATE.format(
            section_heading=section_heading,
            content=content
        )
        
        return self.generate_text(prompt, max_length=200)
    
    def generate_tldr(self, title: str, content: str) -> str:
        """
        Generate TLDR summary
        
        Args:
            title: Paper title
            content: Paper content (truncated)
            
        Returns:
            TLDR summary
        """
        # Truncate content for TLDR
        max_content_length = 1500
        if len(content) > max_content_length:
            content = content[:max_content_length] + "..."
        
        prompt = self.templates.TLDR_TEMPLATE.format(
            title=title,
            content=content
        )
        
        return self.generate_text(prompt, max_length=100)
    
    def extract_structured_info(self, content: str) -> Dict[str, List[str]]:
        """
        Extract structured information (contributions, methods, results, limitations)
        
        Args:
            content: Paper content
            
        Returns:
            Dictionary with extracted information
        """
        # Truncate content
        max_content_length = 3000
        if len(content) > max_content_length:
            content = content[:max_content_length] + "..."
        
        prompt = self.templates.EXTRACTION_TEMPLATE.format(content=content)
        
        generated = self.generate_text(prompt, max_length=400)
        
        # Parse the generated text to extract structured info
        return self._parse_structured_extraction(generated)
    
    def _parse_structured_extraction(self, text: str) -> Dict[str, List[str]]:
        """Parse structured extraction output"""
        result = {
            'contributions': [],
            'methods': [],
            'results': [],
            'limitations': []
        }
        
        # Simple parsing - look for sections and bullet points
        sections = {
            'contributions': r'(?:KEY CONTRIBUTIONS|CONTRIBUTIONS)[:\s]*(.*?)(?=(?:METHODS|RESULTS|LIMITATIONS|$))',
            'methods': r'(?:METHODS|APPROACHES)[:\s]*(.*?)(?=(?:RESULTS|LIMITATIONS|CONTRIBUTIONS|$))',
            'results': r'(?:RESULTS|FINDINGS)[:\s]*(.*?)(?=(?:LIMITATIONS|CONTRIBUTIONS|METHODS|$))',
            'limitations': r'(?:LIMITATIONS)[:\s]*(.*?)(?=(?:CONTRIBUTIONS|METHODS|RESULTS|$))'
        }
        
        for key, pattern in sections.items():
            match = re.search(pattern, text, re.IGNORECASE | re.DOTALL)
            if match:
                section_text = match.group(1).strip()
                # Extract bullet points or numbered items
                items = re.findall(r'[-•*]\s*([^\n]+)', section_text)
                if not items:
                    # Try numbered items
                    items = re.findall(r'\d+\.\s*([^\n]+)', section_text)
                if not items and section_text:
                    # Fallback: split by sentences
                    items = [s.strip() for s in section_text.split('.') if s.strip()]
                
                result[key] = items[:4]  # Limit to 4 items per category
        
        return result

class ResearchSummarizer:
    """
    Research paper summarizer using retrieval and generation
    """
    
    def __init__(self, 
                 retriever: DocumentRetriever,
                 generator: TextGenerator,
                 faiss_index: FAISSIndex):
        """
        Initialize research summarizer
        
        Args:
            retriever: Document retriever for context
            generator: Text generator for summaries
            faiss_index: FAISS index for metadata lookup
        """
        self.retriever = retriever
        self.generator = generator
        self.faiss_index = faiss_index
    
    def generate_summary(self, paper_id: str, summary_type: str = "global") -> Dict[str, Any]:
        """
        Generate comprehensive summary for a research paper
        
        Args:
            paper_id: ID of paper to summarize
            summary_type: Type of summary ("global", "section", "custom")
            
        Returns:
            Dictionary with structured summary
        """
        try:
            # Get paper metadata
            paper_info = self._get_paper_info(paper_id)
            if not paper_info:
                raise ValueError(f"Paper {paper_id} not found")
            
            if summary_type == "section":
                return self._generate_section_summaries(paper_id, paper_info)
            elif summary_type == "global":
                return self._generate_global_summary(paper_id, paper_info)
            else:
                raise ValueError(f"Unsupported summary type: {summary_type}")
                
        except Exception as e:
            logger.error(f"Summary generation failed for {paper_id}: {e}")
            raise
    
    def _get_paper_info(self, paper_id: str) -> Optional[Dict[str, Any]]:
        """Get paper information from database"""
        try:
            cursor = self.faiss_index.conn.execute(
                'SELECT title, authors, metadata FROM papers WHERE paper_id = ?',
                (paper_id,)
            )
            row = cursor.fetchone()
            
            if row:
                return {
                    'title': row['title'] or 'Untitled Paper',
                    'authors': json.loads(row['authors']) if row['authors'] else [],
                    'metadata': json.loads(row['metadata']) if row['metadata'] else {}
                }
            return None
            
        except Exception as e:
            logger.error(f"Failed to get paper info for {paper_id}: {e}")
            return None
    
    def _generate_section_summaries(self, paper_id: str, paper_info: Dict) -> Dict[str, Any]:
        """Generate per-section summaries"""
        
        # Get all chunks for this paper
        cursor = self.faiss_index.conn.execute(
            'SELECT section_id, heading, text, page_start, page_end FROM chunks WHERE paper_id = ? ORDER BY page_start, section_id',
            (paper_id,)
        )
        
        sections = {}
        for row in cursor.fetchall():
            section_id = row['section_id']
            if section_id not in sections:
                sections[section_id] = {
                    'heading': row['heading'],
                    'content': '',
                    'page_start': row['page_start'],
                    'page_end': row['page_end']
                }
            sections[section_id]['content'] += row['text'] + '\n\n'
            sections[section_id]['page_end'] = max(sections[section_id]['page_end'], row['page_end'])
        
        # Generate summaries for each section
        section_summaries = {}
        for section_id, section_data in sections.items():
            summary = self.generator.generate_section_summary(
                section_data['heading'],
                section_data['content']
            )
            section_summaries[section_id] = {
                'heading': section_data['heading'],
                'summary': summary,
                'pages': f"{section_data['page_start']}-{section_data['page_end']}" if section_data['page_start'] != section_data['page_end'] else str(section_data['page_start'])
            }
        
        return {
            'paper_id': paper_id,
            'title': paper_info['title'],
            'summary_type': 'section',
            'section_summaries': section_summaries,
            'total_sections': len(section_summaries)
        }
    
    def _generate_global_summary(self, paper_id: str, paper_info: Dict) -> Dict[str, Any]:
        """Generate global summary using retrieval-based approach"""
        
        # Step 1: Get diverse content using different queries
        retrieval_queries = [
            "main contributions key findings",
            "methodology methods approach",
            "results findings outcomes",
            "limitations future work",
            paper_info['title']  # Use title as query
        ]
        
        # Retrieve relevant chunks
        all_retrieved = []
        seen_chunks = set()
        
        for query in retrieval_queries:
            results = self.retriever.retrieve(query, k=5)
            for result in results:
                if result['chunk_id'] not in seen_chunks and result['paper_id'] == paper_id:
                    all_retrieved.append(result)
                    seen_chunks.add(result['chunk_id'])
        
        if not all_retrieved:
            raise ValueError(f"No content found for paper {paper_id}")
        
        # Step 2: Get top-3 source snippets
        top_sources = sorted(all_retrieved, key=lambda x: x['score'], reverse=True)[:3]
        source_snippets = []
        
        for source in top_sources:
            snippet = SourceSnippet(
                text=source['text'][:200] + "..." if len(source['text']) > 200 else source['text'],
                paper_id=source['paper_id'],
                section=source['heading'],
                page_start=source['page_start'],
                page_end=source['page_end'],
                pages=source['pages'],
                score=source['score']
            )
            source_snippets.append(snippet)
        
        # Step 3: Combine content for generation
        combined_content = '\n\n'.join([r['text'] for r in all_retrieved[:8]])  # Use top 8 chunks
        
        # Step 4: Generate TLDR
        tldr = self.generator.generate_tldr(paper_info['title'], combined_content)
        
        # Step 5: Extract structured information
        structured_info = self.generator.extract_structured_info(combined_content)
        
        # Step 6: Generate comprehensive summary
        section_summaries_text = '\n'.join([
            f"- {result['heading']}: {result['text'][:150]}..."
            for result in all_retrieved[:5]
        ])
        
        global_prompt = self.generator.templates.GLOBAL_SUMMARY_TEMPLATE.format(
            title=paper_info['title'],
            section_summaries=section_summaries_text
        )
        
        global_summary_raw = self.generator.generate_text(global_prompt, max_length=300)
        
        # Parse the global summary
        short_summary = self._extract_short_summary(global_summary_raw)
        
        # Create final summary output
        summary_output = SummaryOutput(
            paper_id=paper_id,
            title=paper_info['title'],
            tldr=tldr,
            short_summary=short_summary,
            contributions=structured_info.get('contributions', []),
            methods=structured_info.get('methods', []),
            results=structured_info.get('results', []),
            limitations=structured_info.get('limitations', []),
            sources=source_snippets,
            metadata={
                'authors': paper_info.get('authors', []),
                'total_chunks_used': len(all_retrieved),
                'generation_model': self.generator.model_name,
                'retrieval_queries': retrieval_queries
            }
        )
        
        return asdict(summary_output)
    
    def _extract_short_summary(self, generated_text: str) -> str:
        """Extract short summary from generated text"""
        # Look for "SHORT SUMMARY" section
        match = re.search(r'SHORT SUMMARY[:\s]*(.*?)(?=KEY CONTRIBUTIONS|METHODS|RESULTS|$)', 
                         generated_text, re.IGNORECASE | re.DOTALL)
        
        if match:
            summary = match.group(1).strip()
            # Clean up formatting
            summary = re.sub(r'\n+', ' ', summary)
            summary = re.sub(r'\s+', ' ', summary)
            return summary
        
        # Fallback: use first few sentences of generated text
        sentences = generated_text.split('.')[:3]
        return '. '.join(sentences).strip() + '.'
    
    def generate_custom_summary(self, 
                               paper_id: str, 
                               focus_areas: List[str],
                               max_chunks: int = 10) -> Dict[str, Any]:
        """
        Generate custom summary focused on specific areas
        
        Args:
            paper_id: Paper ID
            focus_areas: List of focus areas/topics
            max_chunks: Maximum chunks to retrieve
            
        Returns:
            Custom summary dictionary
        """
        paper_info = self._get_paper_info(paper_id)
        if not paper_info:
            raise ValueError(f"Paper {paper_id} not found")
        
        # Retrieve content focused on specified areas
        all_retrieved = []
        seen_chunks = set()
        
        for focus_area in focus_areas:
            results = self.retriever.retrieve(focus_area, k=max_chunks // len(focus_areas))
            for result in results:
                if result['chunk_id'] not in seen_chunks and result['paper_id'] == paper_id:
                    all_retrieved.append(result)
                    seen_chunks.add(result['chunk_id'])
        
        if not all_retrieved:
            return {'error': f'No content found for focus areas: {focus_areas}'}
        
        # Generate focused summary
        combined_content = '\n\n'.join([r['text'] for r in all_retrieved])
        
        custom_prompt = f"""
        Summarize the following research paper content focusing specifically on: {', '.join(focus_areas)}
        
        Paper Title: {paper_info['title']}
        Content: {combined_content[:2000]}
        
        Provide a focused summary addressing the specified areas:
        """
        
        focused_summary = self.generator.generate_text(custom_prompt, max_length=250)
        
        # Get top sources
        top_sources = sorted(all_retrieved, key=lambda x: x['score'], reverse=True)[:3]
        source_snippets = [
            SourceSnippet(
                text=s['text'][:200] + "..." if len(s['text']) > 200 else s['text'],
                paper_id=s['paper_id'],
                section=s['heading'],
                page_start=s['page_start'],
                page_end=s['page_end'],
                pages=s['pages'],
                score=s['score']
            ) for s in top_sources
        ]
        
        return {
            'paper_id': paper_id,
            'title': paper_info['title'],
            'summary_type': 'custom',
            'focus_areas': focus_areas,
            'focused_summary': focused_summary,
            'sources': [asdict(s) for s in source_snippets],
            'chunks_used': len(all_retrieved)
        }
