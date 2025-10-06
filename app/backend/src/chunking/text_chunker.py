"""
Section-aware Text Chunker for AI Research Summarizer
Splits documents into chunks while preserving section boundaries and context
"""

import re
import uuid
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, asdict
import logging

# Import from parsing module
from ..parsing.pdf_parser import ParsedDocument, Section, Page

logger = logging.getLogger(__name__)

@dataclass
class Chunk:
    """Represents a text chunk with metadata"""
    chunk_id: str
    section_id: str
    text: str
    heading_context: str
    page_start: int
    page_end: int
    char_start: int
    char_end: int
    token_count: int
    chunk_index: int  # Index within section
    overlap_with_previous: int = 0
    overlap_with_next: int = 0

@dataclass
class ChunkedDocument:
    """Document split into chunks with metadata"""
    paper_id: str
    title: str
    total_chunks: int
    chunks: List[Chunk]
    chunking_config: Dict[str, Any]

class TextChunker:
    """
    Section-aware text chunker that respects document structure
    """
    
    def __init__(self, 
                 target_chunk_size: int = 500,
                 overlap_size: int = 50,
                 min_chunk_size: int = 100,
                 max_chunk_size: int = 800,
                 preserve_sentences: bool = True,
                 include_heading_context: bool = True):
        """
        Initialize the text chunker
        
        Args:
            target_chunk_size: Target number of tokens per chunk
            overlap_size: Number of tokens to overlap between chunks
            min_chunk_size: Minimum chunk size (avoid very small chunks)
            max_chunk_size: Maximum chunk size (hard limit)
            preserve_sentences: Try to break at sentence boundaries
            include_heading_context: Prepend section heading to chunks
        """
        self.target_chunk_size = target_chunk_size
        self.overlap_size = overlap_size
        self.min_chunk_size = min_chunk_size
        self.max_chunk_size = max_chunk_size
        self.preserve_sentences = preserve_sentences
        self.include_heading_context = include_heading_context
        
        # Simple tokenization pattern (approximation)
        self.token_pattern = re.compile(r'\b\w+\b|[^\w\s]')
        
        # Sentence boundary pattern
        self.sentence_pattern = re.compile(r'[.!?]+\s+')
    
    def chunk_document(self, parsed_doc: ParsedDocument) -> ChunkedDocument:
        """
        Chunk a parsed document into sections-aware chunks
        
        Args:
            parsed_doc: ParsedDocument from PDF parser
            
        Returns:
            ChunkedDocument with chunks and metadata
        """
        all_chunks = []
        
        for section in parsed_doc.sections:
            section_chunks = self._chunk_section(section, parsed_doc.pages)
            all_chunks.extend(section_chunks)
        
        return ChunkedDocument(
            paper_id=parsed_doc.paper_id,
            title=parsed_doc.title,
            total_chunks=len(all_chunks),
            chunks=all_chunks,
            chunking_config={
                'target_chunk_size': self.target_chunk_size,
                'overlap_size': self.overlap_size,
                'min_chunk_size': self.min_chunk_size,
                'max_chunk_size': self.max_chunk_size,
                'preserve_sentences': self.preserve_sentences,
                'include_heading_context': self.include_heading_context
            }
        )
    
    def _chunk_section(self, section: Section, pages: List[Page]) -> List[Chunk]:
        """
        Chunk a single section into multiple chunks
        
        Args:
            section: Section to chunk
            pages: All pages for page range calculation
            
        Returns:
            List of chunks for this section
        """
        section_text = section.text.strip()
        if not section_text:
            return []
        
        # Calculate page range for this section
        page_start, page_end = self._calculate_page_range(section, pages)
        
        # Tokenize the section text
        tokens = self._tokenize(section_text)
        
        if len(tokens) <= self.target_chunk_size:
            # Section fits in one chunk
            chunk_text = self._prepare_chunk_text(section.heading, section_text)
            return [Chunk(
                chunk_id=str(uuid.uuid4()),
                section_id=section.section_id,
                text=chunk_text,
                heading_context=section.heading,
                page_start=page_start,
                page_end=page_end,
                char_start=0,
                char_end=len(section_text),
                token_count=len(tokens),
                chunk_index=0
            )]
        
        # Split section into multiple chunks
        return self._split_section_into_chunks(
            section, section_text, tokens, page_start, page_end
        )
    
    def _split_section_into_chunks(self, section: Section, text: str, 
                                  tokens: List[str], page_start: int, 
                                  page_end: int) -> List[Chunk]:
        """
        Split a section into multiple overlapping chunks
        """
        chunks = []
        chunk_index = 0
        
        # Convert tokens back to text with positions
        token_positions = self._get_token_positions(text, tokens)
        
        start_token_idx = 0
        prev_end_token_idx = 0
        
        while start_token_idx < len(tokens):
            # Calculate end token index for this chunk
            end_token_idx = min(start_token_idx + self.target_chunk_size, len(tokens))
            
            # Adjust for sentence boundaries if enabled
            if self.preserve_sentences and end_token_idx < len(tokens):
                end_token_idx = self._adjust_for_sentence_boundary(
                    text, token_positions, start_token_idx, end_token_idx
                )
            
            # Extract chunk text
            char_start = token_positions[start_token_idx]['start'] if start_token_idx < len(token_positions) else 0
            char_end = token_positions[end_token_idx - 1]['end'] if end_token_idx > 0 and end_token_idx <= len(token_positions) else len(text)
            
            chunk_text_raw = text[char_start:char_end].strip()
            chunk_text = self._prepare_chunk_text(section.heading, chunk_text_raw)
            
            # Calculate overlap with previous chunk
            overlap_with_previous = 0
            if chunk_index > 0:
                # Overlap is the number of tokens that appear in both chunks
                overlap_with_previous = max(0, prev_end_token_idx - start_token_idx)
            
            # Create chunk
            chunk = Chunk(
                chunk_id=str(uuid.uuid4()),
                section_id=section.section_id,
                text=chunk_text,
                heading_context=section.heading,
                page_start=page_start,
                page_end=page_end,
                char_start=char_start,
                char_end=char_end,
                token_count=end_token_idx - start_token_idx,
                chunk_index=chunk_index,
                overlap_with_previous=overlap_with_previous
            )
            
            chunks.append(chunk)
            
            # Store previous end for overlap calculation
            prev_end_token_idx = end_token_idx
            
            # Calculate next start position with overlap
            if end_token_idx >= len(tokens):
                break
            
            # Move start position, accounting for overlap
            next_start = end_token_idx - self.overlap_size
            start_token_idx = max(start_token_idx + 1, next_start)
            chunk_index += 1
        
        # Set overlap_with_next for all chunks except the last
        for i in range(len(chunks) - 1):
            chunks[i].overlap_with_next = chunks[i + 1].overlap_with_previous
        
        return chunks
    
    def _prepare_chunk_text(self, heading: str, text: str) -> str:
        """
        Prepare chunk text with optional heading context
        
        Args:
            heading: Section heading
            text: Raw chunk text
            
        Returns:
            Formatted chunk text with heading context if enabled
        """
        if not self.include_heading_context or not heading:
            return text
        
        # Clean heading (remove numbering if present)
        clean_heading = re.sub(r'^\d+\.?\s*', '', heading.strip())
        
        # Format with heading context
        return f"[{clean_heading}]\n\n{text}"
    
    def _tokenize(self, text: str) -> List[str]:
        """
        Simple tokenization (approximation for chunk size calculation)
        
        Args:
            text: Text to tokenize
            
        Returns:
            List of tokens
        """
        return self.token_pattern.findall(text)
    
    def _get_token_positions(self, text: str, tokens: List[str]) -> List[Dict[str, int]]:
        """
        Get character positions for each token in the text
        
        Args:
            text: Original text
            tokens: List of tokens
            
        Returns:
            List of dictionaries with start/end positions for each token
        """
        positions = []
        current_pos = 0
        
        for token in tokens:
            # Find token in text starting from current position
            token_start = text.find(token, current_pos)
            if token_start == -1:
                # Token not found, approximate position
                token_start = current_pos
                token_end = current_pos + len(token)
            else:
                token_end = token_start + len(token)
            
            positions.append({
                'start': token_start,
                'end': token_end,
                'token': token
            })
            
            current_pos = token_end
        
        return positions
    
    def _adjust_for_sentence_boundary(self, text: str, token_positions: List[Dict], 
                                    start_idx: int, end_idx: int) -> int:
        """
        Adjust chunk end to align with sentence boundaries
        
        Args:
            text: Original text
            token_positions: Token position information
            start_idx: Start token index
            end_idx: Proposed end token index
            
        Returns:
            Adjusted end token index
        """
        if end_idx >= len(token_positions):
            return end_idx
        
        # Look for sentence boundaries within a reasonable range
        search_start = max(start_idx + self.min_chunk_size, end_idx - 50)
        search_end = min(len(token_positions), end_idx + 50)
        
        # Find sentence boundaries in the search range
        for i in range(end_idx - 1, search_start - 1, -1):
            if i < len(token_positions):
                token_end_pos = token_positions[i]['end']
                # Check if there's a sentence boundary after this token
                remaining_text = text[token_end_pos:token_end_pos + 10]
                if self.sentence_pattern.match(remaining_text):
                    return i + 1
        
        # If no good sentence boundary found, return original end
        return end_idx
    
    def _calculate_page_range(self, section: Section, pages: List[Page]) -> Tuple[int, int]:
        """
        Calculate the page range for a section
        
        Args:
            section: Section to analyze
            pages: All document pages
            
        Returns:
            Tuple of (start_page, end_page)
        """
        # Simple implementation - use section's page as both start and end
        # In a more sophisticated implementation, we could analyze the text
        # distribution across pages
        
        section_page = section.page
        
        # Try to determine if section spans multiple pages
        # by looking at section text length and page content
        estimated_end_page = section_page
        
        if len(section.text) > 2000:  # Heuristic for multi-page sections
            # Look ahead to see if section continues on next pages
            for page in pages:
                if page.page_num > section_page:
                    # Check if this page might contain continuation of the section
                    # (simplified heuristic)
                    if len(page.text) > 500:
                        estimated_end_page = page.page_num
                    else:
                        break
        
        return section_page, estimated_end_page
    
    def get_chunk_statistics(self, chunked_doc: ChunkedDocument) -> Dict[str, Any]:
        """
        Get statistics about the chunked document
        
        Args:
            chunked_doc: Chunked document
            
        Returns:
            Dictionary with chunking statistics
        """
        if not chunked_doc.chunks:
            return {
                'total_chunks': 0,
                'avg_chunk_size': 0,
                'min_chunk_size': 0,
                'max_chunk_size': 0,
                'total_tokens': 0,
                'sections_chunked': 0
            }
        
        token_counts = [chunk.token_count for chunk in chunked_doc.chunks]
        section_ids = set(chunk.section_id for chunk in chunked_doc.chunks)
        
        return {
            'total_chunks': len(chunked_doc.chunks),
            'avg_chunk_size': sum(token_counts) / len(token_counts),
            'min_chunk_size': min(token_counts),
            'max_chunk_size': max(token_counts),
            'total_tokens': sum(token_counts),
            'sections_chunked': len(section_ids),
            'chunks_per_section': len(chunked_doc.chunks) / len(section_ids) if section_ids else 0,
            'config': chunked_doc.chunking_config
        }
    
    def to_dict(self, chunked_doc: ChunkedDocument) -> Dict[str, Any]:
        """
        Convert ChunkedDocument to dictionary format
        
        Args:
            chunked_doc: ChunkedDocument to convert
            
        Returns:
            Dictionary representation
        """
        return {
            'paper_id': chunked_doc.paper_id,
            'title': chunked_doc.title,
            'total_chunks': chunked_doc.total_chunks,
            'chunks': [
                {
                    'chunk_id': chunk.chunk_id,
                    'section_id': chunk.section_id,
                    'text': chunk.text,
                    'heading_context': chunk.heading_context,
                    'page_start': chunk.page_start,
                    'page_end': chunk.page_end,
                    'char_start': chunk.char_start,
                    'char_end': chunk.char_end,
                    'token_count': chunk.token_count,
                    'chunk_index': chunk.chunk_index,
                    'overlap_with_previous': chunk.overlap_with_previous,
                    'overlap_with_next': chunk.overlap_with_next
                } for chunk in chunked_doc.chunks
            ],
            'chunking_config': chunked_doc.chunking_config,
            'statistics': self.get_chunk_statistics(chunked_doc)
        }
    
    def chunk_text_only(self, text: str, heading: str = "") -> List[Chunk]:
        """
        Chunk raw text without section structure (utility method)
        
        Args:
            text: Raw text to chunk
            heading: Optional heading for context
            
        Returns:
            List of chunks
        """
        if not text.strip():
            return []
        
        tokens = self._tokenize(text)
        
        if len(tokens) <= self.target_chunk_size:
            chunk_text = self._prepare_chunk_text(heading, text)
            return [Chunk(
                chunk_id=str(uuid.uuid4()),
                section_id="raw-text",
                text=chunk_text,
                heading_context=heading,
                page_start=1,
                page_end=1,
                char_start=0,
                char_end=len(text),
                token_count=len(tokens),
                chunk_index=0
            )]
        
        # Split into multiple chunks
        chunks = []
        token_positions = self._get_token_positions(text, tokens)
        
        start_token_idx = 0
        chunk_index = 0
        prev_end_token_idx = 0
        
        while start_token_idx < len(tokens):
            end_token_idx = min(start_token_idx + self.target_chunk_size, len(tokens))
            
            if self.preserve_sentences and end_token_idx < len(tokens):
                end_token_idx = self._adjust_for_sentence_boundary(
                    text, token_positions, start_token_idx, end_token_idx
                )
            
            char_start = token_positions[start_token_idx]['start'] if start_token_idx < len(token_positions) else 0
            char_end = token_positions[end_token_idx - 1]['end'] if end_token_idx > 0 and end_token_idx <= len(token_positions) else len(text)
            
            chunk_text_raw = text[char_start:char_end].strip()
            chunk_text = self._prepare_chunk_text(heading, chunk_text_raw)
            
            # Calculate overlap
            overlap_with_previous = 0
            if chunk_index > 0:
                overlap_with_previous = max(0, prev_end_token_idx - start_token_idx)
            
            chunk = Chunk(
                chunk_id=str(uuid.uuid4()),
                section_id="raw-text",
                text=chunk_text,
                heading_context=heading,
                page_start=1,
                page_end=1,
                char_start=char_start,
                char_end=char_end,
                token_count=end_token_idx - start_token_idx,
                chunk_index=chunk_index,
                overlap_with_previous=overlap_with_previous
            )
            
            chunks.append(chunk)
            
            # Store previous end for overlap calculation
            prev_end_token_idx = end_token_idx
            
            if end_token_idx >= len(tokens):
                break
            
            next_start = end_token_idx - self.overlap_size
            start_token_idx = max(start_token_idx + 1, next_start)
            chunk_index += 1
        
        # Set overlap_with_next for all chunks except the last
        for i in range(len(chunks) - 1):
            chunks[i].overlap_with_next = chunks[i + 1].overlap_with_previous
        
        return chunks
