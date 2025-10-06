"""
PDF Parser for AI Research Summarizer
Extracts text, detects sections, and maintains source attribution
"""

import fitz  # PyMuPDF
import re
import uuid
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, asdict
import logging

logger = logging.getLogger(__name__)

@dataclass
class Heading:
    """Represents a detected heading in the document"""
    heading: str
    start_offset: int
    page_num: int
    font_size: float = 0.0
    is_bold: bool = False
    confidence: float = 0.0

@dataclass
class Page:
    """Represents a page in the document"""
    page_num: int
    text: str
    headings: List[Heading]
    char_count: int = 0

@dataclass
class Section:
    """Represents a logical section of the document"""
    section_id: str
    heading: str
    page: int
    text: str
    start_offset: int = 0
    end_offset: int = 0
    confidence: float = 0.0

@dataclass
class ParsedDocument:
    """Complete parsed document structure"""
    paper_id: str
    title: str
    authors: List[str]
    pages: List[Page]
    sections: List[Section]
    raw_text: str
    metadata: Dict[str, Any]

class PDFParser:
    """
    PDF Parser using PyMuPDF for text extraction and section detection
    """
    
    # Common academic paper section patterns
    SECTION_PATTERNS = [
        # Numbered sections (1. Introduction, 2.1 Methods, etc.)
        r'^\s*(\d+\.?\d*\.?\d*)\s+([A-Z][A-Za-z\s]+)(?:\n|$)',
        # Common section headers
        r'^\s*(Abstract|Introduction|Background|Related Work|Methodology|Methods|Results|Discussion|Conclusion|References|Acknowledgments|Appendix)\s*$',
        # Capitalized headers
        r'^\s*([A-Z][A-Z\s]{2,})\s*$',
        # Roman numerals
        r'^\s*([IVX]+\.?\s+[A-Z][A-Za-z\s]+)(?:\n|$)'
    ]
    
    # Fallback patterns for less structured documents
    FALLBACK_PATTERNS = [
        r'^([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*):?\s*$',  # Title case headers
        r'^(\d+\.\s*[A-Z][a-z\s]+)$'  # Simple numbered headers
    ]
    
    def __init__(self, min_section_length: int = 100, page_fallback_size: int = 2):
        """
        Initialize PDF Parser
        
        Args:
            min_section_length: Minimum characters for a valid section
            page_fallback_size: Pages per section when no headings found
        """
        self.min_section_length = min_section_length
        self.page_fallback_size = page_fallback_size
        
    def parse(self, pdf_path: str) -> ParsedDocument:
        """
        Parse a PDF file and extract structured content
        
        Args:
            pdf_path: Path to the PDF file
            
        Returns:
            ParsedDocument with extracted content and metadata
        """
        try:
            doc = fitz.open(pdf_path)
            
            # Extract basic metadata
            metadata = self._extract_metadata(doc)
            
            # Extract text and detect headings per page
            pages = self._extract_pages_with_headings(doc)
            
            # Build raw text
            raw_text = "\n\n".join([page.text for page in pages])
            
            # Detect sections using headings
            sections = self._detect_sections(pages, raw_text)
            
            # Generate paper ID
            paper_id = str(uuid.uuid4())
            
            # Extract title and authors from metadata or first page
            title, authors = self._extract_title_authors(doc, pages, metadata)
            
            doc.close()
            
            return ParsedDocument(
                paper_id=paper_id,
                title=title,
                authors=authors,
                pages=pages,
                sections=sections,
                raw_text=raw_text,
                metadata=metadata
            )
            
        except Exception as e:
            logger.error(f"Error parsing PDF {pdf_path}: {str(e)}")
            raise
    
    def _extract_metadata(self, doc: fitz.Document) -> Dict[str, Any]:
        """Extract PDF metadata"""
        metadata = doc.metadata
        return {
            'title': metadata.get('title', ''),
            'author': metadata.get('author', ''),
            'subject': metadata.get('subject', ''),
            'creator': metadata.get('creator', ''),
            'producer': metadata.get('producer', ''),
            'creation_date': metadata.get('creationDate', ''),
            'modification_date': metadata.get('modDate', ''),
            'page_count': doc.page_count,
            'encrypted': doc.needs_pass
        }
    
    def _extract_pages_with_headings(self, doc: fitz.Document) -> List[Page]:
        """Extract text from each page and detect headings"""
        pages = []
        
        for page_num in range(doc.page_count):
            page = doc[page_num]
            
            # Extract text blocks with formatting information
            blocks = page.get_text("dict")
            
            # Process text and detect headings
            page_text, headings = self._process_page_blocks(blocks, page_num + 1)
            
            pages.append(Page(
                page_num=page_num + 1,
                text=page_text,
                headings=headings,
                char_count=len(page_text)
            ))
        
        return pages
    
    def _process_page_blocks(self, blocks: Dict, page_num: int) -> Tuple[str, List[Heading]]:
        """Process text blocks and detect headings based on formatting"""
        text_parts = []
        headings = []
        current_offset = 0
        
        for block in blocks.get("blocks", []):
            if block.get("type") == 0:  # Text block
                block_text = ""
                
                for line in block.get("lines", []):
                    line_text = ""
                    line_fonts = []
                    
                    for span in line.get("spans", []):
                        span_text = span.get("text", "")
                        line_text += span_text
                        
                        # Collect font information
                        line_fonts.append({
                            'text': span_text,
                            'font': span.get("font", ""),
                            'size': span.get("size", 0),
                            'flags': span.get("flags", 0),  # Bold, italic flags
                            'color': span.get("color", 0)
                        })
                    
                    if line_text.strip():
                        # Check if this line is a heading
                        heading = self._detect_heading_in_line(
                            line_text.strip(), 
                            line_fonts, 
                            current_offset, 
                            page_num
                        )
                        
                        if heading:
                            headings.append(heading)
                        
                        block_text += line_text + "\n"
                
                text_parts.append(block_text)
                current_offset += len(block_text)
        
        page_text = "\n".join(text_parts)
        
        # Additional regex-based heading detection
        regex_headings = self._detect_regex_headings(page_text, page_num)
        headings.extend(regex_headings)
        
        # Remove duplicates and sort by offset
        headings = self._deduplicate_headings(headings)
        
        return page_text, headings
    
    def _detect_heading_in_line(self, line_text: str, fonts: List[Dict], 
                               offset: int, page_num: int) -> Optional[Heading]:
        """Detect if a line is a heading based on formatting"""
        if not line_text or len(line_text) > 200:  # Too long to be a heading
            return None
        
        # Calculate average font size and check for bold
        if not fonts:
            return None
        
        avg_font_size = sum(f.get('size', 0) for f in fonts) / len(fonts)
        has_bold = any(f.get('flags', 0) & 2**4 for f in fonts)  # Bold flag
        
        # Heuristics for heading detection
        confidence = 0.0
        
        # Font size heuristic (larger fonts are likely headings)
        if avg_font_size > 12:
            confidence += 0.3
        if avg_font_size > 14:
            confidence += 0.2
        
        # Bold text heuristic
        if has_bold:
            confidence += 0.3
        
        # Pattern matching heuristic
        if self._matches_heading_pattern(line_text):
            confidence += 0.4
        
        # Position heuristic (lines at start of blocks more likely to be headings)
        if line_text.strip() == line_text:  # No leading whitespace
            confidence += 0.1
        
        # Length heuristic (shorter lines more likely to be headings)
        if len(line_text) < 50:
            confidence += 0.1
        
        if confidence > 0.5:  # Threshold for heading detection
            return Heading(
                heading=line_text,
                start_offset=offset,
                page_num=page_num,
                font_size=avg_font_size,
                is_bold=has_bold,
                confidence=confidence
            )
        
        return None
    
    def _matches_heading_pattern(self, text: str) -> bool:
        """Check if text matches common heading patterns"""
        for pattern in self.SECTION_PATTERNS + self.FALLBACK_PATTERNS:
            if re.match(pattern, text, re.IGNORECASE | re.MULTILINE):
                return True
        return False
    
    def _detect_regex_headings(self, text: str, page_num: int) -> List[Heading]:
        """Detect headings using regex patterns"""
        headings = []
        
        for pattern in self.SECTION_PATTERNS:
            matches = re.finditer(pattern, text, re.IGNORECASE | re.MULTILINE)
            for match in matches:
                heading_text = match.group().strip()
                if len(heading_text) > 1 and len(heading_text) < 100:
                    headings.append(Heading(
                        heading=heading_text,
                        start_offset=match.start(),
                        page_num=page_num,
                        confidence=0.7  # High confidence for regex matches
                    ))
        
        return headings
    
    def _deduplicate_headings(self, headings: List[Heading]) -> List[Heading]:
        """Remove duplicate headings and sort by offset"""
        # Remove duplicates based on similar text and position
        unique_headings = []
        seen_texts = set()
        
        for heading in sorted(headings, key=lambda h: h.start_offset):
            normalized_text = re.sub(r'\s+', ' ', heading.heading.lower().strip())
            
            if normalized_text not in seen_texts and len(normalized_text) > 2:
                seen_texts.add(normalized_text)
                unique_headings.append(heading)
        
        return unique_headings
    
    def _detect_sections(self, pages: List[Page], raw_text: str) -> List[Section]:
        """Detect document sections based on headings"""
        # Collect all headings from all pages
        all_headings = []
        for page in pages:
            all_headings.extend(page.headings)
        
        # Sort headings by page and offset
        all_headings.sort(key=lambda h: (h.page_num, h.start_offset))
        
        if not all_headings:
            # Fallback: create page-based sections
            return self._create_page_based_sections(pages)
        
        sections = []
        
        # Create sections based on headings
        for i, heading in enumerate(all_headings):
            section_id = f"sec-{i+1}"
            
            # Determine section text boundaries
            start_page = heading.page_num
            
            # Find next heading to determine section end
            if i + 1 < len(all_headings):
                next_heading = all_headings[i + 1]
                end_page = next_heading.page_num
                
                # Extract text from start_page to end_page
                section_text = self._extract_section_text(
                    pages, start_page, end_page, 
                    heading.start_offset, next_heading.start_offset
                )
            else:
                # Last section - goes to end of document
                section_text = self._extract_section_text(
                    pages, start_page, len(pages), 
                    heading.start_offset, -1
                )
            
            if len(section_text.strip()) >= self.min_section_length:
                sections.append(Section(
                    section_id=section_id,
                    heading=heading.heading,
                    page=heading.page_num,
                    text=section_text,
                    start_offset=heading.start_offset,
                    confidence=heading.confidence
                ))
        
        return sections if sections else self._create_page_based_sections(pages)
    
    def _extract_section_text(self, pages: List[Page], start_page: int, 
                             end_page: int, start_offset: int, end_offset: int) -> str:
        """Extract text for a section across multiple pages"""
        text_parts = []
        
        for page in pages:
            if page.page_num < start_page:
                continue
            if page.page_num > end_page:
                break
            
            page_text = page.text
            
            # Handle start page offset
            if page.page_num == start_page and start_offset > 0:
                # Find the actual position in this page's text
                lines = page_text.split('\n')
                current_offset = 0
                for line_idx, line in enumerate(lines):
                    if current_offset >= start_offset:
                        page_text = '\n'.join(lines[line_idx:])
                        break
                    current_offset += len(line) + 1
            
            # Handle end page offset
            if page.page_num == end_page and end_offset > 0:
                # Truncate at end offset (simplified)
                page_text = page_text[:end_offset]
            
            text_parts.append(page_text)
        
        return '\n\n'.join(text_parts)
    
    def _create_page_based_sections(self, pages: List[Page]) -> List[Section]:
        """Create sections based on page groupings when no headings found"""
        sections = []
        
        for i in range(0, len(pages), self.page_fallback_size):
            section_pages = pages[i:i + self.page_fallback_size]
            section_text = '\n\n'.join([page.text for page in section_pages])
            
            start_page = section_pages[0].page_num
            end_page = section_pages[-1].page_num
            
            if start_page == end_page:
                heading = f"Page {start_page}"
            else:
                heading = f"Pages {start_page}-{end_page}"
            
            sections.append(Section(
                section_id=f"page-sec-{i//self.page_fallback_size + 1}",
                heading=heading,
                page=start_page,
                text=section_text,
                confidence=0.3  # Lower confidence for page-based sections
            ))
        
        return sections
    
    def _extract_title_authors(self, doc: fitz.Document, pages: List[Page], 
                              metadata: Dict[str, Any]) -> Tuple[str, List[str]]:
        """Extract title and authors from document"""
        title = metadata.get('title', '')
        authors = []
        
        # Try to get author from metadata
        author_meta = metadata.get('author', '')
        if author_meta:
            # Simple author parsing - split by common separators
            authors = [a.strip() for a in re.split(r'[,;]|and', author_meta) if a.strip()]
        
        # If no title in metadata, try to extract from first page
        if not title and pages:
            first_page_text = pages[0].text
            lines = first_page_text.split('\n')
            
            # Heuristic: title is usually in the first few lines, longer than author names
            for line in lines[:10]:
                line = line.strip()
                if len(line) > 10 and len(line) < 200 and not re.match(r'^\d+', line):
                    title = line
                    break
        
        # Clean up title
        if title:
            title = re.sub(r'\s+', ' ', title.strip())
        else:
            title = "Untitled Document"
        
        return title, authors
    
    def to_dict(self, parsed_doc: ParsedDocument) -> Dict[str, Any]:
        """Convert ParsedDocument to dictionary format"""
        return {
            'paper_id': parsed_doc.paper_id,
            'title': parsed_doc.title,
            'authors': parsed_doc.authors,
            'pages': [
                {
                    'page_num': page.page_num,
                    'text': page.text,
                    'headings': [
                        {
                            'heading': h.heading,
                            'start_offset': h.start_offset
                        } for h in page.headings
                    ]
                } for page in parsed_doc.pages
            ],
            'sections': [
                {
                    'section_id': section.section_id,
                    'heading': section.heading,
                    'page': section.page,
                    'text': section.text
                } for section in parsed_doc.sections
            ],
            'raw_text': parsed_doc.raw_text
        }
