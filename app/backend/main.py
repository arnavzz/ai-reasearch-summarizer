"""
AI Research Summarizer - Main FastAPI Application
"""

from fastapi import FastAPI, HTTPException, UploadFile, File, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import List, Optional, Dict, Any
import os
import logging
from datetime import datetime

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="AI Research Summarizer",
    description="RAG pipeline for PDF research paper summarization",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Pydantic models
class UploadResponse(BaseModel):
    paper_id: str
    filename: str
    size: int
    upload_time: datetime
    status: str

class ParseRequest(BaseModel):
    file_id: str
    extract_sections: bool = True

class ParseResponse(BaseModel):
    file_id: str
    sections: List[Dict[str, Any]]
    total_chunks: int
    status: str

class IndexRequest(BaseModel):
    file_ids: Optional[List[str]] = None
    rebuild: bool = False

class IndexResponse(BaseModel):
    indexed_files: int
    total_chunks: int
    index_size: int
    status: str

class SummarizeRequest(BaseModel):
    file_id: str
    summary_type: str = "global"  # "global", "section", "custom"
    sections: Optional[List[str]] = None
    max_length: int = 500

class SummarizeResponse(BaseModel):
    file_id: str
    summary: str
    sources: List[Dict[str, Any]]
    summary_type: str
    generated_at: datetime

class SearchRequest(BaseModel):
    query: str
    file_ids: Optional[List[str]] = None
    top_k: int = 5

class SearchResponse(BaseModel):
    query: str
    results: List[Dict[str, Any]]
    total_results: int

class ChunkRequest(BaseModel):
    file_id: str
    chunk_size: Optional[int] = 500
    overlap_size: Optional[int] = 50
    preserve_sentences: Optional[bool] = True
    include_heading_context: Optional[bool] = True

class ChunkResponse(BaseModel):
    file_id: str
    total_chunks: int
    chunks: List[Dict[str, Any]]
    statistics: Dict[str, Any]
    status: str

class SystemStatus(BaseModel):
    status: str
    version: str
    uptime: str
    indexed_files: int
    total_chunks: int
    available_models: List[str]

# Import services
from src.parsing import PDFParser
from src.chunking import TextChunker
from src.index import FAISSIndex
from src.retrieval import DocumentRetriever, HybridRetriever
from src.generator import TextGenerator, ResearchSummarizer

# Global variables for services (will be initialized properly)
upload_service = None
parsing_service = None
indexing_service = None
summarization_service = None
search_service = None
pdf_parser = None
text_chunker = None
faiss_index = None
document_retriever = None
text_generator = None
research_summarizer = None

@app.on_event("startup")
async def startup_event():
    """Initialize services on startup"""
    logger.info("Starting AI Research Summarizer...")
    
    # Create necessary directories
    os.makedirs("uploads", exist_ok=True)
    os.makedirs("data", exist_ok=True)
    os.makedirs("models", exist_ok=True)
    os.makedirs("logs", exist_ok=True)
    
    # Initialize services
    global upload_service, parsing_service, indexing_service, summarization_service, search_service, pdf_parser, text_chunker, faiss_index, document_retriever, text_generator, research_summarizer
    
    # Initialize PDF parser
    pdf_parser = PDFParser()
    
    # Initialize text chunker
    text_chunker = TextChunker(
        target_chunk_size=500,
        overlap_size=50,
        preserve_sentences=True,
        include_heading_context=True
    )
    
    # Initialize FAISS index
    faiss_index = FAISSIndex(
        index_path="./data/faiss_index",
        embedding_model="sentence-transformers/all-MiniLM-L6-v2",
        index_type="flat"  # Use flat for MVP, can switch to hnsw for larger datasets
    )
    
    # Initialize document retriever with hybrid capabilities
    document_retriever = DocumentRetriever(
        faiss_index=faiss_index,
        bm25_index_dir="./data/bm25_index",
        enable_bm25=True,
        enable_reranker=False,  # Disable reranker by default for performance
        dense_weight=0.7,
        sparse_weight=0.3
    )
    
    # Initialize text generator
    text_generator = TextGenerator(
        model_name=os.getenv('SUMMARIZATION_MODEL', 'google/flan-t5-base'),
        max_length=512,
        temperature=0.7
    )
    
    # Initialize research summarizer
    research_summarizer = ResearchSummarizer(
        retriever=document_retriever,
        generator=text_generator,
        faiss_index=faiss_index
    )
    
    logger.info("Services initialized successfully")

@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup on shutdown"""
    logger.info("Shutting down AI Research Summarizer...")

# Health check endpoint
@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy", "timestamp": datetime.now()}

# Upload endpoint
@app.post("/upload", response_model=UploadResponse)
async def upload_file(file: UploadFile = File(...)):
    """
    Upload a PDF file for processing
    """
    try:
        if not file.filename.lower().endswith('.pdf'):
            raise HTTPException(status_code=400, detail="Only PDF files are supported")
        
        # Generate unique paper ID
        paper_id = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{file.filename}"
        
        # Save file
        file_path = os.path.join("uploads", paper_id)
        with open(file_path, "wb") as buffer:
            content = await file.read()
            buffer.write(content)
        
        return UploadResponse(
            paper_id=paper_id,
            filename=file.filename,
            size=len(content),
            upload_time=datetime.now(),
            status="uploaded"
        )
    
    except Exception as e:
        logger.error(f"Upload error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Upload failed: {str(e)}")

# Parse endpoint
@app.post("/parse", response_model=ParseResponse)
async def parse_document(request: ParseRequest):
    """
    Parse uploaded PDF and extract sections
    """
    try:
        # Check if file exists
        file_path = os.path.join("uploads", request.file_id)
        if not os.path.exists(file_path):
            raise HTTPException(status_code=404, detail="File not found")
        
        # Parse the PDF
        parsed_doc = pdf_parser.parse(file_path)
        
        # Convert to response format
        sections = []
        for section in parsed_doc.sections:
            sections.append({
                "title": section.heading,
                "content": section.text[:500] + "..." if len(section.text) > 500 else section.text,
                "page": section.page,
                "section_id": section.section_id,
                "confidence": section.confidence
            })
        
        return ParseResponse(
            file_id=request.file_id,
            sections=sections,
            total_chunks=len(parsed_doc.sections),
            status="parsed"
        )
    
    except Exception as e:
        logger.error(f"Parse error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Parsing failed: {str(e)}")

# Parse endpoint with paper_id parameter
@app.post("/parse/{paper_id}")
async def parse_paper(paper_id: str, extract_sections: bool = True):
    """
    Parse a specific paper by paper_id and extract sections
    """
    try:
        # Check if file exists
        file_path = os.path.join("uploads", paper_id)
        if not os.path.exists(file_path):
            raise HTTPException(status_code=404, detail="Paper not found")
        
        # Parse the PDF
        parsed_doc = pdf_parser.parse(file_path)
        
        # Also chunk the document for immediate availability
        chunked_doc = text_chunker.chunk_document(parsed_doc)
        
        # Convert to response format
        sections = []
        for section in parsed_doc.sections:
            sections.append({
                "title": section.heading,
                "content": section.text[:500] + "..." if len(section.text) > 500 else section.text,
                "page": section.page,
                "section_id": section.section_id,
                "confidence": section.confidence
            })
        
        return {
            "paper_id": paper_id,
            "title": parsed_doc.title,
            "authors": parsed_doc.authors,
            "sections": sections,
            "total_chunks": chunked_doc.total_chunks,
            "status": "parsed"
        }
    
    except Exception as e:
        logger.error(f"Parse error for {paper_id}: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Parsing failed: {str(e)}")

# Get parsed document details
@app.get("/document/{file_id}")
async def get_parsed_document(file_id: str):
    """
    Get full parsed document details including all sections and metadata
    """
    try:
        # Check if file exists
        file_path = os.path.join("uploads", file_id)
        if not os.path.exists(file_path):
            raise HTTPException(status_code=404, detail="File not found")
        
        # Parse the PDF
        parsed_doc = pdf_parser.parse(file_path)
        
        # Return full document structure
        return pdf_parser.to_dict(parsed_doc)
    
    except Exception as e:
        logger.error(f"Document retrieval error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Document retrieval failed: {str(e)}")

# Get paper metadata and chunks
@app.get("/paper/{paper_id}")
async def get_paper(paper_id: str):
    """
    Get parsed metadata and chunk list for a paper
    """
    try:
        # Check if file exists
        file_path = os.path.join("uploads", paper_id)
        if not os.path.exists(file_path):
            raise HTTPException(status_code=404, detail="Paper not found")
        
        # Parse the PDF to get metadata
        parsed_doc = pdf_parser.parse(file_path)
        
        # Get chunks from database if indexed
        chunks_info = []
        try:
            cursor = faiss_index.conn.execute(
                'SELECT chunk_id, section_id, heading, page_start, page_end, text FROM chunks WHERE paper_id = ? ORDER BY page_start, section_id',
                (parsed_doc.paper_id,)
            )
            
            for row in cursor.fetchall():
                chunks_info.append({
                    "chunk_id": row['chunk_id'],
                    "section_id": row['section_id'],
                    "heading": row['heading'],
                    "page_start": row['page_start'],
                    "page_end": row['page_end'],
                    "text": row['text'][:200] + "..." if len(row['text']) > 200 else row['text'],
                    "pages": f"{row['page_start']}-{row['page_end']}" if row['page_start'] != row['page_end'] else str(row['page_start'])
                })
        except:
            # If not indexed, create chunks from parsed document
            chunked_doc = text_chunker.chunk_document(parsed_doc)
            for chunk in chunked_doc.chunks:
                chunks_info.append({
                    "chunk_id": chunk.chunk_id,
                    "section_id": chunk.section_id,
                    "heading": chunk.heading_context,
                    "page_start": chunk.page_start,
                    "page_end": chunk.page_end,
                    "text": chunk.text[:200] + "..." if len(chunk.text) > 200 else chunk.text,
                    "pages": f"{chunk.page_start}-{chunk.page_end}" if chunk.page_start != chunk.page_end else str(chunk.page_start)
                })
        
        return {
            "paper_id": parsed_doc.paper_id,
            "title": parsed_doc.title,
            "authors": parsed_doc.authors,
            "metadata": parsed_doc.metadata,
            "total_pages": len(parsed_doc.pages),
            "total_sections": len(parsed_doc.sections),
            "total_chunks": len(chunks_info),
            "chunks": chunks_info,
            "status": "available"
        }
    
    except Exception as e:
        logger.error(f"Paper retrieval error for {paper_id}: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Paper retrieval failed: {str(e)}")

# Chunk endpoint
@app.post("/chunk", response_model=ChunkResponse)
async def chunk_document(request: ChunkRequest):
    """
    Chunk a parsed document into section-aware chunks
    """
    try:
        # Check if file exists
        file_path = os.path.join("uploads", request.file_id)
        if not os.path.exists(file_path):
            raise HTTPException(status_code=404, detail="File not found")
        
        # Parse the PDF first
        parsed_doc = pdf_parser.parse(file_path)
        
        # Create chunker with custom settings if provided
        chunker = TextChunker(
            target_chunk_size=request.chunk_size,
            overlap_size=request.overlap_size,
            preserve_sentences=request.preserve_sentences,
            include_heading_context=request.include_heading_context
        )
        
        # Chunk the document
        chunked_doc = chunker.chunk_document(parsed_doc)
        
        # Get statistics
        stats = chunker.get_chunk_statistics(chunked_doc)
        
        # Convert chunks to response format
        chunks_data = []
        for chunk in chunked_doc.chunks:
            chunks_data.append({
                "chunk_id": chunk.chunk_id,
                "section_id": chunk.section_id,
                "text": chunk.text,
                "heading_context": chunk.heading_context,
                "page_start": chunk.page_start,
                "page_end": chunk.page_end,
                "char_start": chunk.char_start,
                "char_end": chunk.char_end,
                "token_count": chunk.token_count,
                "chunk_index": chunk.chunk_index,
                "overlap_with_previous": chunk.overlap_with_previous,
                "overlap_with_next": chunk.overlap_with_next
            })
        
        return ChunkResponse(
            file_id=request.file_id,
            total_chunks=chunked_doc.total_chunks,
            chunks=chunks_data,
            statistics=stats,
            status="chunked"
        )
    
    except Exception as e:
        logger.error(f"Chunking error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Chunking failed: {str(e)}")

# Index endpoint
@app.post("/index", response_model=IndexResponse)
async def build_index(request: IndexRequest):
    """
    Build or rebuild FAISS index
    """
    try:
        indexed_files = 0
        total_chunks = 0
        
        if request.file_ids:
            # Index specific files
            for file_id in request.file_ids:
                file_path = os.path.join("uploads", file_id)
                if not os.path.exists(file_path):
                    logger.warning(f"File not found: {file_id}")
                    continue
                
                # Parse and chunk the document
                parsed_doc = pdf_parser.parse(file_path)
                chunked_doc = text_chunker.chunk_document(parsed_doc)
                
                # Add to FAISS index
                faiss_index.add_chunks(
                    chunks=chunked_doc.chunks,
                    paper_id=parsed_doc.paper_id,
                    paper_title=parsed_doc.title,
                    paper_authors=parsed_doc.authors,
                    paper_metadata=parsed_doc.metadata
                )
                
                # Add to BM25 index for hybrid retrieval
                if document_retriever and document_retriever.hybrid_retriever.enable_bm25:
                    # Convert chunks to IndexedChunk format for BM25
                    from src.index.faiss_index import IndexedChunk
                    indexed_chunks = []
                    for chunk in chunked_doc.chunks:
                        indexed_chunk = IndexedChunk(
                            chunk_id=chunk.chunk_id,
                            paper_id=parsed_doc.paper_id,
                            section_id=chunk.section_id,
                            heading=chunk.heading_context,
                            page_start=chunk.page_start,
                            page_end=chunk.page_end,
                            text=chunk.text
                        )
                        indexed_chunks.append(indexed_chunk)
                    
                    document_retriever.hybrid_retriever.add_chunks_to_indices(indexed_chunks)
                
                indexed_files += 1
                total_chunks += len(chunked_doc.chunks)
                
                logger.info(f"Indexed {len(chunked_doc.chunks)} chunks from {file_id}")
        
        else:
            # Rebuild entire index if no specific files provided
            if request.rebuild:
                faiss_index.rebuild_index()
                stats = faiss_index.get_statistics()
                total_chunks = stats['total_chunks']
                indexed_files = stats['total_papers']
        
        # Save the index
        faiss_index.save_index()
        
        # Get final statistics
        stats = faiss_index.get_statistics()
        
        return IndexResponse(
            indexed_files=indexed_files,
            total_chunks=total_chunks,
            index_size=stats['total_chunks'],  # Use chunk count as size metric
            status="indexed"
        )
    
    except Exception as e:
        logger.error(f"Index error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Indexing failed: {str(e)}")

# Index specific paper endpoint
@app.post("/index/{paper_id}")
async def index_paper(paper_id: str):
    """
    Embed and add a specific paper to FAISS index
    """
    try:
        # Check if file exists
        file_path = os.path.join("uploads", paper_id)
        if not os.path.exists(file_path):
            raise HTTPException(status_code=404, detail="Paper not found")
        
        # Parse and chunk the document
        parsed_doc = pdf_parser.parse(file_path)
        chunked_doc = text_chunker.chunk_document(parsed_doc)
        
        # Add to FAISS index
        faiss_index.add_chunks(
            chunks=chunked_doc.chunks,
            paper_id=parsed_doc.paper_id,
            paper_title=parsed_doc.title,
            paper_authors=parsed_doc.authors,
            paper_metadata=parsed_doc.metadata
        )
        
        # Add to BM25 index for hybrid retrieval
        if document_retriever and document_retriever.hybrid_retriever.enable_bm25:
            from src.index.faiss_index import IndexedChunk
            indexed_chunks = []
            for chunk in chunked_doc.chunks:
                indexed_chunk = IndexedChunk(
                    chunk_id=chunk.chunk_id,
                    paper_id=parsed_doc.paper_id,
                    section_id=chunk.section_id,
                    heading=chunk.heading_context,
                    page_start=chunk.page_start,
                    page_end=chunk.page_end,
                    text=chunk.text
                )
                indexed_chunks.append(indexed_chunk)
            
            document_retriever.hybrid_retriever.add_chunks_to_indices(indexed_chunks)
        
        # Save the index
        faiss_index.save_index()
        
        logger.info(f"Successfully indexed paper {paper_id} with {len(chunked_doc.chunks)} chunks")
        
        return {
            "paper_id": paper_id,
            "title": parsed_doc.title,
            "total_chunks": len(chunked_doc.chunks),
            "indexed_at": datetime.now(),
            "status": "indexed"
        }
    
    except Exception as e:
        logger.error(f"Indexing error for {paper_id}: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Indexing failed: {str(e)}")

# Summarize endpoint
@app.post("/summarize", response_model=SummarizeResponse)
async def summarize_document(request: SummarizeRequest):
    """
    Generate summary for document or sections using AI
    """
    try:
        # Find paper_id from file_id (simplified mapping for now)
        # In a real system, you'd have a proper mapping
        paper_id = request.file_id.replace('.pdf', '')
        
        # Generate summary using the research summarizer
        if research_summarizer:
            summary_result = research_summarizer.generate_summary(
                paper_id=paper_id,
                summary_type=request.summary_type
            )
            
            # Convert to response format
            if request.summary_type == "global":
                summary_text = f"TLDR: {summary_result['tldr']}\n\n{summary_result['short_summary']}"
                
                # Format sources
                sources = []
                for source in summary_result.get('sources', []):
                    sources.append({
                        "section": source['section'],
                        "page": source['page_start'],
                        "pages": source['pages'],
                        "confidence": source['score'],
                        "text": source['text'][:100] + "..." if len(source['text']) > 100 else source['text']
                    })
                
            else:
                # Section summaries
                section_summaries = summary_result.get('section_summaries', {})
                summary_parts = []
                sources = []
                
                for section_id, section_data in section_summaries.items():
                    summary_parts.append(f"{section_data['heading']}: {section_data['summary']}")
                    sources.append({
                        "section": section_data['heading'],
                        "page": section_data['pages'].split('-')[0],
                        "pages": section_data['pages'],
                        "confidence": 0.8  # Default confidence for section summaries
                    })
                
                summary_text = '\n\n'.join(summary_parts)
            
            return SummarizeResponse(
                file_id=request.file_id,
                summary=summary_text,
                sources=sources[:3],  # Top 3 sources
                summary_type=request.summary_type,
                generated_at=datetime.now()
            )
        
        else:
            # Fallback if summarizer not available
            return SummarizeResponse(
                file_id=request.file_id,
                summary="Summarization service not available. Please ensure the system is properly initialized.",
                sources=[],
                summary_type=request.summary_type,
                generated_at=datetime.now()
            )
    
    except Exception as e:
        logger.error(f"Summarization error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Summarization failed: {str(e)}")

# Generate structured summary endpoint  
@app.post("/summarize/{paper_id}")
async def generate_summary(paper_id: str, summary_type: str = "global"):
    """
    Generate structured summary with all required fields
    Returns JSON with tldr, short_summary, contributions[], methods[], results[], limitations[], sources[]
    """
    try:
        if not research_summarizer:
            raise HTTPException(status_code=503, detail="Summarization service not available")
        
        # Generate comprehensive summary
        summary_result = research_summarizer.generate_summary(
            paper_id=paper_id,
            summary_type=summary_type
        )
        
        # Ensure sources have the exact format specified
        formatted_sources = []
        for source in summary_result.get('sources', []):
            formatted_sources.append({
                "chunk_id": source.get('chunk_id', ''),
                "page": source['page_start'],
                "text_snippet": source['text'][:150] + "..." if len(source['text']) > 150 else source['text']
            })
        
        # Return in exact format specified
        return {
            "paper_id": summary_result['paper_id'],
            "title": summary_result['title'],
            "tldr": summary_result['tldr'],
            "short_summary": summary_result['short_summary'],
            "contributions": summary_result['contributions'],
            "methods": summary_result['methods'],
            "results": summary_result['results'],
            "limitations": summary_result['limitations'],
            "sources": formatted_sources[:3]  # Top 3 sources as specified
        }
    
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.error(f"Summary generation error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Summary generation failed: {str(e)}")

# Search endpoint
@app.get("/search", response_model=SearchResponse)
async def search_documents(q: str, k: int = 5, file_ids: Optional[str] = None):
    """
    Search indexed documents using FAISS
    """
    try:
        if not q.strip():
            raise HTTPException(status_code=400, detail="Query cannot be empty")
        
        # Parse file IDs if provided
        paper_ids = file_ids.split(",") if file_ids else None
        
        # Use hybrid retrieval if available, fallback to FAISS only
        if document_retriever:
            # Use the enhanced retriever with hybrid search
            search_results = document_retriever.retrieve(query=q, k=k)
            
            # Filter by paper IDs if specified
            if paper_ids:
                search_results = [r for r in search_results if r['paper_id'] in paper_ids]
            
            # Convert to response format
            results = []
            for result in search_results:
                results.append({
                    "chunk_id": result["chunk_id"],
                    "paper_id": result["paper_id"],
                    "section_id": result["section_id"],
                    "heading": result["heading"],
                    "content": result["text"],
                    "score": result["score"],
                    "rank": result["rank"],
                    "page_start": result["page_start"],
                    "page_end": result["page_end"],
                    "pages": result["pages"],
                    "scores": result["scores"]  # Detailed score breakdown
                })
        else:
            # Fallback to FAISS only
            faiss_results = faiss_index.search(
                query=q,
                top_k=k,
                paper_ids=paper_ids
            )
            
            results = []
            for search_result in faiss_results:
                chunk = search_result.chunk
                results.append({
                    "chunk_id": chunk.chunk_id,
                    "paper_id": chunk.paper_id,
                    "section_id": chunk.section_id,
                    "heading": chunk.heading,
                    "content": chunk.text,
                    "score": search_result.score,
                    "rank": search_result.rank,
                    "page_start": chunk.page_start,
                    "page_end": chunk.page_end,
                    "pages": f"{chunk.page_start}-{chunk.page_end}" if chunk.page_start != chunk.page_end else str(chunk.page_start)
                })
        
        return SearchResponse(
            query=q,
            results=results,
            total_results=len(results)
        )
    
    except Exception as e:
        logger.error(f"Search error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Search failed: {str(e)}")

# Status endpoint
@app.get("/status", response_model=SystemStatus)
async def get_system_status():
    """
    Get system status and statistics
    """
    try:
        # Get FAISS index statistics
        stats = faiss_index.get_statistics()
        
        return SystemStatus(
            status="running",
            version="1.0.0",
            uptime="0:00:00",  # Placeholder
            indexed_files=stats['total_papers'],
            total_chunks=stats['total_chunks'],
            available_models=[stats['embedding_model']]
        )
    
    except Exception as e:
        logger.error(f"Status error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Status check failed: {str(e)}")

# Error handlers
@app.exception_handler(404)
async def not_found_handler(request, exc):
    return JSONResponse(
        status_code=404,
        content={"detail": "Endpoint not found"}
    )

@app.exception_handler(500)
async def internal_error_handler(request, exc):
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error"}
    )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)
