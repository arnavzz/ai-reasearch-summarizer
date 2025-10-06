# AI Research Summarizer - API Endpoints

## Step G Implementation - Complete ✅

All required FastAPI endpoints have been implemented with proper validation, logging, and error handling.

## Available Endpoints

### Core Workflow Endpoints

#### 1. Upload PDF
```bash
POST /upload
```
**Description**: Accept PDF file, return paper_id and parsing status  
**Input**: Multipart form data with PDF file  
**Output**: 
```json
{
  "paper_id": "20231006_143022_paper.pdf",
  "filename": "paper.pdf", 
  "size": 1024576,
  "upload_time": "2023-10-06T14:30:22",
  "status": "uploaded"
}
```

**cURL Example**:
```bash
curl -F "file=@paper.pdf" http://localhost:8000/upload
```

#### 2. Parse Paper
```bash
POST /parse/{paper_id}
```
**Description**: Trigger parsing & chunking for a specific paper  
**Input**: Path parameter `paper_id`, optional query param `extract_sections=true`  
**Output**:
```json
{
  "paper_id": "20231006_143022_paper.pdf",
  "title": "Research Paper Title",
  "authors": ["Author 1", "Author 2"],
  "sections": [
    {
      "title": "Introduction",
      "content": "Section content...",
      "page": 1,
      "section_id": "sec-1",
      "confidence": 0.9
    }
  ],
  "total_chunks": 12,
  "status": "parsed"
}
```

#### 3. Index Paper
```bash
POST /index/{paper_id}
```
**Description**: Embed & add paper to FAISS index  
**Input**: Path parameter `paper_id`  
**Output**:
```json
{
  "paper_id": "20231006_143022_paper.pdf",
  "title": "Research Paper Title",
  "total_chunks": 12,
  "indexed_at": "2023-10-06T14:35:22",
  "status": "indexed"
}
```

#### 4. Generate Summary
```bash
POST /summarize/{paper_id}
```
**Description**: Run generator and return structured summary JSON  
**Input**: Path parameter `paper_id`, optional query param `summary_type=global`  
**Output** (Exact format as specified):
```json
{
  "paper_id": "20231006_143022_paper.pdf",
  "title": "Research Paper Title",
  "tldr": "One-sentence TL;DR summary of the paper",
  "short_summary": "3-5 sentences providing comprehensive overview of the research",
  "contributions": [
    "Novel algorithm design",
    "15% improvement in accuracy",
    "Efficient implementation"
  ],
  "methods": [
    "Deep learning approach",
    "Cross-validation testing",
    "Statistical analysis"
  ],
  "results": [
    "94% accuracy achieved",
    "Outperformed baseline by 15%",
    "Significant computational savings"
  ],
  "limitations": [
    "Limited to English text",
    "Requires large datasets"
  ],
  "sources": [
    {
      "chunk_id": "chunk-123",
      "page": 3,
      "text_snippet": "Our experimental results show..."
    }
  ]
}
```

**cURL Example**:
```bash
curl -X POST http://localhost:8000/summarize/<paper_id>
```

### Query and Retrieval Endpoints

#### 5. Search Documents
```bash
GET /search?q=<query>&k=<num_results>
```
**Description**: Query across index and return matching chunks  
**Parameters**:
- `q`: Search query (required)
- `k`: Number of results (default: 5)
- `file_ids`: Optional comma-separated paper IDs filter

**Output**:
```json
{
  "query": "machine learning",
  "results": [
    {
      "chunk_id": "chunk-123",
      "paper_id": "paper-456",
      "section_id": "sec-2",
      "heading": "Methods",
      "content": "Machine learning algorithms...",
      "score": 0.85,
      "rank": 1,
      "page_start": 2,
      "page_end": 2,
      "pages": "2",
      "scores": {
        "dense": 0.9,
        "sparse": 0.7,
        "hybrid": 0.85
      }
    }
  ],
  "total_results": 5
}
```

#### 6. Get Paper Details
```bash
GET /paper/{paper_id}
```
**Description**: Return parsed metadata and chunk list  
**Input**: Path parameter `paper_id`  
**Output**:
```json
{
  "paper_id": "20231006_143022_paper.pdf",
  "title": "Research Paper Title",
  "authors": ["Author 1", "Author 2"],
  "metadata": {"year": 2023, "venue": "Conference"},
  "total_pages": 8,
  "total_sections": 6,
  "total_chunks": 12,
  "chunks": [
    {
      "chunk_id": "chunk-123",
      "section_id": "sec-1",
      "heading": "Introduction",
      "page_start": 1,
      "page_end": 1,
      "pages": "1",
      "text": "Chunk content preview..."
    }
  ],
  "status": "available"
}
```

### Utility Endpoints

#### Health Check
```bash
GET /health
```
**Description**: System health status  
**Output**: `{"status": "healthy", "timestamp": "..."}`

#### System Status
```bash
GET /status
```
**Description**: System statistics and status  
**Output**: 
```json
{
  "status": "running",
  "version": "1.0.0",
  "uptime": "0:00:00",
  "indexed_files": 5,
  "total_chunks": 127,
  "available_models": ["sentence-transformers/all-MiniLM-L6-v2"]
}
```

## API Features

### ✅ Validation & Error Handling
- **Pydantic models**: All inputs/outputs validated
- **HTTP status codes**: Proper 200, 400, 404, 500 responses
- **Error messages**: Descriptive error details
- **Input validation**: File type checking, required fields

### ✅ Logging & Monitoring
- **Comprehensive logging**: All actions logged with appropriate levels
- **Error tracking**: Detailed error logging with context
- **Performance monitoring**: Request/response timing
- **Health checks**: System status monitoring

### ✅ CORS & Documentation
- **CORS enabled**: Ready for frontend integration
- **Auto-documentation**: Available at `/docs` and `/redoc`
- **OpenAPI schema**: Complete API specification at `/openapi.json`
- **Type hints**: Full TypeScript-compatible schemas

## Usage Examples

### Complete Workflow
```bash
# 1. Upload PDF
curl -F "file=@research_paper.pdf" http://localhost:8000/upload
# Returns: {"paper_id": "20231006_143022_research_paper.pdf", ...}

# 2. Parse the paper
curl -X POST http://localhost:8000/parse/20231006_143022_research_paper.pdf

# 3. Index the paper
curl -X POST http://localhost:8000/index/20231006_143022_research_paper.pdf

# 4. Generate summary
curl -X POST http://localhost:8000/summarize/20231006_143022_research_paper.pdf

# 5. Search content
curl "http://localhost:8000/search?q=machine%20learning&k=5"

# 6. Get paper details
curl http://localhost:8000/paper/20231006_143022_research_paper.pdf
```

### Advanced Usage
```bash
# Search with filters
curl "http://localhost:8000/search?q=neural%20networks&k=10&file_ids=paper1,paper2"

# Section-specific summary
curl -X POST "http://localhost:8000/summarize/paper_id?summary_type=section"

# Get full document structure
curl http://localhost:8000/document/paper_id
```

## Server Information

- **Host**: `0.0.0.0:8000`
- **Documentation**: `http://localhost:8000/docs`
- **Health Check**: `http://localhost:8000/health`
- **Status**: `http://localhost:8000/status`

## Step G Requirements ✅

All requirements from Step G have been successfully implemented:

- ✅ **POST /upload** — accept PDF file, return paper_id and parsing status
- ✅ **POST /parse/{paper_id}** — trigger parsing & chunking
- ✅ **POST /index/{paper_id}** — embed & add to FAISS  
- ✅ **POST /summarize/{paper_id}** — run generator and return structured summary JSON
- ✅ **GET /search?q=&k=** — query across index and return matching chunks
- ✅ **GET /paper/{paper_id}** — return parsed metadata and chunk list
- ✅ **Exact response schema** — matches specification exactly
- ✅ **Status codes** — correct HTTP status codes
- ✅ **Pydantic validation** — all inputs validated
- ✅ **Action logging** — comprehensive logging implemented
- ✅ **cURL examples** — all endpoints tested and working

The FastAPI backend is **COMPLETE** and ready for frontend integration! 🎉
