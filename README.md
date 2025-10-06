# AI Research Summarizer

An open-source AI Research Summarizer that uses RAG (Retrieval-Augmented Generation) pipeline with lightweight open LLMs to ingest PDFs, perform section-aware chunking, build FAISS index, retrieve relevant context, and generate structured summaries with source citations.

## Features

- **PDF Processing**: Ingest and parse research papers with section-aware chunking
- **Vector Search**: FAISS-based similarity search with sentence transformers
- **AI Summarization**: Generate structured summaries with source citations
- **Interactive Frontend**: React/Next.js interface with PDF viewer and highlights
- **Export Options**: Markdown and BibTeX export functionality
- **Dockerized**: Easy deployment with Docker containers

## Tech Stack

### Backend
- **FastAPI**: High-performance API framework
- **FAISS**: Vector similarity search
- **sentence-transformers**: Text embeddings
- **PyMuPDF**: PDF parsing and text extraction
- **SQLite**: Metadata storage
- **Transformers**: Local LLM integration

### Frontend
- **Next.js**: React framework with TypeScript
- **Tailwind CSS**: Utility-first styling
- **Framer Motion**: Smooth animations
- **shadcn/ui**: Modern UI components

## Quick Start

### Prerequisites
- Docker and Docker Compose
- Python 3.9+ (for local development)
- Node.js 18+ (for frontend development)

### Run with Docker

1. Clone the repository:
```bash
git clone <repository-url>
cd ai-research-summarizer
```

2. Start the backend services:
```bash
docker-compose up --build
```

3. The API will be available at `http://localhost:8000`
4. API documentation at `http://localhost:8000/docs`

### Local Development

1. Set up Python environment:
```bash
cd app/backend
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

2. Run the backend:
```bash
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

3. Set up frontend (in a new terminal):
```bash
cd app/frontend
npm install
npm run dev
```

## API Endpoints

- `POST /upload` - Upload PDF files
- `POST /parse` - Parse uploaded PDFs
- `POST /index` - Build/rebuild FAISS index
- `POST /summarize` - Generate summaries
- `GET /search` - Search indexed content
- `GET /status` - System status

## Project Structure

```
ai-research-summarizer/
├── app/
│   ├── backend/
│   │   ├── src/
│   │   │   ├── parsing/
│   │   │   ├── chunking/
│   │   │   ├── embeddings/
│   │   │   ├── index/
│   │   │   ├── retrieval/
│   │   │   └── generator/
│   │   ├── main.py
│   │   └── requirements.txt
│   └── frontend/
├── tests/
├── docker-compose.yml
├── Dockerfile
└── README.md
```

## Development

### Running Tests
```bash
pytest tests/
```

### Code Formatting
```bash
black app/backend/
ruff check app/backend/
isort app/backend/
```

## License

MIT License - see [LICENSE](LICENSE) file for details.

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Submit a pull request

## Deployment

See [deployment instructions](docs/deployment.md) for production setup options including Hugging Face Spaces.
