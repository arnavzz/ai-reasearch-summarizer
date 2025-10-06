"""
FAISS Index implementation with SQLite metadata store
"""

import faiss
import numpy as np
import sqlite3
import pickle
import json
import os
from typing import List, Dict, Any, Optional, Tuple, Union
from dataclasses import dataclass, asdict
import logging
from pathlib import Path

from ..chunking.text_chunker import Chunk
from ..embeddings.embed import embed_texts, get_embedding_dimension

logger = logging.getLogger(__name__)

@dataclass
class IndexedChunk:
    """Represents a chunk stored in the index with metadata"""
    chunk_id: str
    paper_id: str
    section_id: str
    heading: str
    page_start: int
    page_end: int
    text: str
    embedding: Optional[np.ndarray] = None
    score: Optional[float] = None  # For search results

@dataclass
class SearchResult:
    """Search result containing chunk and similarity score"""
    chunk: IndexedChunk
    score: float
    rank: int

class FAISSIndex:
    """
    FAISS-based vector index with SQLite metadata storage
    """
    
    def __init__(self, 
                 index_path: str = "./data/faiss_index",
                 embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
                 index_type: str = "flat"):
        """
        Initialize FAISS index
        
        Args:
            index_path: Base path for index files
            embedding_model: Model name for embeddings
            index_type: Type of FAISS index ('flat' or 'hnsw')
        """
        self.index_path = Path(index_path)
        self.embedding_model = embedding_model
        self.index_type = index_type
        
        # FAISS index
        self.index = None
        self.embedding_dim = None
        
        # SQLite connection
        self.db_path = self.index_path.with_suffix('.db')
        self.conn = None
        
        # Chunk counter for FAISS index mapping
        self.chunk_count = 0
        
        # Initialize
        self._initialize()
    
    def _initialize(self):
        """Initialize the index and database"""
        # Create directory if it doesn't exist
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Get embedding dimension
        self.embedding_dim = get_embedding_dimension(self.embedding_model)
        
        # Initialize FAISS index
        self._create_faiss_index()
        
        # Initialize SQLite database
        self._initialize_database()
    
    def _create_faiss_index(self):
        """Create FAISS index based on type"""
        if self.index_type == "flat":
            # Flat index for exact search (good for small to medium datasets)
            self.index = faiss.IndexFlatIP(self.embedding_dim)  # Inner Product (cosine similarity)
            logger.info(f"Created FAISS Flat index with dimension {self.embedding_dim}")
        
        elif self.index_type == "hnsw":
            # HNSW index for approximate search (faster for large datasets)
            M = 16  # Number of connections for each node
            self.index = faiss.IndexHNSWFlat(self.embedding_dim, M)
            self.index.hnsw.efConstruction = 200  # Construction parameter
            self.index.hnsw.efSearch = 50  # Search parameter
            logger.info(f"Created FAISS HNSW index with dimension {self.embedding_dim}")
        
        else:
            raise ValueError(f"Unsupported index type: {self.index_type}")
    
    def _initialize_database(self):
        """Initialize SQLite database for metadata"""
        self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row  # Enable column access by name
        
        # Create chunks table
        self.conn.execute('''
            CREATE TABLE IF NOT EXISTS chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                faiss_id INTEGER UNIQUE,
                chunk_id TEXT UNIQUE NOT NULL,
                paper_id TEXT NOT NULL,
                section_id TEXT NOT NULL,
                heading TEXT NOT NULL,
                page_start INTEGER NOT NULL,
                page_end INTEGER NOT NULL,
                text TEXT NOT NULL,
                embedding_blob BLOB,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        # Create indexes separately
        self.conn.execute('CREATE INDEX IF NOT EXISTS idx_chunk_id ON chunks(chunk_id)')
        self.conn.execute('CREATE INDEX IF NOT EXISTS idx_paper_id ON chunks(paper_id)')
        self.conn.execute('CREATE INDEX IF NOT EXISTS idx_section_id ON chunks(section_id)')
        
        # Create papers table for paper metadata
        self.conn.execute('''
            CREATE TABLE IF NOT EXISTS papers (
                paper_id TEXT PRIMARY KEY,
                title TEXT,
                authors TEXT,  -- JSON array
                metadata TEXT,  -- JSON object
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        self.conn.commit()
        logger.info(f"Initialized SQLite database at {self.db_path}")
    
    def add_chunks(self, chunks: List[Chunk], paper_id: str, paper_title: str = "", 
                   paper_authors: List[str] = None, paper_metadata: Dict[str, Any] = None):
        """
        Add chunks to the index
        
        Args:
            chunks: List of chunks to add
            paper_id: ID of the paper these chunks belong to
            paper_title: Title of the paper
            paper_authors: List of paper authors
            paper_metadata: Additional paper metadata
        """
        if not chunks:
            logger.warning("No chunks provided to add to index")
            return
        
        logger.info(f"Adding {len(chunks)} chunks to index for paper {paper_id}")
        
        # Extract texts for embedding
        texts = [chunk.text for chunk in chunks]
        
        # Generate embeddings
        try:
            embeddings = embed_texts(texts, model_name=self.embedding_model)
            logger.info(f"Generated embeddings for {len(embeddings)} chunks")
        except Exception as e:
            logger.error(f"Failed to generate embeddings: {e}")
            raise
        
        # Convert embeddings to numpy array for FAISS
        embedding_matrix = np.array(embeddings).astype('float32')
        
        # Add to FAISS index
        start_faiss_id = self.index.ntotal
        self.index.add(embedding_matrix)
        
        # Add metadata to SQLite
        chunk_data = []
        for i, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
            faiss_id = start_faiss_id + i
            
            # Serialize embedding
            embedding_blob = pickle.dumps(embedding)
            
            chunk_data.append((
                faiss_id,
                chunk.chunk_id,
                paper_id,
                chunk.section_id,
                chunk.heading_context,
                chunk.page_start,
                chunk.page_end,
                chunk.text,
                embedding_blob
            ))
        
        # Insert chunks
        self.conn.executemany('''
            INSERT OR REPLACE INTO chunks 
            (faiss_id, chunk_id, paper_id, section_id, heading, page_start, page_end, text, embedding_blob)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', chunk_data)
        
        # Insert or update paper metadata
        authors_json = json.dumps(paper_authors or [])
        metadata_json = json.dumps(paper_metadata or {})
        
        self.conn.execute('''
            INSERT OR REPLACE INTO papers (paper_id, title, authors, metadata)
            VALUES (?, ?, ?, ?)
        ''', (paper_id, paper_title, authors_json, metadata_json))
        
        self.conn.commit()
        
        self.chunk_count = self.index.ntotal
        logger.info(f"Successfully added {len(chunks)} chunks. Total chunks in index: {self.chunk_count}")
    
    def search(self, query: Union[str, np.ndarray], top_k: int = 5, 
               paper_ids: Optional[List[str]] = None,
               section_ids: Optional[List[str]] = None) -> List[SearchResult]:
        """
        Search the index for similar chunks
        
        Args:
            query: Query text or embedding vector
            top_k: Number of results to return
            paper_ids: Optional filter by paper IDs
            section_ids: Optional filter by section IDs
            
        Returns:
            List of SearchResult objects
        """
        if self.index.ntotal == 0:
            logger.warning("Index is empty, no results to return")
            return []
        
        # Convert query to embedding if it's text
        if isinstance(query, str):
            query_embedding = embed_texts([query], model_name=self.embedding_model)[0]
        else:
            query_embedding = query
        
        # Ensure query embedding is the right shape and type
        query_embedding = np.array(query_embedding).astype('float32').reshape(1, -1)
        
        # Search FAISS index
        scores, faiss_ids = self.index.search(query_embedding, min(top_k * 2, self.index.ntotal))
        
        # Get metadata from SQLite
        results = []
        faiss_ids_flat = faiss_ids[0]  # Remove batch dimension
        scores_flat = scores[0]
        
        for rank, (faiss_id, score) in enumerate(zip(faiss_ids_flat, scores_flat)):
            if faiss_id == -1:  # FAISS returns -1 for invalid results
                continue
            
            # Get chunk metadata
            cursor = self.conn.execute('''
                SELECT chunk_id, paper_id, section_id, heading, page_start, page_end, text, embedding_blob
                FROM chunks WHERE faiss_id = ?
            ''', (int(faiss_id),))
            
            row = cursor.fetchone()
            if not row:
                logger.warning(f"No metadata found for FAISS ID {faiss_id}")
                continue
            
            # Apply filters
            if paper_ids and row['paper_id'] not in paper_ids:
                continue
            
            if section_ids and row['section_id'] not in section_ids:
                continue
            
            # Create IndexedChunk
            embedding = pickle.loads(row['embedding_blob']) if row['embedding_blob'] else None
            
            chunk = IndexedChunk(
                chunk_id=row['chunk_id'],
                paper_id=row['paper_id'],
                section_id=row['section_id'],
                heading=row['heading'],
                page_start=row['page_start'],
                page_end=row['page_end'],
                text=row['text'],
                embedding=embedding,
                score=float(score)
            )
            
            results.append(SearchResult(
                chunk=chunk,
                score=float(score),
                rank=rank
            ))
            
            if len(results) >= top_k:
                break
        
        logger.info(f"Search returned {len(results)} results for query")
        return results
    
    def save_index(self, path: Optional[str] = None):
        """
        Save FAISS index to disk
        
        Args:
            path: Optional custom path for saving
        """
        save_path = Path(path) if path else self.index_path
        
        # Save FAISS index
        faiss_path = save_path.with_suffix('.faiss')
        faiss.write_index(self.index, str(faiss_path))
        
        # SQLite database is automatically saved
        
        # Save configuration
        config = {
            'embedding_model': self.embedding_model,
            'index_type': self.index_type,
            'embedding_dim': self.embedding_dim,
            'chunk_count': self.chunk_count
        }
        
        config_path = save_path.with_suffix('.json')
        with open(config_path, 'w') as f:
            json.dump(config, f, indent=2)
        
        logger.info(f"Saved FAISS index to {faiss_path}")
        logger.info(f"Saved configuration to {config_path}")
    
    def load_index(self, path: Optional[str] = None):
        """
        Load FAISS index from disk
        
        Args:
            path: Optional custom path for loading
        """
        load_path = Path(path) if path else self.index_path
        
        # Load configuration
        config_path = load_path.with_suffix('.json')
        if not config_path.exists():
            raise FileNotFoundError(f"Configuration file not found: {config_path}")
        
        with open(config_path, 'r') as f:
            config = json.load(f)
        
        # Update configuration
        self.embedding_model = config['embedding_model']
        self.index_type = config['index_type']
        self.embedding_dim = config['embedding_dim']
        self.chunk_count = config['chunk_count']
        
        # Load FAISS index
        faiss_path = load_path.with_suffix('.faiss')
        if not faiss_path.exists():
            raise FileNotFoundError(f"FAISS index file not found: {faiss_path}")
        
        self.index = faiss.read_index(str(faiss_path))
        
        # Reconnect to database
        self.db_path = load_path.with_suffix('.db')
        if self.conn:
            self.conn.close()
        self._initialize_database()
        
        logger.info(f"Loaded FAISS index from {faiss_path}")
        logger.info(f"Index contains {self.index.ntotal} vectors")
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        Get index statistics
        
        Returns:
            Dictionary with index statistics
        """
        # Get chunk count by paper
        cursor = self.conn.execute('''
            SELECT paper_id, COUNT(*) as chunk_count
            FROM chunks
            GROUP BY paper_id
        ''')
        papers_stats = {row['paper_id']: row['chunk_count'] for row in cursor.fetchall()}
        
        # Get total papers
        cursor = self.conn.execute('SELECT COUNT(DISTINCT paper_id) as paper_count FROM chunks')
        paper_count = cursor.fetchone()['paper_count']
        
        return {
            'total_chunks': self.index.ntotal if self.index else 0,
            'total_papers': paper_count,
            'embedding_dimension': self.embedding_dim,
            'index_type': self.index_type,
            'embedding_model': self.embedding_model,
            'papers_stats': papers_stats
        }
    
    def delete_paper(self, paper_id: str):
        """
        Delete all chunks for a specific paper
        
        Args:
            paper_id: ID of paper to delete
        """
        # Get FAISS IDs to remove
        cursor = self.conn.execute('SELECT faiss_id FROM chunks WHERE paper_id = ?', (paper_id,))
        faiss_ids = [row['faiss_id'] for row in cursor.fetchall()]
        
        if not faiss_ids:
            logger.warning(f"No chunks found for paper {paper_id}")
            return
        
        # Remove from SQLite
        self.conn.execute('DELETE FROM chunks WHERE paper_id = ?', (paper_id,))
        self.conn.execute('DELETE FROM papers WHERE paper_id = ?', (paper_id,))
        self.conn.commit()
        
        logger.warning(f"Deleted {len(faiss_ids)} chunks for paper {paper_id}")
        logger.warning("Note: FAISS index rebuild required to remove vectors completely")
    
    def rebuild_index(self):
        """
        Rebuild FAISS index from SQLite data (useful after deletions)
        """
        logger.info("Rebuilding FAISS index from SQLite data")
        
        # Get all embeddings from database
        cursor = self.conn.execute('SELECT faiss_id, embedding_blob FROM chunks ORDER BY faiss_id')
        
        embeddings = []
        new_faiss_mapping = {}
        
        for new_id, (old_faiss_id, embedding_blob) in enumerate(cursor.fetchall()):
            embedding = pickle.loads(embedding_blob)
            embeddings.append(embedding)
            new_faiss_mapping[old_faiss_id] = new_id
        
        if not embeddings:
            logger.warning("No embeddings found, creating empty index")
            self._create_faiss_index()
            return
        
        # Create new FAISS index
        self._create_faiss_index()
        
        # Add all embeddings
        embedding_matrix = np.array(embeddings).astype('float32')
        self.index.add(embedding_matrix)
        
        # Update FAISS IDs in database
        for old_faiss_id, new_faiss_id in new_faiss_mapping.items():
            self.conn.execute('UPDATE chunks SET faiss_id = ? WHERE faiss_id = ?', 
                            (new_faiss_id, old_faiss_id))
        
        self.conn.commit()
        self.chunk_count = self.index.ntotal
        
        logger.info(f"Rebuilt FAISS index with {self.chunk_count} vectors")
    
    def close(self):
        """Close database connection"""
        if self.conn:
            self.conn.close()
            self.conn = None
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
