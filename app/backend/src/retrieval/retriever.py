"""
Hybrid Retrieval System with Dense (FAISS) + Sparse (BM25) + Optional Reranking
"""

import os
import re
import math
import logging
from typing import List, Dict, Any, Optional, Tuple, Union
from dataclasses import dataclass, asdict
from pathlib import Path
import numpy as np

# Whoosh for BM25
from whoosh.index import create_in, open_dir, exists_in
from whoosh.fields import Schema, TEXT, ID, NUMERIC
from whoosh.qparser import QueryParser
from whoosh.query import And, Or, Term
from whoosh.scoring import BM25F
from whoosh import writing

# Internal imports
from ..index.faiss_index import FAISSIndex, SearchResult, IndexedChunk
from ..embeddings.embed import embed_single_text

logger = logging.getLogger(__name__)

@dataclass
class RetrievalResult:
    """Enhanced retrieval result with multiple scores"""
    chunk: IndexedChunk
    dense_score: float
    sparse_score: float = 0.0
    hybrid_score: float = 0.0
    rerank_score: Optional[float] = None
    final_score: float = 0.0
    rank: int = 0
    source_info: Dict[str, Any] = None

    def __post_init__(self):
        """Calculate source info after initialization"""
        if self.source_info is None:
            self.source_info = {
                'paper_id': self.chunk.paper_id,
                'section_id': self.chunk.section_id,
                'heading': self.chunk.heading,
                'page_start': self.chunk.page_start,
                'page_end': self.chunk.page_end,
                'pages': f"{self.chunk.page_start}-{self.chunk.page_end}" if self.chunk.page_start != self.chunk.page_end else str(self.chunk.page_start)
            }

class BM25Index:
    """BM25 sparse retrieval using Whoosh"""
    
    def __init__(self, index_dir: str = "./data/bm25_index"):
        """
        Initialize BM25 index
        
        Args:
            index_dir: Directory to store Whoosh index
        """
        self.index_dir = Path(index_dir)
        self.index_dir.mkdir(parents=True, exist_ok=True)
        
        # Define schema for documents
        self.schema = Schema(
            chunk_id=ID(stored=True, unique=True),
            paper_id=ID(stored=True),
            section_id=ID(stored=True),
            heading=TEXT(stored=True),
            content=TEXT(stored=True, analyzer=None),  # Full text content
            page_start=NUMERIC(stored=True),
            page_end=NUMERIC(stored=True)
        )
        
        self.index = None
        self.query_parser = None
        self._initialize_index()
    
    def _initialize_index(self):
        """Initialize or open existing Whoosh index"""
        try:
            if exists_in(str(self.index_dir)):
                self.index = open_dir(str(self.index_dir))
                logger.info(f"Opened existing BM25 index at {self.index_dir}")
            else:
                self.index = create_in(str(self.index_dir), self.schema)
                logger.info(f"Created new BM25 index at {self.index_dir}")
            
            # Initialize query parser
            self.query_parser = QueryParser("content", self.index.schema)
            
        except Exception as e:
            logger.error(f"Failed to initialize BM25 index: {e}")
            raise
    
    def add_chunks(self, chunks: List[IndexedChunk]):
        """
        Add chunks to BM25 index
        
        Args:
            chunks: List of IndexedChunk objects to index
        """
        if not chunks:
            return
        
        try:
            writer = self.index.writer()
            
            for chunk in chunks:
                # Clean and prepare text for BM25
                clean_text = self._clean_text(chunk.text)
                
                writer.add_document(
                    chunk_id=chunk.chunk_id,
                    paper_id=chunk.paper_id,
                    section_id=chunk.section_id,
                    heading=chunk.heading,
                    content=clean_text,
                    page_start=chunk.page_start,
                    page_end=chunk.page_end
                )
            
            writer.commit()
            logger.info(f"Added {len(chunks)} chunks to BM25 index")
            
        except Exception as e:
            logger.error(f"Failed to add chunks to BM25 index: {e}")
            raise
    
    def search(self, query: str, top_k: int = 10) -> List[Tuple[str, float]]:
        """
        Search BM25 index
        
        Args:
            query: Search query
            top_k: Number of results to return
            
        Returns:
            List of (chunk_id, score) tuples
        """
        if not query.strip():
            return []
        
        try:
            with self.index.searcher(weighting=BM25F()) as searcher:
                # Clean and parse query
                clean_query = self._clean_text(query)
                parsed_query = self.query_parser.parse(clean_query)
                
                # Search
                results = searcher.search(parsed_query, limit=top_k)
                
                # Extract results
                search_results = []
                for result in results:
                    chunk_id = result['chunk_id']
                    score = result.score
                    search_results.append((chunk_id, score))
                
                logger.debug(f"BM25 search for '{query}' returned {len(search_results)} results")
                return search_results
                
        except Exception as e:
            logger.error(f"BM25 search failed: {e}")
            return []
    
    def _clean_text(self, text: str) -> str:
        """
        Clean text for BM25 indexing
        
        Args:
            text: Raw text
            
        Returns:
            Cleaned text
        """
        # Remove heading context markers
        text = re.sub(r'^\[.*?\]\s*', '', text)
        
        # Normalize whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove special characters but keep alphanumeric and basic punctuation
        text = re.sub(r'[^\w\s\.\,\!\?\-\(\)]', ' ', text)
        
        return text.strip().lower()
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get BM25 index statistics"""
        try:
            with self.index.searcher() as searcher:
                doc_count = searcher.doc_count()
                return {
                    'total_documents': doc_count,
                    'index_dir': str(self.index_dir)
                }
        except Exception as e:
            logger.error(f"Failed to get BM25 statistics: {e}")
            return {'total_documents': 0, 'index_dir': str(self.index_dir)}

class CrossEncoderReranker:
    """Optional cross-encoder reranker for improved relevance"""
    
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        """
        Initialize cross-encoder reranker
        
        Args:
            model_name: Hugging Face model name for cross-encoder
        """
        self.model_name = model_name
        self.model = None
        self.enabled = False
    
    def load_model(self):
        """Load cross-encoder model (lazy loading)"""
        try:
            from sentence_transformers import CrossEncoder
            self.model = CrossEncoder(self.model_name)
            self.enabled = True
            logger.info(f"Loaded cross-encoder model: {self.model_name}")
        except ImportError:
            logger.warning("sentence-transformers not available for cross-encoder")
            self.enabled = False
        except Exception as e:
            logger.error(f"Failed to load cross-encoder model: {e}")
            self.enabled = False
    
    def rerank(self, query: str, chunks: List[IndexedChunk], top_k: int = None) -> List[Tuple[IndexedChunk, float]]:
        """
        Rerank chunks using cross-encoder
        
        Args:
            query: Search query
            chunks: List of chunks to rerank
            top_k: Number of top results to return
            
        Returns:
            List of (chunk, rerank_score) tuples
        """
        if not self.enabled or not chunks:
            return [(chunk, 0.0) for chunk in chunks]
        
        if self.model is None:
            self.load_model()
        
        if not self.enabled:
            return [(chunk, 0.0) for chunk in chunks]
        
        try:
            # Prepare query-document pairs
            pairs = []
            for chunk in chunks:
                # Use clean text without heading markers for reranking
                clean_text = re.sub(r'^\[.*?\]\s*', '', chunk.text)
                pairs.append([query, clean_text])
            
            # Get reranking scores
            scores = self.model.predict(pairs)
            
            # Combine chunks with scores and sort
            chunk_scores = list(zip(chunks, scores))
            chunk_scores.sort(key=lambda x: x[1], reverse=True)
            
            # Return top_k if specified
            if top_k:
                chunk_scores = chunk_scores[:top_k]
            
            logger.debug(f"Reranked {len(chunks)} chunks, returning top {len(chunk_scores)}")
            return chunk_scores
            
        except Exception as e:
            logger.error(f"Reranking failed: {e}")
            return [(chunk, 0.0) for chunk in chunks]

class HybridRetriever:
    """
    Hybrid retrieval system combining dense (FAISS) + sparse (BM25) + optional reranking
    """
    
    def __init__(self, 
                 faiss_index: FAISSIndex,
                 bm25_index_dir: str = "./data/bm25_index",
                 enable_bm25: bool = True,
                 enable_reranker: bool = False,
                 dense_weight: float = 0.7,
                 sparse_weight: float = 0.3):
        """
        Initialize hybrid retriever
        
        Args:
            faiss_index: FAISS index for dense retrieval
            bm25_index_dir: Directory for BM25 index
            enable_bm25: Whether to enable BM25 sparse retrieval
            enable_reranker: Whether to enable cross-encoder reranking
            dense_weight: Weight for dense retrieval scores
            sparse_weight: Weight for sparse retrieval scores
        """
        self.faiss_index = faiss_index
        self.enable_bm25 = enable_bm25
        self.enable_reranker = enable_reranker
        self.dense_weight = dense_weight
        self.sparse_weight = sparse_weight
        
        # Initialize BM25 index
        self.bm25_index = None
        if self.enable_bm25:
            try:
                self.bm25_index = BM25Index(bm25_index_dir)
            except Exception as e:
                logger.warning(f"Failed to initialize BM25 index: {e}")
                self.enable_bm25 = False
        
        # Initialize reranker
        self.reranker = None
        if self.enable_reranker:
            try:
                self.reranker = CrossEncoderReranker()
            except Exception as e:
                logger.warning(f"Failed to initialize reranker: {e}")
                self.enable_reranker = False
        
        logger.info(f"Initialized HybridRetriever - BM25: {self.enable_bm25}, Reranker: {self.enable_reranker}")
    
    def add_chunks_to_indices(self, chunks: List[IndexedChunk]):
        """
        Add chunks to both FAISS and BM25 indices
        
        Args:
            chunks: List of chunks to add
        """
        # BM25 index (FAISS is handled separately)
        if self.enable_bm25 and self.bm25_index:
            self.bm25_index.add_chunks(chunks)
    
    def retrieve(self, 
                 query: str, 
                 k: int = 8,
                 paper_ids: Optional[List[str]] = None,
                 section_ids: Optional[List[str]] = None,
                 rerank_top_k: Optional[int] = None) -> List[RetrievalResult]:
        """
        Hybrid retrieval combining dense + sparse + optional reranking
        
        Args:
            query: Search query
            k: Number of final results to return
            paper_ids: Optional filter by paper IDs
            section_ids: Optional filter by section IDs
            rerank_top_k: Number of candidates to rerank (default: k*2)
            
        Returns:
            List of RetrievalResult objects with scores and metadata
        """
        if not query.strip():
            return []
        
        # Set default rerank candidates
        if rerank_top_k is None:
            rerank_top_k = min(k * 2, 20)  # Reasonable default
        
        # Step 1: Dense retrieval (FAISS)
        dense_results = self._dense_retrieval(query, k * 2, paper_ids, section_ids)
        
        # Step 2: Sparse retrieval (BM25) if enabled
        sparse_results = {}
        if self.enable_bm25 and self.bm25_index:
            sparse_results = self._sparse_retrieval(query, k * 2)
        
        # Step 3: Combine and score
        combined_results = self._combine_results(dense_results, sparse_results, query)
        
        # Step 4: Optional reranking
        if self.enable_reranker and self.reranker and len(combined_results) > 1:
            combined_results = self._rerank_results(query, combined_results, rerank_top_k)
        
        # Step 5: Final ranking and return top k
        final_results = self._finalize_results(combined_results, k)
        
        logger.info(f"Retrieved {len(final_results)} results for query: '{query[:50]}...'")
        return final_results
    
    def _dense_retrieval(self, query: str, top_k: int, 
                        paper_ids: Optional[List[str]] = None,
                        section_ids: Optional[List[str]] = None) -> List[SearchResult]:
        """Perform dense retrieval using FAISS"""
        try:
            results = self.faiss_index.search(
                query=query,
                top_k=top_k,
                paper_ids=paper_ids,
                section_ids=section_ids
            )
            logger.debug(f"Dense retrieval returned {len(results)} results")
            return results
        except Exception as e:
            logger.error(f"Dense retrieval failed: {e}")
            return []
    
    def _sparse_retrieval(self, query: str, top_k: int) -> Dict[str, float]:
        """Perform sparse retrieval using BM25"""
        try:
            results = self.bm25_index.search(query, top_k)
            sparse_dict = {chunk_id: score for chunk_id, score in results}
            logger.debug(f"Sparse retrieval returned {len(sparse_dict)} results")
            return sparse_dict
        except Exception as e:
            logger.error(f"Sparse retrieval failed: {e}")
            return {}
    
    def _combine_results(self, dense_results: List[SearchResult], 
                        sparse_results: Dict[str, float], 
                        query: str) -> List[RetrievalResult]:
        """Combine dense and sparse results with hybrid scoring"""
        
        # Normalize scores
        dense_scores = [r.score for r in dense_results] if dense_results else []
        sparse_scores = list(sparse_results.values()) if sparse_results else []
        
        # Normalize dense scores (0-1)
        if dense_scores:
            max_dense = max(dense_scores) if dense_scores else 1.0
            min_dense = min(dense_scores) if dense_scores else 0.0
            dense_range = max_dense - min_dense if max_dense != min_dense else 1.0
        else:
            max_dense = min_dense = dense_range = 1.0
        
        # Normalize sparse scores (0-1)
        if sparse_scores:
            max_sparse = max(sparse_scores) if sparse_scores else 1.0
            min_sparse = min(sparse_scores) if sparse_scores else 0.0
            sparse_range = max_sparse - min_sparse if max_sparse != min_sparse else 1.0
        else:
            max_sparse = min_sparse = sparse_range = 1.0
        
        # Create combined results
        combined = {}
        
        # Add dense results
        for result in dense_results:
            chunk_id = result.chunk.chunk_id
            normalized_dense = (result.score - min_dense) / dense_range if dense_range > 0 else 0.0
            
            combined[chunk_id] = RetrievalResult(
                chunk=result.chunk,
                dense_score=normalized_dense,
                sparse_score=0.0,
                hybrid_score=0.0,
                rank=result.rank
            )
        
        # Add sparse scores
        for chunk_id, score in sparse_results.items():
            normalized_sparse = (score - min_sparse) / sparse_range if sparse_range > 0 else 0.0
            
            if chunk_id in combined:
                combined[chunk_id].sparse_score = normalized_sparse
            # Note: We don't add sparse-only results since we need the full chunk object
        
        # Calculate hybrid scores
        for result in combined.values():
            result.hybrid_score = (
                self.dense_weight * result.dense_score + 
                self.sparse_weight * result.sparse_score
            )
            result.final_score = result.hybrid_score
        
        # Sort by hybrid score
        results_list = list(combined.values())
        results_list.sort(key=lambda x: x.hybrid_score, reverse=True)
        
        return results_list
    
    def _rerank_results(self, query: str, results: List[RetrievalResult], 
                       top_k: int) -> List[RetrievalResult]:
        """Apply cross-encoder reranking to top candidates"""
        
        if not results or top_k <= 0:
            return results
        
        # Take top candidates for reranking
        candidates = results[:top_k]
        chunks = [r.chunk for r in candidates]
        
        # Rerank
        reranked = self.reranker.rerank(query, chunks, top_k)
        
        # Update results with rerank scores
        rerank_dict = {chunk.chunk_id: score for chunk, score in reranked}
        
        for result in candidates:
            chunk_id = result.chunk.chunk_id
            if chunk_id in rerank_dict:
                result.rerank_score = rerank_dict[chunk_id]
                # Combine rerank score with hybrid score
                result.final_score = 0.6 * result.rerank_score + 0.4 * result.hybrid_score
        
        # Re-sort by final score
        candidates.sort(key=lambda x: x.final_score, reverse=True)
        
        # Combine reranked candidates with remaining results
        remaining = results[top_k:]
        return candidates + remaining
    
    def _finalize_results(self, results: List[RetrievalResult], k: int) -> List[RetrievalResult]:
        """Finalize results with proper ranking"""
        
        # Take top k results
        final_results = results[:k]
        
        # Update ranks
        for i, result in enumerate(final_results):
            result.rank = i + 1
        
        return final_results
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get retrieval system statistics"""
        stats = {
            'dense_retrieval': self.faiss_index.get_statistics() if self.faiss_index else {},
            'sparse_retrieval': self.bm25_index.get_statistics() if self.bm25_index else {},
            'hybrid_config': {
                'enable_bm25': self.enable_bm25,
                'enable_reranker': self.enable_reranker,
                'dense_weight': self.dense_weight,
                'sparse_weight': self.sparse_weight
            }
        }
        return stats

# Convenience class for simple retrieval
class DocumentRetriever:
    """
    Simplified interface for document retrieval
    """
    
    def __init__(self, faiss_index: FAISSIndex, **kwargs):
        """Initialize with FAISS index and optional hybrid features"""
        self.hybrid_retriever = HybridRetriever(faiss_index, **kwargs)
    
    def retrieve(self, query: str, k: int = 8) -> List[Dict[str, Any]]:
        """
        Simple retrieval interface
        
        Args:
            query: Search query
            k: Number of results
            
        Returns:
            List of dictionaries with chunk data and page numbers
        """
        results = self.hybrid_retriever.retrieve(query, k)
        
        # Convert to simple dictionary format
        simple_results = []
        for result in results:
            chunk_dict = {
                'chunk_id': result.chunk.chunk_id,
                'paper_id': result.chunk.paper_id,
                'section_id': result.chunk.section_id,
                'heading': result.chunk.heading,
                'text': result.chunk.text,
                'page_start': result.chunk.page_start,
                'page_end': result.chunk.page_end,
                'pages': result.source_info['pages'],
                'score': result.final_score,
                'rank': result.rank,
                'scores': {
                    'dense': result.dense_score,
                    'sparse': result.sparse_score,
                    'hybrid': result.hybrid_score,
                    'rerank': result.rerank_score
                }
            }
            simple_results.append(chunk_dict)
        
        return simple_results
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get retrieval system statistics"""
        return self.hybrid_retriever.get_statistics()
