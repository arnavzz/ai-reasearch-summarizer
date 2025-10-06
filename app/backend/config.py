"""
Configuration settings for AI Research Summarizer
"""

import os
from typing import List
from pydantic import BaseSettings

class Settings(BaseSettings):
    """Application settings"""
    
    # App settings
    app_name: str = "AI Research Summarizer"
    version: str = "1.0.0"
    debug: bool = False
    
    # Server settings
    host: str = "0.0.0.0"
    port: int = 8000
    
    # Database settings
    database_url: str = "sqlite:///./data/app.db"
    
    # File storage settings
    upload_dir: str = "./uploads"
    data_dir: str = "./data"
    model_dir: str = "./models"
    max_file_size: int = 100 * 1024 * 1024  # 100MB
    allowed_extensions: List[str] = [".pdf"]
    
    # AI/ML settings
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    summarization_model: str = "facebook/bart-large-cnn"
    max_chunk_size: int = 512
    chunk_overlap: int = 50
    
    # FAISS settings
    faiss_index_path: str = "./data/faiss_index"
    vector_dimension: int = 384  # for all-MiniLM-L6-v2
    
    # Generation settings
    max_summary_length: int = 500
    min_summary_length: int = 100
    temperature: float = 0.7
    
    # Logging
    log_level: str = "INFO"
    log_file: str = "./logs/app.log"
    
    class Config:
        env_file = ".env"
        case_sensitive = False

# Global settings instance
settings = Settings()
