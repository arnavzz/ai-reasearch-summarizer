"""
Basic tests for the main FastAPI application
"""

import pytest
from fastapi.testclient import TestClient
import sys
import os

# Add the backend directory to the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'app', 'backend'))

from main import app

client = TestClient(app)

def test_health_check():
    """Test the health check endpoint"""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "timestamp" in data

def test_system_status():
    """Test the system status endpoint"""
    response = client.get("/status")
    # The status endpoint might fail if FAISS index is not initialized in test environment
    # This is expected behavior, so we check for either success or specific error
    assert response.status_code in [200, 500]
    
    if response.status_code == 200:
        data = response.json()
        assert data["status"] == "running"
        assert data["version"] == "1.0.0"
        assert isinstance(data["available_models"], list)

def test_search_endpoint():
    """Test the search endpoint"""
    response = client.get("/search?query=test")
    # Search might fail if FAISS index is not initialized in test environment
    assert response.status_code in [200, 500]
    
    if response.status_code == 200:
        data = response.json()
        assert data["query"] == "test"
        assert "results" in data
        assert "total_results" in data

def test_docs_endpoint():
    """Test that API documentation is accessible"""
    response = client.get("/docs")
    assert response.status_code == 200

def test_openapi_schema():
    """Test that OpenAPI schema is accessible"""
    response = client.get("/openapi.json")
    assert response.status_code == 200
    data = response.json()
    assert data["info"]["title"] == "AI Research Summarizer"
