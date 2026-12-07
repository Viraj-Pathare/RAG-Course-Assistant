import pytest
from fastapi.testclient import TestClient
from unittest.mock import patch
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from ingest import split_into_chunks
from query import rrf
from main import app

def test_chunking_overlap():
    text = "This is sentence one. This is sentence two. This is sentence three."
    chunks = split_into_chunks(text, chunk_size=5, overlap=2)
    assert chunks[0].endswith("one.")
    assert "one." in chunks[1]

def test_rrf_ranking():
    dense = ["docA", "docB", "docC"]
    bm25 = ["docC", "docA", "docD"]
    fused = rrf(dense, bm25)
    assert fused[0] == "docA"

@patch("os.path.exists")
def test_lifespan_missing_index(mock_exists):
    mock_exists.return_value = False
    with pytest.raises(RuntimeError, match="Indexes not found"):
        with TestClient(app):
            pass

@patch("os.path.exists")
@patch("main.load_models")
def test_health_endpoint_success(mock_load, mock_exists):
    mock_exists.return_value = True
    mock_load.return_value = None
    with TestClient(app) as client:
        response = client.get("/health")
        assert response.status_code == 200

@patch("os.path.exists")
@patch("main.load_models")
@patch("main.stream_ask")
def test_query_sse_formatting(mock_stream_ask, mock_load, mock_exists):
    mock_exists.return_value = True
    mock_load.return_value = None
    async def mock_generator(query):
        yield {"type": "sources", "data": [], "metrics": {"retrieval_ms": 10, "rerank_ms": 20}}
        yield {"type": "text", "data": "Hello"}
    mock_stream_ask.return_value = mock_generator("test")
    with TestClient(app) as client:
        response = client.post("/api/v1/query", json={"question": "test"})
        assert response.status_code == 200
        assert "data: " in response.text
        assert '"type": "text"' in response.text