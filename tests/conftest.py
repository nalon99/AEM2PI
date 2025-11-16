"""
Pytest configuration and shared fixtures.
"""

import pytest
import numpy as np
import faiss
import os
import sys
import tempfile
import shutil

# Add src directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))


@pytest.fixture
def sample_text():
    """Sample text for testing chunking functions."""
    return """This is a test document. It contains multiple sentences.
    
Each sentence should be handled properly. The document has paragraphs.

Some paragraphs have multiple sentences. Others might be shorter."""


@pytest.fixture
def sample_chunks():
    """Sample chunks with metadata for testing."""
    return [
        {
            "chunk_id": "chunk-1",
            "document_id": "test-doc",
            "chunk_index": 0,
            "text": "First chunk text",
            "char_start": 0,
            "char_end": 15,
            "token_count": 3,
            "created_at": "2024-01-01T00:00:00Z"
        },
        {
            "chunk_id": "chunk-2",
            "document_id": "test-doc",
            "chunk_index": 1,
            "text": "Second chunk text",
            "char_start": 16,
            "char_end": 32,
            "token_count": 3,
            "created_at": "2024-01-01T00:00:01Z"
        }
    ]


@pytest.fixture
def sample_normalized_embeddings():
    """Sample normalized embeddings for testing."""
    embeddings = np.array([
        [0.5, 0.5, 0.5, 0.5],
        [0.6, 0.6, 0.2, 0.2],
        [0.3, 0.3, 0.3, 0.3],
    ], dtype='float32')
    faiss.normalize_L2(embeddings)
    return embeddings.tolist()


@pytest.fixture
def sample_faiss_index(sample_normalized_embeddings):
    """Sample FAISS index for testing."""
    from build_index import build_faiss_index
    return build_faiss_index(sample_normalized_embeddings, dimension=4)


@pytest.fixture
def temp_dir():
    """Temporary directory for test files."""
    temp_path = tempfile.mkdtemp()
    yield temp_path
    shutil.rmtree(temp_path)


@pytest.fixture(autouse=True)
def set_tokenizers_parallelism():
    """Set tokenizers parallelism for all tests."""
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    yield
    # Cleanup if needed
    if 'TOKENIZERS_PARALLELISM' in os.environ:
        del os.environ['TOKENIZERS_PARALLELISM']

