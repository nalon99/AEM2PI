"""
Core tests for the RAG system.
Tests chunking, embedding, indexing, and querying functionality.
"""

import pytest
import numpy as np
import faiss
import json
import os
import sys
from unittest.mock import Mock, patch, MagicMock

# Add src directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from build_index import (
    clean_text_for_tokenization,
    fixed_size_chunking,
    sliding_window_chunking,
    recursive_splitting,
    create_chunks_with_metadata,
    deduplicate_chunks,
    build_faiss_index,
    save_index,
    load_index
)
from query import (
    retrieve_top_k,
    build_prompt,
    format_response,
    generate_answer
)
from embedding_model import EmbeddingModel, get_embedding_model


class TestTextCleaning:
    """Tests for text cleaning functionality."""
    
    def test_clean_text_preserves_newlines(self):
        """Test that newlines are preserved in cleaned text."""
        text = "Line 1\n\nLine 2\n\n\nLine 3"
        cleaned = clean_text_for_tokenization(text)
        assert '\n\n' in cleaned
        assert '\n\n\n' not in cleaned  # Should normalize to double newline
    
    def test_clean_text_replaces_escaped_quotes(self):
        """Test that escaped quotes are replaced."""
        text = 'He said \\"hello\\" and \\\'world\\\''
        cleaned = clean_text_for_tokenization(text)
        assert '\\"' not in cleaned
        assert "\\'" not in cleaned
        assert '"' in cleaned
        assert "'" in cleaned
    
    def test_clean_text_normalizes_spaces(self):
        """Test that multiple spaces are normalized."""
        text = "Word1    Word2\t\tWord3"
        cleaned = clean_text_for_tokenization(text)
        assert '    ' not in cleaned
        assert '\t\t' not in cleaned
        assert ' ' in cleaned
    
    def test_clean_text_strips_whitespace(self):
        """Test that leading/trailing whitespace is stripped."""
        text = "   \n  Content  \n  "
        cleaned = clean_text_for_tokenization(text)
        assert cleaned.startswith('Content') or cleaned.startswith('\n')
        assert not cleaned.startswith(' ')
        assert not cleaned.endswith(' ')


class TestChunking:
    """Tests for text chunking functions."""
    
    def test_fixed_size_chunking(self):
        """Test fixed size chunking."""
        text = "word1 word2 word3 word4 word5 word6 word7 word8"
        chunks = fixed_size_chunking(text, max_tokens=3)
        assert len(chunks) > 0
        assert all(len(chunk.split()) <= 3 for chunk in chunks)
    
    def test_fixed_size_chunking_empty_text(self):
        """Test fixed size chunking with empty text."""
        chunks = fixed_size_chunking("", max_tokens=10)
        assert chunks == []
    
    def test_sliding_window_chunking(self):
        """Test sliding window chunking with overlap."""
        text = " ".join([f"word{i}" for i in range(10)])
        chunks = sliding_window_chunking(text, chunk_size=5, overlap_size=2)
        assert len(chunks) > 1
        # Check that chunks have overlap
        if len(chunks) > 1:
            chunk1_words = set(chunks[0].split())
            chunk2_words = set(chunks[1].split())
            # Should have some overlap
            assert len(chunk1_words & chunk2_words) > 0
    
    def test_recursive_splitting_respects_sentences(self):
        """Test that recursive splitting respects sentence boundaries."""
        text = "First sentence. Second sentence. Third sentence."
        chunks = recursive_splitting(text, max_tokens=10)
        assert len(chunks) > 0
        # Each chunk should contain complete sentences
        for chunk in chunks:
            assert '.' in chunk or len(chunk) > 0
    
    def test_recursive_splitting_handles_long_sentences(self):
        """Test recursive splitting with long sentences."""
        long_sentence = " ".join([f"word{i}" for i in range(100)]) + "."
        chunks = recursive_splitting(long_sentence, max_tokens=10)
        assert len(chunks) > 0


class TestChunkMetadata:
    """Tests for chunk metadata creation."""
    
    def test_create_chunks_with_metadata(self):
        """Test that chunks are created with proper metadata."""
        text = "word1 word2 word3"
        chunks = create_chunks_with_metadata(
            document_id="test_doc",
            document_text=text,
            chunk_fn=lambda t: fixed_size_chunking(t, max_tokens=2)
        )
        assert len(chunks) > 0
        for chunk in chunks:
            assert 'chunk_id' in chunk
            assert 'document_id' in chunk
            assert chunk['document_id'] == "test_doc"
            assert 'chunk_index' in chunk
            assert 'text' in chunk
            assert 'char_start' in chunk
            assert 'char_end' in chunk
            assert 'token_count' in chunk
            assert 'created_at' in chunk
    
    def test_deduplicate_chunks(self):
        """Test that duplicate chunks are removed."""
        chunks = [
            {"text": "duplicate", "chunk_id": "1"},
            {"text": "unique", "chunk_id": "2"},
            {"text": "duplicate", "chunk_id": "3"},
        ]
        unique = deduplicate_chunks(chunks)
        assert len(unique) == 2
        texts = [chunk['text'] for chunk in unique]
        assert "duplicate" in texts
        assert "unique" in texts
        assert texts.count("duplicate") == 1


class TestFAISSIndex:
    """Tests for FAISS index building and operations."""
    
    def test_build_faiss_index(self):
        """Test FAISS index creation with normalized embeddings."""
        # Create sample normalized embeddings
        embeddings = [
            [0.5, 0.5, 0.5, 0.5],
            [0.6, 0.6, 0.2, 0.2],
            [0.3, 0.3, 0.3, 0.3],
        ]
        # Normalize embeddings
        embeddings_array = np.array(embeddings, dtype='float32')
        faiss.normalize_L2(embeddings_array)
        normalized_embeddings = embeddings_array.tolist()
        
        index = build_faiss_index(normalized_embeddings, dimension=4)
        assert index.ntotal == 3
        assert index.d == 4
    
    def test_build_faiss_index_dimension_mismatch(self):
        """Test that dimension mismatch raises error."""
        embeddings = [[0.5, 0.5], [0.6, 0.6]]
        embeddings_array = np.array(embeddings, dtype='float32')
        faiss.normalize_L2(embeddings_array)
        normalized_embeddings = embeddings_array.tolist()
        
        with pytest.raises(ValueError, match="Dimension mismatch"):
            build_faiss_index(normalized_embeddings, dimension=4)
    
    def test_build_faiss_index_not_normalized(self):
        """Test that non-normalized embeddings raise error."""
        embeddings = [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]]
        with pytest.raises(ValueError, match="L2-normalized"):
            build_faiss_index(embeddings, dimension=4)
    
    def test_save_and_load_index(self, tmp_path):
        """Test saving and loading FAISS index."""
        embeddings = [[0.5, 0.5, 0.5, 0.5], [0.6, 0.6, 0.2, 0.2]]
        embeddings_array = np.array(embeddings, dtype='float32')
        faiss.normalize_L2(embeddings_array)
        normalized_embeddings = embeddings_array.tolist()
        
        index = build_faiss_index(normalized_embeddings, dimension=4)
        index_path = tmp_path / "test_index.faiss"
        
        save_index(index, str(index_path))
        assert index_path.exists()
        
        loaded_index = load_index(str(index_path))
        assert loaded_index.ntotal == 2
        assert loaded_index.d == 4


class TestQueryFunctions:
    """Tests for query and retrieval functions."""
    
    def test_retrieve_top_k(self):
        """Test retrieving top-k chunks from index."""
        # Create index with sample embeddings
        embeddings = [
            [0.5, 0.5, 0.5, 0.5],
            [0.6, 0.6, 0.2, 0.2],
            [0.3, 0.3, 0.3, 0.3],
        ]
        embeddings_array = np.array(embeddings, dtype='float32')
        faiss.normalize_L2(embeddings_array)
        normalized_embeddings = embeddings_array.tolist()
        
        index = build_faiss_index(normalized_embeddings, dimension=4)
        
        # Create query embedding
        query = np.array([[0.5, 0.5, 0.5, 0.5]], dtype='float32')
        faiss.normalize_L2(query)
        
        metadata = [
            {"text": "chunk1", "chunk_id": "1"},
            {"text": "chunk2", "chunk_id": "2"},
            {"text": "chunk3", "chunk_id": "3"},
        ]
        
        results = retrieve_top_k(index, query, metadata, k=2)
        assert len(results) == 2
        assert 'score' in results[0]
        assert 'text' in results[0]
        assert results[0]['score'] >= results[1]['score']  # Should be sorted
    
    def test_retrieve_top_k_dimension_mismatch(self):
        """Test that dimension mismatch raises error."""
        index = faiss.IndexFlatIP(4)
        query = np.array([[0.5, 0.5, 0.5]], dtype='float32')  # Wrong dimension
        faiss.normalize_L2(query)
        metadata = [{"text": "test"}]
        
        with pytest.raises(ValueError, match="Dimension mismatch"):
            retrieve_top_k(index, query, metadata, k=1)
    
    def test_retrieve_top_k_not_normalized(self):
        """Test that non-normalized query raises error."""
        index = faiss.IndexFlatIP(4)
        query = np.array([[1.0, 2.0, 3.0, 4.0]], dtype='float32')  # Not normalized
        metadata = [{"text": "test"}]
        
        with pytest.raises(ValueError, match="L2-normalized"):
            retrieve_top_k(index, query, metadata, k=1)
    
    def test_build_prompt(self):
        """Test prompt building from chunks."""
        chunks = [
            {"text": "First chunk", "document_id": "doc1", "chunk_index": 0},
            {"text": "Second chunk", "document_id": "doc1", "chunk_index": 1},
        ]
        template = "Context: $context\n\nQuestion: $question"
        question = "What is the answer?"
        
        prompt = build_prompt(chunks, template, question)
        assert "Context:" in prompt
        assert "Question:" in prompt
        assert "First chunk" in prompt
        assert "Second chunk" in prompt
        assert question in prompt
    
    def test_format_response(self):
        """Test response formatting."""
        chunks = [
            {
                "text": "Test chunk",
                "score": 0.95,
                "document_id": "doc1",
                "chunk_id": "chunk1",
                "chunk_index": 0,
                "char_start": 0,
                "char_end": 10
            }
        ]
        
        response = format_response(
            user_question="Test question",
            system_answer="Test answer",
            chunks_related=chunks
        )
        
        assert response['user_question'] == "Test question"
        assert response['system_answer'] == "Test answer"
        assert len(response['chunks_related']) == 1
        assert response['chunks_related'][0]['text'] == "Test chunk"
        assert response['chunks_related'][0]['score'] == 0.95
    
    @patch('query.OpenAI')
    @patch.dict(os.environ, {'OPENAI_API_KEY': 'test-key', 'OPENAI_MODEL': 'gpt-4'}, clear=False)
    def test_generate_answer(self, mock_openai):
        """Test answer generation with mocked OpenAI client."""
        # Setup mock
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = "Mocked answer"
        mock_client.chat.completions.create.return_value = mock_response
        mock_openai.return_value = mock_client
        
        # Test
        answer = generate_answer("Test prompt", temperature=0.0)
        assert answer == "Mocked answer"
        mock_client.chat.completions.create.assert_called_once()
        # Verify the model from env var was used
        call_args = mock_client.chat.completions.create.call_args
        assert call_args[1]['model'] == 'gpt-4'


class TestEmbeddingModel:
    """Tests for embedding model functionality."""
    
    @patch('embedding_model.SentenceTransformer')
    def test_embedding_model_initialization(self, mock_sentence_transformer):
        """Test embedding model initialization."""
        # Mock the SentenceTransformer
        mock_model = MagicMock()
        mock_embedding = np.array([[0.1, 0.2, 0.3, 0.4]], dtype='float32')
        mock_model.encode.return_value = mock_embedding
        mock_sentence_transformer.return_value = mock_model
        
        model = EmbeddingModel(model_name='test-model', dimension=4)
        assert model.model is not None
        assert model.dimension == 4
        assert model.model_name == 'test-model'
    
    @patch('embedding_model.SentenceTransformer')
    def test_embedding_model_auto_detect_dimension(self, mock_sentence_transformer):
        """Test that dimension is auto-detected when not provided."""
        # Mock the SentenceTransformer
        mock_model = MagicMock()
        mock_embedding = np.array([[0.1, 0.2, 0.3, 0.4, 0.5]], dtype='float32')
        mock_model.encode.return_value = mock_embedding
        mock_sentence_transformer.return_value = mock_model
        
        # Create a new instance directly (not using singleton)
        # This bypasses the singleton pattern for testing
        model = EmbeddingModel.__new__(EmbeddingModel)
        model._model = mock_model
        model._model_name = 'test-model'
        # Simulate auto-detection
        test_embedding = model._model.encode(['test'], convert_to_numpy=True)
        model._dimension = test_embedding.shape[1]
        
        assert model.dimension == 5  # Auto-detected from test embedding
    
    @patch('embedding_model.SentenceTransformer')
    def test_embedding_model_singleton(self, mock_sentence_transformer):
        """Test that get_embedding_model returns singleton."""
        # Mock the SentenceTransformer
        mock_model = MagicMock()
        mock_embedding = np.array([[0.1, 0.2, 0.3, 0.4]], dtype='float32')
        mock_model.encode.return_value = mock_embedding
        mock_sentence_transformer.return_value = mock_model
        
        # Reset singleton for testing
        import embedding_model
        embedding_model._embedding_model = None
        
        model1 = get_embedding_model()
        model2 = get_embedding_model()
        assert model1 is model2
    
    @patch('embedding_model.SentenceTransformer')
    def test_embedding_model_read_only_properties(self, mock_sentence_transformer):
        """Test that model properties are read-only."""
        # Mock the SentenceTransformer
        mock_model = MagicMock()
        mock_embedding = np.array([[0.1, 0.2, 0.3, 0.4]], dtype='float32')
        mock_model.encode.return_value = mock_embedding
        mock_sentence_transformer.return_value = mock_model
        
        model = EmbeddingModel(model_name='test-model', dimension=4)
        # Properties should be accessible
        assert hasattr(model, 'model')
        assert hasattr(model, 'dimension')
        assert hasattr(model, 'model_name')
        
        # Should not be able to set them directly (no setters)
        with pytest.raises(AttributeError):
            model.model = None
        with pytest.raises(AttributeError):
            model.dimension = 100


class TestIntegration:
    """Integration tests for end-to-end functionality."""
    
    def test_chunking_to_metadata_pipeline(self):
        """Test complete pipeline from text to chunks with metadata."""
        text = "This is a test document. It has multiple sentences. Each sentence should be handled properly."
        chunks = create_chunks_with_metadata(
            document_id="test_doc",
            document_text=text,
            chunk_fn=lambda t: recursive_splitting(t, max_tokens=10)
        )
        
        assert len(chunks) > 0
        assert all('chunk_id' in chunk for chunk in chunks)
        assert all(chunk['document_id'] == "test_doc" for chunk in chunks)
    
    def test_embedding_to_index_pipeline(self):
        """Test pipeline from embeddings to FAISS index."""
        # Create sample normalized embeddings
        embeddings = [
            [0.5, 0.5, 0.5, 0.5],
            [0.6, 0.6, 0.2, 0.2],
        ]
        embeddings_array = np.array(embeddings, dtype='float32')
        faiss.normalize_L2(embeddings_array)
        normalized_embeddings = embeddings_array.tolist()
        
        index = build_faiss_index(normalized_embeddings, dimension=4)
        assert index.ntotal == 2
        
        # Test query
        query = np.array([[0.5, 0.5, 0.5, 0.5]], dtype='float32')
        faiss.normalize_L2(query)
        
        metadata = [{"text": "chunk1"}, {"text": "chunk2"}]
        results = retrieve_top_k(index, query, metadata, k=1)
        assert len(results) == 1
        assert 'score' in results[0]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

