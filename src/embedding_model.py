'''
This module contains the embedding model.
'''

import os
# Disable Hugging Face tokenizer parallelism by default
# This prevents warnings and potential deadlocks when the process is forked.
# Hugging Face tokenizers use parallelism by default, but when a process forks
# (which can happen with multiprocessing, some libraries, or system operations),
# the tokenizer's parallel workers can cause deadlocks. For single-process
# applications like this RAG system, disabling parallelism is safe and recommended.
# This must be set before importing any Hugging Face libraries.
os.environ['TOKENIZERS_PARALLELISM'] = 'false'

from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()


class EmbeddingModel:
    """
    A class that encapsulates the embedding model and its configuration.
    Provides read-only access to the model and dimension.
    Reads model configuration from environment variables (.env file).
    """
    
    def __init__(self, model_name=None, dimension=None):
        """
        Initialize the embedding model.
        
        Args:
            model_name (str, optional): The name of the SentenceTransformer model.
                If None, reads from EMBEDDING_MODEL_NAME env var or defaults to 'all-MiniLM-L6-v2'.
            dimension (int, optional): The dimension of the embeddings produced by the model.
                If None, reads from EMBEDDING_DIMENSION env var or auto-detects from model.
        """
        # Get model name from environment variable or use default
        if model_name is None:
            model_name = os.getenv('EMBEDDING_MODEL_NAME', 'all-MiniLM-L6-v2')
        
        # Get dimension from environment variable or auto-detect
        if dimension is None:
            dimension_str = os.getenv('EMBEDDING_DIMENSION')
            if dimension_str:
                dimension = int(dimension_str)
            else:
                # Will be auto-detected after model creation
                dimension = None
        
        # Create the model
        try:
            self._model = SentenceTransformer(model_name)
            self._model_name = model_name
        except Exception as e:
            raise RuntimeError(f"Failed to load embedding model '{model_name}': {e}")
        
        # Auto-detect dimension if not provided
        if dimension is None:
            try:
                # Get dimension by encoding a test string (very fast, single word)
                test_embedding = self._model.encode(['test'], convert_to_numpy=True)
                dimension = test_embedding.shape[1]
            except Exception as e:
                raise RuntimeError(f"Failed to auto-detect embedding dimension: {e}")
        
        self._dimension = dimension
    
    @property
    def model(self):
        """
        Get the SentenceTransformer model instance.
        
        Returns:
            SentenceTransformer: The embedding model.
        """
        return self._model
    
    @property
    def dimension(self):
        """
        Get the dimension of embeddings produced by the model.
        
        Returns:
            int: The embedding dimension.
        """
        return self._dimension
    
    @property
    def model_name(self):
        """
        Get the name of the embedding model.
        
        Returns:
            str: The model name.
        """
        return self._model_name


# Singleton instance (private)
_embedding_model = None


def get_embedding_model():
    """
    Get or create the singleton embedding model instance.
    This ensures the model is only loaded once, saving memory.
    
    Returns:
        EmbeddingModel: The singleton embedding model instance.
    """
    global _embedding_model
    if _embedding_model is None:
        _embedding_model = EmbeddingModel()
    return _embedding_model


# Create singleton instance at module level for convenience and backward compatibility
_embedding_model = get_embedding_model()
model = _embedding_model.model
dimension = _embedding_model.dimension
