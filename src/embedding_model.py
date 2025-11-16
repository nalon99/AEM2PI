'''
This module contains the embedding model.
'''

from sentence_transformers import SentenceTransformer


class EmbeddingModel:
    """
    A class that encapsulates the embedding model and its configuration.
    Provides read-only access to the model and dimension.
    """
    
    def __init__(self, model_name='all-MiniLM-L6-v2', dimension=384):
        """
        Initialize the embedding model.
        
        Args:
            model_name (str): The name of the SentenceTransformer model.
            dimension (int): The dimension of the embeddings produced by the model.
        """
        self._model = SentenceTransformer(model_name)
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
