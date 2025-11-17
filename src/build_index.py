'''
This code:
1) loads document
2) chunks text (20+ chunks)
3) generates embeddings for all chunks
4) saves embeddings + chunks to storage (file, database, or in-memory)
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

import json
import nltk
import uuid
import re
import sys
import torch
import faiss
import numpy as np
from datetime import datetime, UTC
from embedding_model import model


def clean_text_for_tokenization(text):
    """
    Conservative text cleaning that preserves paragraph structure.

    This function cleans the text for tokenization by replacing escaped quotes, 
    normalizing multiple spaces/tabs to single space, normalizing multiple newlines to double newline, 
    and stripping leading/trailing whitespace.

    Args:
        text (str): The raw text to clean.

    Returns:
        str: The cleaned text.
    """
    # Replace escaped quotes (safe)
    text = text.replace('\\"', '"')
    text = text.replace("\\'", "'")
    
    # Normalize multiple spaces/tabs to single space (but preserve newlines)
    text = re.sub(r'[ \t]+', ' ', text)  # Only spaces/tabs, not newlines
    
    # Normalize multiple newlines to double newline (preserve paragraph breaks)
    text = re.sub(r'\n{3,}', '\n\n', text)  # 3+ newlines -> 2 newlines
    
    # Strip leading/trailing whitespace
    text = text.strip()
    
    return text

# for chunking, use a function and add metadata like: 
def fixed_size_chunking(text, max_tokens):
    """
    This function chunks the text into fixed size chunks.

    Args:
        text (str): The raw text to chunk.
        max_tokens (int): The maximum number of tokens per chunk.

    Returns:
        list: A list of chunks.
    """
    words = text.split()
    chunks = []
    current_chunk = []
    current_tokens = 0

    for word in words:
        current_tokens += len(word.split())
        if current_tokens <= max_tokens:
            current_chunk.append(word)
        else:
            chunks.append(' '.join(current_chunk))
            current_chunk = [word]
            current_tokens = len(word.split())

    # Append the last chunk
    if current_chunk:
        chunks.append(' '.join(current_chunk))
    return chunks

def sliding_window_chunking(text, chunk_size, overlap_size):
    """
    This function chunks the text into sliding window chunks.

    Args:
        text (str): The raw text to chunk.
        chunk_size (int): The size of each chunk.
        overlap_size (int): The size of the overlap between chunks.

    Returns:
        list: A list of chunks.
    """
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunks.append(' '.join(words[start:end]))
        start += chunk_size - overlap_size
    return chunks


def create_chunks_with_metadata(document_id, document_text, chunk_fn):
    """
    This function creates chunks with metadata.

    Args:
        document_id (str): The id of the document.
        document_text (str): The raw text of the document.
        chunk_fn (function): The function to chunk the text.

    Returns:
        list: A list of chunks with metadata.
    """
    chunks = chunk_fn(document_text)
    chunk_objects = []   
    for idx, chunk_text in enumerate(chunks):
        chunk_obj = {
            "chunk_id": str(uuid.uuid4()),
            "document_id": document_id,
            "chunk_index": idx,
            "text": chunk_text,
            "char_start": document_text.find(chunk_text),
            "char_end": document_text.find(chunk_text) + len(chunk_text),
            "token_count": len(chunk_text.split()),
            "created_at": datetime.now(UTC).isoformat()
        }
        chunk_objects.append(chunk_obj)
    return chunk_objects

def recursive_splitting(text, max_tokens):
    """
    This function splits the text into chunks by splitting tokens for each paragraph or statement.

    Args:
        text (str): The raw text to split.
        max_tokens (int): The maximum number of tokens per chunk.

    Returns:
        list: A list of chunks.
    """
    # first create chunks by splitting tokens for each paragraph or statement
    try:
        sentences = nltk.sent_tokenize(text)
    except LookupError:
        # punkt not found, download it
        nltk.download('punkt_tab') # if it doesn't work, use nltk.download('punkt')
        sentences = nltk.sent_tokenize(text)
   
    chunks = []
    current_chunk = []
    current_tokens = 0
    # if chunk size is less than max_tokens, append other tokens to reach max_tokens size for each chunk
    for sentence in sentences:
        sentence_tokens = len(sentence.split())
        if current_tokens + sentence_tokens <= max_tokens:
            current_chunk.append(sentence)
            current_tokens += sentence_tokens
        else:
            chunks.append(' '.join(current_chunk))
            current_chunk = [sentence]
            current_tokens = sentence_tokens

    if current_chunk:
        chunks.append(' '.join(current_chunk))
    return chunks

def embed_chunks_local(chunks, batch_size=32, expected_dimension=384):
    """
    This function embeds the chunks using the local model.

    Args:
        chunks (list): A list of chunks.
        batch_size (int): The batch size for the model.
        expected_dimension (int): Expected dimension of embeddings (default: 384 for all-MiniLM-L6-v2).

    Returns:
        list: A list of embeddings.
    
    Raises:
        ValueError: If chunks are empty or embedding dimension mismatch.
        RuntimeError: If model encoding fails.
    """
    if not chunks:
        raise ValueError("Cannot embed empty chunks list")
    
    try:
        texts = [chunk["text"] for chunk in chunks]
    except KeyError as e:
        raise ValueError(f"Chunks must contain 'text' field: {e}")
    
    try:
        # Use GPU if available
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print("Device used:", device)
        model.to(device)
        embeddings = model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=True,
            convert_to_numpy=True,
            device=device
        )
    except Exception as e:
        raise RuntimeError(f"Failed to encode chunks: {e}")
    
    # Verify embedding dimensions
    try:
        embeddings_array = np.array(embeddings)
        if embeddings_array.ndim != 2:
            raise ValueError(f"Embeddings must be 2D array, got {embeddings_array.ndim}D")
        
        actual_dimension = embeddings_array.shape[1]
        if actual_dimension != expected_dimension:
            raise ValueError(
                f"Embedding dimension mismatch: expected {expected_dimension}, "
                f"got {actual_dimension}. Check if embedding model matches."
            )
        
        # Verify all embeddings have the same dimension
        if not np.all(embeddings_array.shape[1] == expected_dimension):
            raise ValueError("Inconsistent embedding dimensions detected")
    except Exception as e:
        raise ValueError(f"Embedding validation failed: {e}")
    
    return embeddings.tolist()

def deduplicate_chunks(chunks):
    """
    This function deduplicates chunks by text content.

    Args:
        chunks (list): A list of chunks.

    Returns:
        list: A list of unique chunks.
    """
    seen = set()
    unique = []
    for chunk in chunks:
        text = chunk.get('text')
        if text not in seen:
            seen.add(text)
            unique.append(chunk)
    return unique

def build_faiss_index(embeddings, dimension=384):
    """
    Build an inner-product (cosine-similarity) FAISS index.
    
    IMPORTANT: Embeddings must be L2-normalized before calling this function.
    Use faiss.normalize_L2() on the numpy array before passing to this function.
    
    Args:
        embeddings (list): A list of L2-normalized embeddings.
        dimension (int): The dimension of the embeddings.
    
    Returns:
        faiss.Index: A FAISS index.
    """
    # Convert to numpy array
    embeddings_array = np.array(embeddings, dtype='float32')
    
    # Verify array shape
    if embeddings_array.ndim != 2:
        raise ValueError(f"Embeddings must be 2D array, got {embeddings_array.ndim}D")
    
    # Verify dimension matches expected
    actual_dimension = embeddings_array.shape[1]
    if actual_dimension != dimension:
        raise ValueError(
            f"Dimension mismatch: expected {dimension}, got {actual_dimension}. "
            f"Check if embeddings match the index dimension."
        )
    
    # Verify normalization (optional safety check)
    norms = np.linalg.norm(embeddings_array, axis=1)
    if not np.allclose(norms, 1.0):
        raise ValueError(
            "Embeddings must be L2-normalized! "
            f"Found norms in range [{norms.min():.6f}, {norms.max():.6f}]"
        )
    
    # Create index and add normalized vectors
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings_array)
    return index

def save_index(index, path):
    """
    This function saves the FAISS index to a file.

    Args:
        index (faiss.Index): A FAISS index.
        path (str): The path to save the index.
    
    Raises:
        IOError: If the index cannot be saved.
        ValueError: If index is invalid.
    """
    if index is None:
        raise ValueError("Cannot save None index")
    
    try:
        faiss.write_index(index, path)
    except Exception as e:
        raise IOError(f"Failed to save FAISS index to {path}: {e}")


def load_index(path):
    """
    This function loads the FAISS index from a file.

    Args:
        path (str): The path to load the index from.

    Returns:
        faiss.Index: A FAISS index.
    
    Raises:
        FileNotFoundError: If the index file does not exist.
        IOError: If the index cannot be loaded.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"FAISS index file not found: {path}")
    
    try:
        index = faiss.read_index(path)
        return index
    except Exception as e:
        raise IOError(f"Failed to load FAISS index from {path}: {e}")

if __name__ == "__main__":
    try:
        # load document from data/faq_document.txt
        print("\nLoading document from data/faq_document.txt")
        try:
            with open('data/faq_document.txt', 'r', encoding='utf-8') as file:
                raw_text = file.read()
        except FileNotFoundError:
            print("Error: FAQ document not found at 'data/faq_document.txt'")
            sys.exit(1)
        except Exception as e:
            print(f"Error: Failed to read FAQ document: {e}")
            sys.exit(1)
        
        if not raw_text.strip():
            print("Error: FAQ document is empty")
            sys.exit(1)
        
        # clean text before chunking for better sentence tokenization
        cleaned_text = clean_text_for_tokenization(raw_text)
        
        # chunk text
        print("Chunking text")
        # Using recursive_splitting: respects sentence boundaries, better for FAQ/QA contexts
        try:
            chunks = create_chunks_with_metadata(
                document_id="faq_document_v1.0",
                document_text=cleaned_text,
                chunk_fn=lambda text: recursive_splitting(text, max_tokens=50)
            )
            print(f"{len(chunks)} chunks created")
        except Exception as e:
            print(f"Error: Failed to create chunks: {e}")
            sys.exit(1)
        
        if len(chunks) == 0:
            print("Error: No chunks created from document")
            sys.exit(1)
        
        # deduplicate chunks
        original_count = len(chunks)
        chunks = deduplicate_chunks(chunks)
        removed = original_count - len(chunks) 
        if removed > 0:
            print(f"Removed {removed} duplicate chunk(s)")
        print(f"{len(chunks)} chunks after deduplication")
        
        # save chunks to storage
        try:
            with open('data/chunks.json', 'w', encoding='utf-8') as file:
                json.dump(chunks, file, indent=2, ensure_ascii=False)
            print("Chunks saved to data/chunks.json")
        except Exception as e:
            print(f"Error: Failed to save chunks: {e}")
            sys.exit(1)

        # embed chunks
        print("Embedding chunks")
        try:
            embeddings = embed_chunks_local(chunks)
            print(f"{len(embeddings)} embeddings created")
        except Exception as e:
            print(f"Error: Failed to embed chunks: {e}")
            sys.exit(1)

        # Normalize embeddings for FAISS index
        try:
            embeddings_array = np.array(embeddings, dtype='float32')
            faiss.normalize_L2(embeddings_array)
            normalized_embeddings = embeddings_array.tolist()
        except Exception as e:
            print(f"Error: Failed to normalize embeddings: {e}")
            sys.exit(1)

        # save embeddings to storage
        try:
            with open('data/embeddings.json', 'w', encoding='utf-8') as file:
                json.dump(normalized_embeddings, file, indent=2, ensure_ascii=False)
            print("Normalized embeddings saved to data/embeddings.json")
        except Exception as e:
            print(f"Error: Failed to save embeddings: {e}")
            sys.exit(1)

        # build FAISS index
        print("Building FAISS index")
        try:
            index = build_faiss_index(normalized_embeddings)
            # save index to storage
            save_index(index, 'data/index.faiss')
            print("FAISS index saved to data/index.faiss")
        except Exception as e:
            print(f"Error: Failed to build or save FAISS index: {e}")
            sys.exit(1)
        
        print("\n✓ Index building completed successfully!")
        
    except Exception as e:
        print(f"\nUnexpected error: {e}")
        sys.exit(1)
