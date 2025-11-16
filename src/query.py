'''
This code:
1) accepts user question as input
2) converts question to embedding
3) performs vector search (k-NN/ANN/Range/Hybrid)
4) retrieves relevant chunks
5) generates answer using LLM
6) returns JSON with user_question, system_answer, chunks_related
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
import faiss
import numpy as np
from dotenv import load_dotenv
from openai import OpenAI
from embedding_model import model, dimension
from build_index import load_index
from string import Template

load_dotenv(override=True, dotenv_path='.env')

def retrieve_top_k(index, normalized_query_embedding, metadata, k=5): 
    """
    This function retrieves the top-k chunks and their metadata from the index.

    Args:
        index (faiss.Index): A FAISS index.
        normalized_query_embedding (np.array): The embedding of the query. 
        It must be normalized before calling this function. It must be a 2D numpy array.
        metadata (list): The metadata of the chunks.
        k (int): The number of chunks to retrieve.

    Returns:
        list: The top-k chunks and their metadata.
    """
    # Verify query embedding shape and dimension
    if normalized_query_embedding.ndim != 2:
        raise ValueError(
            f"Query embedding must be 2D array, got {normalized_query_embedding.ndim}D. "
            f"Use reshape(1, -1) if needed."
        )
    
    if normalized_query_embedding.shape[0] != 1:
        raise ValueError(
            f"Query embedding must have shape (1, dimension), got {normalized_query_embedding.shape}"
        )
    
    # Verify dimension matches index
    query_dim = normalized_query_embedding.shape[1]
    index_dim = index.d
    if query_dim != index_dim:
        raise ValueError(
            f"Dimension mismatch: query embedding has dimension {query_dim}, "
            f"but index expects {index_dim}. Check if query model matches index model."
        )
    
    # Verify normalization
    query_norm = np.linalg.norm(normalized_query_embedding)
    if not np.isclose(query_norm, 1.0, rtol=1e-5):
        raise ValueError(
            f"Query embedding must be L2-normalized! Found norm: {query_norm:.6f}"
        )
    
    D, I = index.search(normalized_query_embedding, k)
    results = []
    for score, idx in zip(D[0], I[0]):
        entry = metadata[idx].copy()
        entry['score'] = float(score)
        results.append(entry)
    return results

def build_prompt(chunks, template_str, question):
    """
    Build the prompt for the LLM.
    Args:
        chunks (list): The chunks to use for the prompt.
        template_str (str): The template string to use for the prompt.
        question (str): The user question to use for the prompt.

    Returns:
        str: The prompt for the LLM.
    
    Raises:
        ValueError: If chunks are empty, template is invalid, or question is empty.
    """
    if not chunks:
        raise ValueError("Cannot build prompt with empty chunks list")
    
    if not template_str or not template_str.strip():
        raise ValueError("Template string cannot be empty")
    
    if not question or not question.strip():
        raise ValueError("Question cannot be empty")
    
    try:
        tpl = Template(template_str)
        sources = []
        for i, chunk in enumerate(chunks, start=1):
            # Use document_id and chunk_index as source identifier
            source_id = f"{chunk.get('document_id', 'unknown')}#{chunk.get('chunk_index', i-1)}"
            sources.append(f"{i}. [source: {source_id}] \"{chunk.get('text', '')}\"")
        context = '\n'.join(sources)
        return tpl.substitute(context=context, question=question)
    except KeyError as e:
        raise ValueError(f"Template missing required variable: {e}")
    except Exception as e:
        raise ValueError(f"Failed to build prompt: {e}")

def generate_answer(prompt_text, temperature=0.0):
    """
    Generate an answer using the LLM.
    Args:
        prompt_text (str): The prompt text to use for the answer.
        temperature (float): The temperature to use for the answer.

    Returns:
        str: The answer from the LLM.
    
    Raises:
        ValueError: If API key is missing or prompt is empty.
        RuntimeError: If API call fails.
    """
    if not prompt_text or not prompt_text.strip():
        raise ValueError("Prompt text cannot be empty")
    
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY environment variable is not set")
    
    model = os.getenv("OPENAI_MODEL", "gpt-4.1-nano")
    
    try:
        use_openrouter = os.getenv("USE_OPEN_ROUTER", "False").upper() == "TRUE"
        if use_openrouter:
            client = OpenAI(api_key=api_key, base_url="https://openrouter.ai/api/v1")
        else:
            client = OpenAI(api_key=api_key)

        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "system", "content": prompt_text}],
            temperature=temperature
        )
        
        if not resp.choices or not resp.choices[0].message.content:
            raise RuntimeError("Empty response from LLM")
        
        return resp.choices[0].message.content
    except Exception as e:
        raise RuntimeError(f"Failed to generate answer from LLM: {e}")

def format_response(user_question, system_answer, chunks_related):
    """
    Format the query response as structured JSON.
    
    Args:
        user_question (str): The user's question.
        system_answer (str): The system's generated answer.
        chunks_related (list): List of relevant chunks with metadata.
    
    Returns:
        dict: Structured JSON response with user_question, system_answer, and chunks_related.
    """
    # Format chunks_related to include only relevant fields for transparency
    formatted_chunks = []
    for chunk in chunks_related:
        formatted_chunk = {
            "text": chunk.get("text", ""),
            "score": chunk.get("score", 0.0),
            "document_id": chunk.get("document_id", ""),
            "chunk_id": chunk.get("chunk_id", ""),
            "chunk_index": chunk.get("chunk_index", -1),
            "char_start": chunk.get("char_start", -1),
            "char_end": chunk.get("char_end", -1)
        }
        formatted_chunks.append(formatted_chunk)
    
    return {
        "user_question": user_question,
        "system_answer": system_answer,
        "chunks_related": formatted_chunks
    }

if __name__ == "__main__":
    import sys
    
    try:
        print("Querying the index")
        
        # Load embeddings
        print("Loading embeddings from data/embeddings.json")
        try:
            with open('data/embeddings.json', 'r', encoding='utf-8') as file:
                embeddings = json.load(file)
            print(f"{len(embeddings)} embeddings loaded")
        except FileNotFoundError:
            print("Error: embeddings.json not found. Please run build_index.py first.")
            sys.exit(1)
        except json.JSONDecodeError as e:
            print(f"Error: Invalid JSON in embeddings.json: {e}")
            sys.exit(1)
        except Exception as e:
            print(f"Error: Failed to load embeddings: {e}")
            sys.exit(1)
        
        # Load chunks
        print("Loading chunks from data/chunks.json")
        try:
            with open('data/chunks.json', 'r', encoding='utf-8') as file:
                chunks = json.load(file)
            print(f"{len(chunks)} chunks loaded")
        except FileNotFoundError:
            print("Error: chunks.json not found. Please run build_index.py first.")
            sys.exit(1)
        except json.JSONDecodeError as e:
            print(f"Error: Invalid JSON in chunks.json: {e}")
            sys.exit(1)
        except Exception as e:
            print(f"Error: Failed to load chunks: {e}")
            sys.exit(1)

        # get user input
        try:
            user_question = input("Enter your question: ").strip()
            if not user_question:
                print("Error: Question cannot be empty")
                sys.exit(1)
            print(f"User question: {user_question}")
        except (EOFError, KeyboardInterrupt):
            print("\nOperation cancelled by user")
            sys.exit(1)

        # convert user question to embedding
        try:
            user_question_embedding = model.encode(user_question)
        except Exception as e:
            print(f"Error: Failed to encode user question: {e}")
            sys.exit(1)
        
        # Verify embedding dimension matches expected
        expected_dimension = dimension
        user_question_embedding = np.array(user_question_embedding)
        if user_question_embedding.ndim == 1:
            actual_dimension = user_question_embedding.shape[0]
        else:
            actual_dimension = user_question_embedding.shape[1]
        
        if actual_dimension != expected_dimension:
            print(f"Error: Query embedding dimension mismatch: expected {expected_dimension}, "
                  f"got {actual_dimension}. Check if query model matches index model.")
            sys.exit(1)
        
        # Verify loaded embeddings have consistent dimensions
        if embeddings:
            loaded_emb_dim = len(embeddings[0]) if isinstance(embeddings[0], list) else embeddings[0].shape[0]
            if loaded_emb_dim != expected_dimension:
                print(f"Error: Loaded embeddings dimension mismatch: expected {expected_dimension}, "
                      f"got {loaded_emb_dim}. Index may be incompatible.")
                sys.exit(1)
            if len(embeddings) != len(chunks):
                print(f"Error: Embeddings and chunks count mismatch: {len(embeddings)} embeddings "
                      f"vs {len(chunks)} chunks")
                sys.exit(1)
        
        # perform vector search
        try:
            # normalize vectors before calculating cosine similarity
            user_question_embedding = user_question_embedding.reshape(1, -1).astype('float32')
            faiss.normalize_L2(user_question_embedding)
            
            index = load_index('data/index.faiss')
            top_k = retrieve_top_k(index, user_question_embedding, chunks, k=5)
        except FileNotFoundError as e:
            print(f"Error: {e}. Please run build_index.py first.")
            sys.exit(1)
        except Exception as e:
            print(f"Error: Failed to retrieve chunks: {e}")
            sys.exit(1)
        
        # build prompt
        try:
            with open('data/prompt_template.txt', 'r', encoding='utf-8') as file:
                template_str = file.read()
            prompt = build_prompt(top_k, template_str, user_question)
        except FileNotFoundError:
            print("Error: prompt_template.txt not found")
            sys.exit(1)
        except Exception as e:
            print(f"Error: Failed to build prompt: {e}")
            sys.exit(1)
        
        # Generate answer
        print("Generating answer...")
        try:
            system_answer = generate_answer(prompt)
        except ValueError as e:
            print(f"Error: {e}")
            sys.exit(1)
        except Exception as e:
            print(f"Error: Failed to generate answer: {e}")
            sys.exit(1)
        
        # Format response as structured JSON
        response = format_response(user_question, system_answer, top_k)
        
        # Print response for visibility
        print("\n" + "="*60)
        print("QUERY RESPONSE")
        print("="*60)
        print(f"User Question: {response['user_question']}")
        print(f"\nSystem Answer: {response['system_answer']}")
        print(f"\nChunks Related ({len(response['chunks_related'])} chunks):")
        for i, chunk in enumerate(response['chunks_related'], 1):
            print(f"  {i}. Score: {chunk['score']:.4f} | Chunk Index: {chunk['chunk_index']}")
            print(f"     Text: {chunk['text'][:100]}...")
        print("="*60)
        
        # Save response to JSON file
        output_file = 'outputs/sample_queries.json'
        
        # Load existing queries if file exists, otherwise start with empty list
        try:
            with open(output_file, 'r', encoding='utf-8') as file:
                existing_queries = json.load(file)
                if not isinstance(existing_queries, list):
                    existing_queries = []
        except (FileNotFoundError, json.JSONDecodeError):
            existing_queries = []
        
        # Append new response
        existing_queries.append(response)
        
        # Save updated queries
        try:
            os.makedirs('outputs', exist_ok=True)
            with open(output_file, 'w', encoding='utf-8') as file:
                json.dump(existing_queries, file, indent=2, ensure_ascii=False)
            print(f"\nResponse saved to {output_file}")
            print(f"Total queries in file: {len(existing_queries)}")
        except Exception as e:
            print(f"Warning: Failed to save response to file: {e}")
        
        print("\n✓ Query completed successfully!")
        
    except KeyboardInterrupt:
        print("\n\nOperation cancelled by user")
        sys.exit(1)
    except Exception as e:
        print(f"\nUnexpected error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)