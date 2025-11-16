'''
This code:
1) accepts user question as input
2) converts question to embedding
3) performs vector search (k-NN/ANN/Range/Hybrid)
4) retrieves relevant chunks
5) generates answer using LLM
6) returns JSON with user_question, system_answer, chunks_related
'''
import json
import faiss
import numpy as np
import os
from dotenv import load_dotenv
from openai import OpenAI
from embedding_model import model, dimension
from build_index import load_index
from string import Template

load_dotenv()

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
    """
    tpl = Template(template_str)
    sources = []
    for i, chunk in enumerate(chunks, start=1):
        sources.append(f"{i}. [source: {chunk.get('source')}] \"{chunk.get('text')}\"")
    context = '\n'.join(sources)
    return tpl.substitute(context=context, question=question)

def generate_answer(prompt_text, model='gpt-4', temperature=0.0):
    """
    Generate an answer using the LLM.
    Args:
        prompt_text (str): The prompt text to use for the answer.
        model (str): The model to use for the answer.
        temperature (float): The temperature to use for the answer.

    Returns:
        str: The answer from the LLM.
    """
    use_openrouter = os.getenv("USE_OPEN_ROUTER", "False").upper() == "TRUE"
    if use_openrouter:
        client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"),
                                base_url="https://openrouter.ai/api/v1")
    else:
        client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "system", "content": prompt_text}],
        temperature=temperature
    )
    return resp.choices[0].message.content

if __name__ == "__main__":
    print("Querying the index")
    print("Loading embeddings from data/embeddings.json")
    with open('data/embeddings.json', 'r', encoding='utf-8') as file:
        embeddings = json.load(file)
    print(f"{len(embeddings)} embeddings loaded")
    print("Loading chunks from data/chunks.json")
    with open('data/chunks.json', 'r', encoding='utf-8') as file:
        chunks = json.load(file)
    print(f"{len(chunks)} chunks loaded")

    # get user input
    user_question = input("Enter your question: ")
    print(f"User question: {user_question}")

    # convert user question to embedding
    user_question_embedding = model.encode(user_question)
    
    # Verify embedding dimension matches expected (384 for all-MiniLM-L6-v2)
    expected_dimension = dimension
    user_question_embedding = np.array(user_question_embedding)
    if user_question_embedding.ndim == 1:
        actual_dimension = user_question_embedding.shape[0]
    else:
        actual_dimension = user_question_embedding.shape[1]
    
    if actual_dimension != expected_dimension:
        raise ValueError(
            f"Query embedding dimension mismatch: expected {expected_dimension}, "
            f"got {actual_dimension}. Check if query model matches index model."
        )
    
    # Verify loaded embeddings have consistent dimensions
    if embeddings:
        loaded_emb_dim = len(embeddings[0]) if isinstance(embeddings[0], list) else embeddings[0].shape[0]
        if loaded_emb_dim != expected_dimension:
            raise ValueError(
                f"Loaded embeddings dimension mismatch: expected {expected_dimension}, "
                f"got {loaded_emb_dim}. Index may be incompatible."
            )
        if len(embeddings) != len(chunks):
            raise ValueError(
                f"Embeddings and chunks count mismatch: {len(embeddings)} embeddings "
                f"vs {len(chunks)} chunks"
            )
    
    # perform vector search
    # normalize vectors before calculating cosine similarity
    # user_question_embedding must be a 2D numpy array
    user_question_embedding = user_question_embedding.reshape(1, -1).astype('float32')
    # and it must be normalized
    faiss.normalize_L2(user_question_embedding)
    
    index = load_index('data/index.faiss')
    top_k = retrieve_top_k(index, user_question_embedding, chunks, k=5)
    # print(f"Top-k chunks: {top_k}")
    print(f"Top-k chunks text: {top_k[0]['text']}")
    print(f"Top-k chunks score: {top_k[0]['score']}")
    print(f"Top-k chunks document_id: {top_k[0]['document_id']}")
    print(f"Top-k chunks id: {top_k[0]['chunk_id']}")
    print(f"Top-k chunks chunk_index: {top_k[0]['chunk_index']}")
    print(f"Top-k chunks char_start: {top_k[0]['char_start']}")
    print(f"Top-k chunks char_end: {top_k[0]['char_end']}")

    # build prompt
    template_str = open('data/prompt_template.txt', 'r', encoding='utf-8').read()
    prompt = build_prompt(top_k, template_str, user_question)
    print(f"Prompt:\n{prompt}")
    print("Generating answer...")
    answer = generate_answer(prompt)
    print(f"Answer:\n{answer}")
    # print("Answer generated")
    # print("Saving answer to data/answer.json")
    # with open('data/answer.json', 'w', encoding='utf-8') as file:
    #     json.dump(answer, file)
    # print("Answer saved to data/answer.json")
    # print("Answer saved to data/answer.json")