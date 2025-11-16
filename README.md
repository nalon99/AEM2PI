# AEM2PI

This project describe how to create a **RAG** system for a hypothetical HR SaaS company.
The chatbot is used for customer support, answering questions about policies, features, and procedures already documented in internal FAQs and guides. The intelligent FAQ Support Chatbot  can instantly answer user questions by retrieving relevant information from the company's documentation without requiring manual search or agent intervention.

## Setup

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Installation

1. **Clone the repository and navigate to the project directory**

2. **Create and activate a virtual environment**
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Set up environment variables**
   Create a `.env` file in the project root:
   ```bash
   # Embedding model configuration (optional - defaults to all-MiniLM-L6-v2)
   EMBEDDING_MODEL=all-MiniLM-L6-v2
   # EMBEDDING_DIMENSION=384  # Optional, auto-detected if not specified
   
   # OpenAI API configuration (required for query generation)
   OPENAI_API_KEY=your_api_key_here
   OPENAI_MODEL=gpt-4 # defult to gpt-4.1-nano if not defined
   # USE_OPEN_ROUTER=False  # Set to True to use OpenRouter instead of OpenAI
   ```

## Usage

### 1. Build the Index

Process the FAQ document, create chunks, generate embeddings, and build the FAISS index:

```bash
python src/build_index.py
```

This will:
- Load and clean `data/faq_document.txt`
- Create chunks with metadata
- Generate embeddings using the local SentenceTransformer model
- Build and save the FAISS index to `data/index.faiss`
- Save chunks and embeddings to `data/chunks.json` and `data/embeddings.json`

### 2. Query the System

Ask questions and get answers from the FAQ system:

```bash
python src/query.py
```

The script will:
- Load the index, embeddings, and chunks
- Prompt for your question
- Retrieve the top-k most relevant chunks
- Generate an answer using the LLM
- Save the response to `outputs/sample_queries.json`

**Example:**
```
Enter your question: What is the remote work policy?
```

## Dependency Management

Dependencies are managed through `requirements.txt`. Key packages include:

- **sentence-transformers**: Local embedding model (all-MiniLM-L6-v2)
- **faiss-cpu**: Vector similarity search
- **openai**: LLM API client for answer generation
- **nltk**: Natural language processing for sentence tokenization
- **python-dotenv**: Environment variable management
- **pytest** & **pytest-cov**: Testing framework

To update dependencies, modify `requirements.txt` and run:
```bash
pip install -r requirements.txt
```

## Chunking methods  
Since this project may be a general example on how to build a RAG system, there is also the implementation of functions not used but that may be used with different context respect to this specific FAQ chatbot.  
So, for a FAQ system, **recursive splitting** is a better choise than a **fixed size chunking** method or a **sliding window**, because it respects sentence boundaries and preserves semantic meaning.

In addition, the faq input textual document was cleaned by removing escaped quotes, normalizing space/tabs but preserving newlines. Paragraph breaks are preserved as well. This should improve chunking quality by maintaining the document's semantic structure while still cleaning problematic characters.  

## Embeddings
The pros and cons of local or cloud models used for embeddings can be summarized below.  
### Quality
**OpenAI Embeddings** leverage pre-trained models hosted in the cloud. They generally produce high-quality and up-to-date embeddings because the models are maintained and improved by OpenAI.  
The embeddings are consistent with OpenAI’s language models, which can be helpful if you combine embeddings directly with GPT models.

**Sentence-Transformers** (from Hugging Face) provide a range of open-source models optimized specifically for embedding tasks (e.g., all-MiniLM-L6-v2).  These models excel at semantic textual similarity and can be fine-tuned for custom tasks. However, local models might slightly lag behind the most cutting-edge cloud models unless you keep updating or fine-tuning them.

### Cost
**OpenAI Embeddings** require API calls billed per usage. This can add up quickly with large datasets and frequent updates. There's also reliance on internet connectivity and API limits.

**Sentence-Transformers** run locally once you download the models, making them free to use at runtime. Computing costs depend on hardware (CPU or GPU), but there are no per-call charges once the model is set.  
This makes local models highly economical at scale or in offline scenarios.

### Speed
**OpenAI API** is network-bound. Each batch call incurs request latency and depends on network conditions and API queue.

**Local Sentence-Transformers** can be much faster on good hardware especially with batching and GPU acceleration. You also avoid network overhead and API throttling limitations.

### Reproducibility and Control
**OpenAI Embeddings** change over time as OpenAI updates models, which might affect embedding consistency for historical data.

**Sentence-Transformers** models, once downloaded, guarantee consistent outputs across runs unless you change the model version or fine-tune.

**To avoid costs and reduce latency for embeddings calculation, a local model was chosen.**

## Semantic search

For semantic search especially for textual or semantic embeddings like those from sentence transformers, **cosine similarity** was chosen because encode direction with length invariant meaning. Vectors are normalized before applying cosine similarity method.  

## Vector database

FAISS (Facebook AI Similarity Search) is used as the vector database for efficient similarity search. The system implements **Exact k-NN (k-Nearest Neighbors) search** using `IndexFlatIP` (Flat Inner Product index).

### Search Method: Exact k-NN with Cosine Similarity

The index uses `IndexFlatIP` which performs exact (not approximate) similarity search. Since all vectors are L2-normalized before indexing, the inner product operation is equivalent to cosine similarity, making it ideal for semantic search with sentence transformer embeddings.  
Given that the FAQ document (`faq_document.txt`) is a relatively small dataset that produces approximately 20-50 chunks when processed, **exact k-NN search is the optimal choice** for the following reasons:

1. **Accuracy**: Exact search guarantees finding the truly most similar chunks, which is critical for FAQ systems where precision matters more than speed.

2. **Performance**: For small-to-medium datasets (hundreds to low thousands of vectors), exact search is fast enough (typically <10ms per query) without the complexity of approximate methods.

3. **Simplicity**: `IndexFlatIP` requires no training, parameter tuning, or index building overhead. It's straightforward to implement and maintain.

4. **No Trade-offs**: Unlike Approximate Nearest Neighbors (ANN) methods like `IndexIVFFlat` or `IndexHNSW`, exact search has no recall/accuracy trade-offs - you always get the correct top-k results.

### When to Consider Approximate Methods

For larger datasets (millions of vectors), approximate methods like `IndexIVFFlat` (Inverted File Index) or `IndexHNSW` (Hierarchical Navigable Small World) would be more appropriate as they trade a small amount of accuracy for significant speed improvements. However, for this FAQ system's scale, exact search provides the best balance of accuracy, simplicity, and performance.

## Testing

The project includes comprehensive pytest tests covering all major functionality.

### Running Tests

```bash
# Install test dependencies (if not already installed)
pip install -r requirements.txt

# Run all tests
pytest

# Run with verbose output
pytest -v

# Run specific test file
pytest tests/test_core.py

# Run with coverage report
pytest --cov=src --cov-report=term-missing

# Run only unit tests (exclude slow/integration tests)
pytest -m "not slow"
```

### Test Coverage

The test suite includes:
- **Text Cleaning**: Tests for text normalization and cleaning functions
- **Chunking**: Tests for fixed-size, sliding-window, and recursive splitting methods
- **Metadata Creation**: Tests for chunk metadata generation
- **Deduplication**: Tests for removing duplicate chunks
- **FAISS Index**: Tests for index building, saving, loading, and dimension validation
- **Query Functions**: Tests for retrieval, prompt building, and response formatting
- **Embedding Model**: Tests for model initialization and singleton pattern
- **Integration**: End-to-end pipeline tests

### Test Structure

- `tests/test_core.py`: Main test file with all test cases
- `tests/conftest.py`: Shared fixtures and test configuration
- `pytest.ini`: Pytest configuration file

