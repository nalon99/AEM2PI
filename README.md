Scope of this project:  

You are an AI engineer at a documentation-heavy HR SaaS company. Customer support receives 200+ repetitive questions daily about policies, features, and procedures already documented in internal FAQs and guides. Your team needs an intelligent FAQ Support Chatbot that can instantly answer user questions by retrieving relevant information from the company's documentation without requiring manual search or agent intervention.

Objectives:

Implement a RAG-based FAQ system that parses a plain text document, chunks it intelligently (minimum 20 chunks), generates embeddings, and stores them for efficient retrieval. This creates a searchable knowledge base from unstructured documentation.

Build a query pipeline that accepts user questions, performs vector search using k-NN / ANN / Range / Hybrid methods, retrieves relevant chunks, and generates accurate answers using an LLM. The system must return structured JSON with user_question, system_answer, and chunks_related for transparency and auditability.

Apply Module 2 concepts systematically: text chunking strategies, embedding generation (OpenAI or Sentence-Transformers), vector similarity search, and RAG architecture (retrieval + generation). Document your technical choices (why this chunking method? why this search approach?).

Produce clean, maintainable code with modular functions, comprehensive documentation (README with setup + usage), dependency management, and error handling. This ensures the system is production-ready and can be extended by other team members.

Optional: Implement an evaluator agent that scores answer quality (0-10) based on chunk relevance, answer accuracy, and completeness. This provides automated quality assurance for the RAG system.






Describe:  
Setup, environment variables, run commands, how to reproduce metrics, known limitations.  

Setup: Python version, install command (pip install -r requirements.txt), API key setup (export OPENAI_API_KEY=...).
Usage: How to run indexing pipeline, how to run query pipeline, example command with sample question.
Project structure: File/folder descriptions.
Technical choices: Brief mention of chunking and search methods used.

# RAG

## Chunking methods  
Since this project may also be a useful example on how to build a RAG system, there is also the implementation of functions not used but that may be used with different context respect to a FAQ chatbot.  
So, for a FAQ system, recursive splitting is a better choise than a fixed size chunking method or a sliding window, because it respects sentence boundaries and preserves semantic meaning.

In addition, the faq input textual document was cleaned by removing escaped quotes, normalizing space/tabs but preserving newlines. Paragraph breaks are preserved as well. This should improve chunking quality by maintaining the document's semantic structure while still cleaning problematic characters.  

## Embeddings

### Quality
**OpenAI Embeddings** leverage pre-trained models hosted in the cloud. They generally produce high-quality and up-to-date embeddings because the models are maintained and improved by OpenAI.  
The embeddings are consistent with OpenAI’s language models, which can be helpful if you combine embeddings directly with GPT models.

**Sentence-Transformers** (from Hugging Face) provide a range of open-source models optimized specifically for embedding tasks (e.g., all-MiniLM-L6-v2).  These models excel at semantic textual similarity and can be fine-tuned for custom tasks. However, local models might slightly lag behind the most cutting-edge cloud models unless you keep updating or fine-tuning them.

### Cost
**OpenAI Embeddings** require API calls billed per usage. This can add up quickly with large datasets and frequent updates. There's also reliance on internet connectivity and API limits.

**Sentence-Transformers** run locally once you download the models, making them free to use at runtime. Computing costs depend on your hardware (CPU or GPU), but there are no per-call charges once the model is set.  
This makes local models highly economical at scale or in offline scenarios.

### Speed
**OpenAI API** is network-bound. Each batch call incurs request latency and depends on network conditions and API queue.

**Local Sentence-Transformers** can be much faster on good hardware especially with batching and GPU acceleration. You also avoid network overhead and API throttling limitations.

### Reproducibility and Control
**OpenAI Embeddings** change over time as OpenAI updates models, which might affect embedding consistency for historical data.

**Sentence-Transformers** models, once downloaded, guarantee consistent outputs across runs unless you change the model version or fine-tune.

## Semantic search

For semantic search especially for textual or semantic embeddings like those from sentence transformers, **cosine similarity** was chosen because encode direction with length invariant meaning. Vectors are normalized before applying cosine similarity method.  

## Vector database



