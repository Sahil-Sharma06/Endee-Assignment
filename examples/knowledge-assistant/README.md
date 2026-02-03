# 🤖 RAG Q&A System with Endee

A Retrieval-Augmented Generation (RAG) question-answering system using Endee vector database and Groq LLM.

## Overview

This example demonstrates how to build a complete RAG system that:

1. **Ingests documents** into a vector database (Endee)
2. **Retrieves relevant context** using semantic search
3. **Generates answers** using an LLM (Groq) with the retrieved context
4. **Provides source citations** for transparency

## How RAG Works

```
┌─────────────────────────────────────────────────────────────────┐
│                      INGESTION PIPELINE                          │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  ┌──────────┐    ┌──────────┐    ┌──────────┐    ┌──────────┐  │
│  │Documents │───▶│ Chunker  │───▶│ Embedder │───▶│  ENDEE   │  │
│  │  (.md)   │    │          │    │ (MiniLM) │    │  Vector  │  │
│  └──────────┘    └──────────┘    └──────────┘    │   Store  │  │
│                                                   └──────────┘  │
└─────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────┐
│                       QUERY PIPELINE                             │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  ┌──────────┐    ┌──────────┐    ┌──────────┐    ┌──────────┐  │
│  │ Question │───▶│ Embedder │───▶│  ENDEE   │───▶│ Top-K    │  │
│  │          │    │ (MiniLM) │    │  Search  │    │ Chunks   │  │
│  └──────────┘    └──────────┘    └──────────┘    └────┬─────┘  │
│                                                        │        │
│                                                        ▼        │
│  ┌──────────┐    ┌──────────────────────────────────────────┐  │
│  │  Answer  │◀───│              GROQ LLM                     │  │
│  │ + Sources│    │  (Context + Question → Answer)           │  │
│  └──────────┘    └──────────────────────────────────────────┘  │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

## Quick Start

### 1. Prerequisites

- Docker (for Endee)
- Python 3.10+
- Groq API key (free at https://console.groq.com)

### 2. Setup

```bash
# Navigate to examples directory
cd examples

# Start Endee
docker-compose up -d

# Install dependencies
pip install -r requirements.txt

# Configure environment
cp .env.example .env
# Edit .env and add your GROQ_API_KEY
```

### 3. Ingest Knowledge Base

```bash
cd 02-rag-qa
python main.py ingest
```

### 4. Ask Questions

```bash
# Single question
python main.py query "What is machine learning?"

# Interactive mode
python main.py interactive
```

## Commands

| Command | Description |
|---------|-------------|
| `ingest` | Ingest documents into the knowledge base |
| `query <question>` | Ask a single question |
| `interactive` | Start interactive chat mode |
| `stats` | Show system statistics |
| `clear` | Clear the knowledge base |

## Usage Examples

### Ingest Documents

```bash
# Ingest default knowledge base
python main.py ingest

# Ingest from custom directory
python main.py ingest --path /path/to/docs

# Recreate index (delete existing)
python main.py ingest --recreate
```

### Ask Questions

```bash
# Basic query
python main.py query "What is deep learning?"

# Retrieve more context
python main.py query "Explain neural networks" --k 10

# Show performance stats
python main.py query "What are transformers?" --stats
```

### Interactive Mode

```bash
python main.py interactive
```

In interactive mode:
- Type questions naturally
- `/clear` - Clear conversation history
- `/stats` - Show system statistics
- `/quit` - Exit

## Sample Output

```
🤖 RAG Q&A System
==================================================
❓ Question: What is the difference between AI and machine learning?

🔄 Thinking...

💬 Answer:

Machine Learning (ML) is a subset of Artificial Intelligence (AI). Here's the key difference:

**Artificial Intelligence** is the broader concept of creating machines that can perform 
tasks requiring human intelligence, including learning, reasoning, problem-solving, and 
decision-making.

**Machine Learning** is a specific approach within AI where systems learn from data and 
improve through experience, without being explicitly programmed for every scenario.

In essence: All machine learning is AI, but not all AI is machine learning.

📚 Sources:
   • Artificial Intelligence (relevance: 0.823)
   • Machine Learning Fundamentals (relevance: 0.798)
```

## Project Structure

```
02-rag-qa/
├── app/
│   ├── __init__.py
│   ├── document_processor.py   # Text chunking
│   ├── vector_store.py         # Endee integration
│   ├── llm.py                  # Groq LLM client
│   └── rag.py                  # RAG orchestrator
├── data/
│   ├── knowledge_base/         # Source documents
│   │   ├── artificial_intelligence.md
│   │   ├── machine_learning.md
│   │   ├── deep_learning.md
│   │   ├── large_language_models.md
│   │   ├── vector_databases.md
│   │   └── prompt_engineering.md
│   └── chunks_metadata.json    # Cached chunk data
├── main.py                     # CLI application
└── README.md                   # This file
```

## How Endee is Used

### 1. Index Creation
```python
client.create_index(
    index_name="rag_knowledge_base",
    dimension=384,  # MiniLM embedding size
    space_type="cosine"
)
```

### 2. Document Ingestion
```python
# Chunk documents
chunks = processor.process_document(doc)

# Generate embeddings
embeddings = embedder.embed_batch([c.content for c in chunks])

# Store in Endee
client.insert_vectors(index_name, [
    {"id": chunk.id, "vector": embedding}
    for chunk, embedding in zip(chunks, embeddings)
])
```

### 3. Semantic Retrieval
```python
# Embed query
query_embedding = embedder.embed(question)

# Search for similar chunks
results = client.search(
    index_name="rag_knowledge_base",
    query_vector=query_embedding,
    k=5
)
```

### 4. Augmented Generation
```python
# Build context from retrieved chunks
context = "\n".join([chunk.content for chunk in retrieved_chunks])

# Generate answer with LLM
prompt = f"Context:\n{context}\n\nQuestion: {question}"
answer = llm.generate(prompt, system_prompt=RAG_SYSTEM_PROMPT)
```

## Key Components

### Document Processor
- **Chunking strategies**: sentence, paragraph, semantic
- **Overlap**: Maintains context between chunks
- **Metadata**: Tracks source documents

### Vector Store
- **Endee integration**: Full CRUD operations
- **Batch processing**: Efficient bulk insertions
- **Metadata persistence**: JSON storage for chunks

### LLM Integration
- **Groq API**: Fast inference
- **Multiple models**: Llama 3, Mixtral, Gemma
- **Streaming**: Real-time response generation

### RAG Pipeline
- **Query processing**: Embed → Retrieve → Augment → Generate
- **Conversational**: Maintains chat history
- **Source tracking**: Citations with relevance scores

## Configuration

### Environment Variables

```bash
# .env file
GROQ_API_KEY=your_groq_api_key_here
ENDEE_HOST=http://localhost:8080
GROQ_MODEL=llama3-8b-8192
```

### Customization

In `main.py`, you can adjust:
- `INDEX_NAME` - Vector index name
- `DEFAULT_CHUNK_SIZE` - Characters per chunk (default: 500)
- `DEFAULT_CHUNK_OVERLAP` - Overlap between chunks (default: 50)
- `DEFAULT_TOP_K` - Number of chunks to retrieve (default: 5)

## Adding Your Own Documents

1. Add markdown or text files to `data/knowledge_base/`
2. Run `python main.py ingest --recreate`
3. Start asking questions!

Supported formats: `.md`, `.txt`

## Troubleshooting

### "Cannot connect to Endee server"
```bash
# Start Endee
docker-compose up -d

# Check if running
docker ps | grep endee
```

### "GROQ_API_KEY not found"
```bash
# Create .env file
cp .env.example .env

# Add your API key
echo "GROQ_API_KEY=your_key_here" >> .env
```

### "Knowledge base is empty"
```bash
# Ingest documents first
python main.py ingest
```

### Slow first query
The embedding model downloads on first use (~90MB). Subsequent queries are fast.

## Learn More

- [Endee Documentation](https://docs.endee.io)
- [Groq API](https://console.groq.com/docs)
- [RAG Explained](https://www.pinecone.io/learn/retrieval-augmented-generation/)
- [Sentence Transformers](https://www.sbert.net/)
