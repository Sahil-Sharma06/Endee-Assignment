# 🔍 Semantic Search with Endee

A practical example demonstrating semantic (meaning-based) document search using the Endee vector database.

## Overview

Traditional keyword search matches exact words, but **semantic search** finds documents based on **meaning**. This example shows how to:

- Convert documents into vector embeddings
- Store embeddings in Endee vector database
- Search by meaning, not just keywords
- Find similar documents

## How It Works

```
┌──────────────────────────────────────────────────────────────┐
│                    INDEXING PIPELINE                          │
├──────────────────────────────────────────────────────────────┤
│                                                               │
│  ┌──────────┐    ┌──────────────┐    ┌─────────────────┐     │
│  │ Documents│───▶│  Embedding   │───▶│     ENDEE       │     │
│  │ (.md)    │    │  (MiniLM)    │    │  Vector Store   │     │
│  └──────────┘    └──────────────┘    └─────────────────┘     │
│                                                               │
└──────────────────────────────────────────────────────────────┘

┌──────────────────────────────────────────────────────────────┐
│                    SEARCH PIPELINE                            │
├──────────────────────────────────────────────────────────────┤
│                                                               │
│  ┌──────────┐    ┌──────────────┐    ┌─────────────────┐     │
│  │  Query   │───▶│  Embedding   │───▶│  Vector Search  │     │
│  │ "AI..."  │    │  (MiniLM)    │    │  (Similarity)   │     │
│  └──────────┘    └──────────────┘    └────────┬────────┘     │
│                                                │              │
│                                       ┌────────▼────────┐    │
│                                       │ Ranked Results  │    │
│                                       └─────────────────┘    │
│                                                               │
└──────────────────────────────────────────────────────────────┘
```

## Quick Start

### 1. Start Endee

```bash
cd examples
docker-compose up -d
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Index Sample Documents

```bash
cd 01-semantic-search
python main.py index
```

### 4. Search!

```bash
python main.py search "How do computers understand language?"
```

## Commands

| Command | Description |
|---------|-------------|
| `index` | Index documents from the data folder |
| `search <query>` | Search for documents by meaning |
| `similar <doc_id>` | Find documents similar to a given one |
| `list` | List all indexed documents |
| `interactive` | Interactive search mode |

## Usage Examples

### Index Documents

```bash
# Index sample articles
python main.py index

# Index from custom directory
python main.py index --path /path/to/docs

# Recreate index from scratch
python main.py index --recreate
```

### Search by Meaning

```bash
# Basic search
python main.py search "machine learning algorithms"

# Get more results
python main.py search "neural networks" --k 10

# Show content previews
python main.py search "AI applications" --show-content
```

### Find Similar Documents

```bash
# Find documents similar to "machine_learning"
python main.py similar machine_learning

# Get more similar docs
python main.py similar deep_learning --k 5
```

### Interactive Mode

```bash
python main.py interactive
```

In interactive mode:
- Type any query to search
- `/similar <id>` - Find similar documents
- `/list` - List all documents
- `quit` or `exit` - Exit

## Sample Output

```
🔍 Semantic Search
==================================================
📝 Query: "How do computers understand human language?"
🔢 Results: top 5

🔎 Searching...

============================================================
Found 5 results:
============================================================

📄 [1] Natural Language Processing
   Score: 0.8234
   ID: natural_language_processing

📄 [2] Artificial Intelligence: A Comprehensive Overview
   Score: 0.6891
   ID: artificial_intelligence

📄 [3] Deep Learning and Neural Networks
   Score: 0.6543
   ID: deep_learning
```

## Why Semantic Search?

| Keyword Search | Semantic Search |
|----------------|-----------------|
| Matches exact words | Matches meaning |
| "car" won't find "automobile" | "car" finds "automobile", "vehicle" |
| Misses synonyms | Understands synonyms |
| No context understanding | Context-aware |

### Example Queries That Work

| Query | Finds Documents About |
|-------|----------------------|
| "How do machines learn?" | Machine Learning, Deep Learning |
| "Understanding images with AI" | Computer Vision |
| "Talking to computers" | NLP, Conversational AI |
| "AI memory and retrieval" | Vector Databases, RAG |

## Project Structure

```
01-semantic-search/
├── app/
│   ├── __init__.py
│   ├── indexer.py          # Document indexing logic
│   └── search_engine.py    # Semantic search implementation
├── data/
│   ├── articles/           # Sample markdown articles
│   │   ├── artificial_intelligence.md
│   │   ├── machine_learning.md
│   │   ├── deep_learning.md
│   │   ├── natural_language_processing.md
│   │   ├── computer_vision.md
│   │   ├── vector_databases.md
│   │   └── retrieval_augmented_generation.md
│   └── document_store.json # Cached document metadata
├── main.py                 # CLI entry point
└── README.md               # This file
```

## How Endee is Used

1. **Index Creation**: Creates a vector index with 384 dimensions (MiniLM embedding size)
2. **Vector Storage**: Stores document embeddings with their IDs
3. **Similarity Search**: Finds nearest neighbors using cosine similarity
4. **HNSW Algorithm**: Fast approximate nearest neighbor search

```python
# Create index
client.create_index(
    index_name="semantic_search_articles",
    dimension=384,
    space_type="cosine"
)

# Insert vectors
client.insert_vectors(index_name, [
    {"id": "doc1", "vector": embedding}
])

# Search
results = client.search(
    index_name,
    query_vector=query_embedding,
    k=10
)
```

## Key Components

### Embedding Service (`shared/embeddings.py`)
- Uses `sentence-transformers` library
- Model: `all-MiniLM-L6-v2` (384 dimensions)
- Converts text to semantic vectors

### Document Indexer (`app/indexer.py`)
- Loads documents from files
- Generates embeddings
- Stores in Endee

### Search Engine (`app/search_engine.py`)
- Converts queries to embeddings
- Searches Endee for similar vectors
- Returns ranked results

## Customization

### Use Different Documents

```bash
# Index your own documents
python main.py index --path /path/to/your/docs
```

Supported formats: `.txt`, `.md`

### Adjust Search Parameters

In `main.py`, modify:
- `INDEX_NAME` - Change the index name
- `k` parameter - Number of results
- `min_score` - Minimum similarity threshold

## Troubleshooting

### "Cannot connect to Endee server"
```bash
# Make sure Endee is running
docker-compose up -d

# Check status
docker ps
```

### "Document store not found"
```bash
# Run indexing first
python main.py index
```

### Slow first search
The embedding model downloads on first use (~90MB). Subsequent runs are fast.

## Learn More

- [Endee Documentation](https://docs.endee.io)
- [Sentence Transformers](https://www.sbert.net/)
- [Understanding Embeddings](https://www.pinecone.io/learn/vector-embeddings/)
