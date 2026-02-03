# 🚀 Endee Vector Database Examples

Practical AI/ML examples demonstrating the power of [Endee](https://github.com/EndeeLabs/endee) - a high-performance vector database.

**Author:** Sahil

## Overview

This collection showcases three real-world applications of vector databases in AI:

| Example | Description | Key Features |
|---------|-------------|--------------|
| [search-engine](search-engine/) | Find documents by meaning | Embedding generation, similarity search |
| [knowledge-assistant](knowledge-assistant/) | Q&A with your documents | Document chunking, context retrieval, LLM generation |
| [ai-agent](ai-agent/) | AI agent with tools | ReAct pattern, tool calling, autonomous reasoning |

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                     Examples Architecture                        │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  ┌─────────────────────────────────────────────────────────┐    │
│  │                    Shared Components                     │    │
│  ├─────────────────────────────────────────────────────────┤    │
│  │  endee_client.py  │  embeddings.py  │  .env config     │    │
│  └─────────────────────────────────────────────────────────┘    │
│                              │                                   │
│         ┌───────────────────┼───────────────────┐               │
│         ▼                   ▼                   ▼               │
│  ┌─────────────┐    ┌─────────────┐    ┌─────────────┐         │
│  │   Smart     │    │  Knowledge  │    │    AI       │         │
│  │   Search    │    │  Assistant  │    │   Agent     │         │
│  ├─────────────┤    ├─────────────┤    ├─────────────┤         │
│  │ • Build     │    │ • Load      │    │ • Tools     │         │
│  │ • Find      │    │ • Ask       │    │ • ReAct     │         │
│  │ • Similar   │    │ • Chat      │    │ • Run       │         │
│  └──────┬──────┘    └──────┬──────┘    └──────┬──────┘         │
│         │                  │                  │                  │
│         └──────────────────┼──────────────────┘                  │
│                            ▼                                     │
│                    ┌─────────────┐                               │
│                    │   ENDEE     │                               │
│                    │ Vector DB   │                               │
│                    │  (Docker)   │                               │
│                    └─────────────┘                               │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

## Quick Start

### Prerequisites

- **Docker** - For running Endee vector database
- **Python 3.10+** - For running the examples
- **Groq API Key** - Free at https://console.groq.com (for RAG and Agent examples)

### Setup

```bash
# 1. Clone and navigate to examples
cd examples

# 2. Start Endee vector database
docker-compose up -d

# 3. Install Python dependencies
pip install -r requirements.txt

# 4. Configure environment (for RAG and Agent)
cp .env.example .env
# Edit .env and add your GROQ_API_KEY
```

### Verify Setup

```bash
# Check Endee is running
curl http://localhost:8080/health

# Should return: {"status":"healthy"}
```

## Examples

### 1. Smart Search Engine

Find documents based on meaning, not just keywords.

```bash
cd search-engine

# Build index from sample articles
python main.py build

# Search for documents
python main.py find "machine learning algorithms"

# Find similar documents
python main.py similar 1

# Interactive mode
python main.py interactive
```

**Use Cases:**
- Document search engines
- Knowledge base lookup
- Content recommendations
- Duplicate detection

### 2. Knowledge Assistant

Answer questions using your own documents.

```bash
cd knowledge-assistant

# Load knowledge base
python main.py load

# Ask questions
python main.py ask "What is deep learning?"

# Interactive chat
python main.py chat
```

**Use Cases:**
- Customer support bots
- Documentation assistants
- Research tools
- Enterprise search

### 3. AI Agent

AI agent that reasons and uses tools autonomously.

```bash
cd ai-agent

# Run the agent
python main.py run "What is 15% of 230?"

# Interactive mode
python main.py chat

# See available tools
python main.py tools

# Run demos
python main.py demo
```

**Use Cases:**
- Research assistants
- Task automation
- Data analysis
- Complex problem solving

## Project Structure

```
examples/
├── docker-compose.yml      # Endee container config
├── requirements.txt        # Python dependencies
├── .env.example            # Environment template
├── README.md               # This file
│
├── shared/                 # Shared utilities
│   ├── __init__.py
│   ├── endee_client.py     # Endee HTTP client
│   └── embeddings.py       # Embedding generation
│
├── search-engine/          # Smart Search example
│   ├── app/
│   ├── data/articles/
│   ├── main.py
│   └── README.md
│
├── knowledge-assistant/    # Knowledge Assistant (RAG)
│   ├── app/
│   ├── data/knowledge_base/
│   ├── main.py
│   └── README.md
│
└── ai-agent/               # AI Agent example
    ├── app/
    ├── main.py
    └── README.md
```

## Technology Stack

| Component | Technology | Purpose |
|-----------|------------|---------|
| Vector Database | [Endee](https://github.com/EndeeLabs/endee) | Store and search embeddings |
| Embeddings | [Sentence Transformers](https://sbert.net) | Text to vector conversion |
| LLM | [Groq](https://groq.com) | Fast inference (Llama 3.1) |
| Container | Docker | Run Endee server |
| Language | Python 3.10+ | Application code |

## How Endee is Used

### Creating an Index

```python
from shared.endee_client import EndeeClient

client = EndeeClient("http://localhost:8080")
client.create_index(
    index_name="my_index",
    dimension=384,           # Embedding size
    space_type="cosine"      # Similarity metric
)
```

### Inserting Vectors

```python
from shared.embeddings import EmbeddingService

embedder = EmbeddingService()
embedding = embedder.embed("Hello world")

client.insert_vectors("my_index", [
    {"id": 1, "vector": embedding}
])
```

### Searching

```python
query_embedding = embedder.embed("greeting")
results = client.search(
    index_name="my_index",
    query_vector=query_embedding,
    k=5  # Top 5 results
)
```

## Environment Variables

| Variable | Description | Required |
|----------|-------------|----------|
| `GROQ_API_KEY` | Groq API key for LLM | For RAG & Agent |
| `ENDEE_HOST` | Endee server URL | Optional (default: localhost:8080) |
| `EMBEDDING_MODEL` | Sentence transformer model | Optional |

## Troubleshooting

### Endee not responding

```bash
# Check if container is running
docker ps | grep endee

# Restart Endee
docker-compose down
docker-compose up -d

# Check logs
docker-compose logs endee
```

### Import errors

```bash
# Make sure you're in the examples directory
cd examples

# Reinstall dependencies
pip install -r requirements.txt
```

### GROQ_API_KEY not found

```bash
# Create .env file
cp .env.example .env

# Add your key
echo "GROQ_API_KEY=your_key_here" >> .env
```

### Slow first run

The embedding model downloads on first use (~90MB). Subsequent runs are fast.

## Learn More

- [Endee Documentation](https://docs.endee.io)
- [Endee GitHub](https://github.com/EndeeLabs/endee)
- [Sentence Transformers](https://www.sbert.net/)
- [Groq API](https://console.groq.com/docs)
- [RAG Explained](https://www.pinecone.io/learn/retrieval-augmented-generation/)
- [ReAct Paper](https://arxiv.org/abs/2210.03629)

## License

MIT License - See [LICENSE](../LICENSE) for details.
