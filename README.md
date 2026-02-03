# 🎯 Endee AI/ML Examples

A comprehensive AI/ML project demonstrating practical applications of [Endee](https://github.com/EndeeLabs/endee) vector database, including Smart Search, Knowledge Assistant (RAG), and AI Agent.

**Author:** Sahil

## 📋 Project Overview

This project showcases three distinct AI/ML use cases powered by Endee:

### 1. 🔍 Smart Search Engine
Find documents by meaning, not just keywords. Build an index and retrieve the most relevant content using vector similarity.

### 2. 🤖 Knowledge Assistant
Ask questions and get accurate answers from your document collection. Combines vector retrieval with LLM generation (RAG).

### 3. 🧠 AI Agent
An intelligent agent that reasons through problems, uses tools, and provides answers with full transparency into its thinking process.

## 🛠️ Technology Stack

| Component | Technology |
|-----------|------------|
| **Vector Database** | [Endee](https://github.com/EndeeLabs/endee) - High-performance C++ vector DB |
| **Embeddings** | [Sentence Transformers](https://www.sbert.net/) (all-MiniLM-L6-v2) |
| **LLM** | [Groq](https://groq.com) (Llama 3.1) - Free API |
| **Language** | Python 3.10+ |

## 🚀 Quick Start

### Prerequisites
- Docker Desktop
- Python 3.10+
- Groq API Key (free at https://console.groq.com)

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/sahil/endee-ai-examples.git
cd endee-ai-examples

# 2. Navigate to examples
cd examples

# 3. Start Endee database
docker-compose up -d

# 4. Install dependencies
pip install -r requirements.txt

# 5. Configure API keys
cp .env.example .env
# Edit .env and add your GROQ_API_KEY
```

### Running Examples

#### Smart Search Engine
```bash
cd search-engine
python main.py build              # Build index from sample articles
python main.py find "machine learning trends"
python main.py interactive        # Interactive mode
```

#### Knowledge Assistant
```bash
cd knowledge-assistant
python main.py load               # Load knowledge base
python main.py ask "What is deep learning?"
python main.py chat               # Chat mode
```

#### AI Agent
```bash
cd ai-agent
python main.py run "What is 25% of 80?"
python main.py demo               # Run demo scenarios
python main.py chat               # Interactive mode
```

## 📁 Project Structure

```
endee-ai-examples/
├── README.md                    # This file
│
└── examples/                    # AI/ML Examples
    ├── docker-compose.yml       # Endee container config
    ├── requirements.txt         # Python dependencies
    ├── .env.example             # Environment template
    │
    ├── shared/                  # Shared utilities
    │   ├── endee_client.py      # Endee API client
    │   └── embeddings.py        # Embedding service
    │
    ├── search-engine/           # Smart Search
    │   ├── app/
    │   ├── data/articles/
    │   ├── main.py
    │   └── README.md
    │
    ├── knowledge-assistant/     # RAG Q&A
    │   ├── app/
    │   ├── data/knowledge_base/
    │   ├── main.py
    │   └── README.md
    │
    └── ai-agent/                # AI Agent
        ├── app/
        ├── main.py
        └── README.md
```

## 🎨 Features Demonstrated

### Endee Integration
- ✅ Index creation with custom dimensions
- ✅ Vector insertion with metadata
- ✅ Semantic similarity search
- ✅ Batch operations
- ✅ Multiple distance metrics (cosine, L2)

### AI/ML Capabilities
- ✅ Text embeddings with Sentence Transformers
- ✅ Document chunking strategies
- ✅ Retrieval-Augmented Generation
- ✅ ReAct agent pattern
- ✅ Tool calling and function execution
- ✅ Conversational AI with context

## 📖 Documentation

Each example includes comprehensive documentation:

- **[Examples Overview](examples/README.md)** - Architecture and shared components
- **[Smart Search](examples/search-engine/README.md)** - Document indexing and search
- **[Knowledge Assistant](examples/knowledge-assistant/README.md)** - Question answering system
- **[AI Agent](examples/ai-agent/README.md)** - AI agent with tools

## 🔧 Configuration

### Environment Variables

```bash
# Required for Knowledge Assistant and AI Agent
GROQ_API_KEY=your_groq_api_key_here

# Optional
ENDEE_HOST=http://localhost:8080
GROQ_MODEL=llama-3.1-8b-instant
```

### Endee Server

The docker-compose.yml runs Endee on port 8080:

```bash
# Start
docker-compose up -d

# Stop
docker-compose down

# View logs
docker logs endee-examples
```

## 📊 Performance

| Metric | Value |
|--------|-------|
| Embedding Model | all-MiniLM-L6-v2 (384 dimensions) |
| Index Type | HNSW |
| Search Latency | <10ms (typical) |
| LLM Provider | Groq (fast inference) |

---

Built with ❤️ using Endee Vector Database
