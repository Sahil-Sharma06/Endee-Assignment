# 🤖 Agentic AI Workflow with Endee

An AI agent that uses the ReAct (Reasoning + Acting) pattern to solve problems by combining reasoning with tool use.

## Overview

This example demonstrates an agentic AI system that:

1. **Reasons** about problems step by step
2. **Uses tools** to gather information and perform actions
3. **Observes** results and adapts its approach
4. **Provides answers** with full reasoning transparency

The agent uses Endee vector database for knowledge retrieval and Groq LLM for reasoning.

## How ReAct Works

```
┌─────────────────────────────────────────────────────────────────┐
│                        ReAct Agent Loop                          │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│    ┌──────────┐                                                  │
│    │ Question │                                                  │
│    └────┬─────┘                                                  │
│         │                                                        │
│         ▼                                                        │
│    ┌──────────┐     ┌──────────┐     ┌──────────┐              │
│    │  THINK   │────▶│   ACT    │────▶│ OBSERVE  │              │
│    │ (Reason) │     │ (Tool)   │     │ (Result) │              │
│    └────┬─────┘     └──────────┘     └────┬─────┘              │
│         │                                  │                     │
│         │         ┌──────────┐            │                     │
│         │         │ Enough   │◀───────────┘                     │
│         │         │  Info?   │                                   │
│         │         └────┬─────┘                                   │
│         │              │                                         │
│         │     No ┌─────┴─────┐ Yes                              │
│         │        │           │                                   │
│         └────────┘           ▼                                   │
│                        ┌──────────┐                              │
│                        │  ANSWER  │                              │
│                        └──────────┘                              │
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

### 3. Run the Agent

```bash
cd 03-agentic-workflow

# Ask a question
python main.py ask "What is the square root of 256?"

# Interactive mode
python main.py interactive

# See available tools
python main.py tools
```

## Commands

| Command | Description |
|---------|-------------|
| `ask <question>` | Ask a single question |
| `interactive` | Start interactive chat mode |
| `tools` | List available tools |
| `demo` | Run demo scenarios |
| `ingest` | Ingest knowledge base documents |

## Available Tools

### 🔍 Knowledge Base Search
```
search_knowledge_base(query, num_results=3)
```
Search the AI/ML knowledge base using semantic search via Endee.

### 🧮 Calculator
```
calculator(expression)
```
Perform mathematical calculations including scientific functions.

### 📅 Date/Time
```
datetime(operation, value, format)
```
Get current date/time or perform date calculations.

### 📝 Text Processing
```
text_process(operation, text)
```
Process text (word count, extract numbers, etc.).

### 🌐 Web Search
```
web_search(query, num_results=3)
```
Search the web for information (simulated in demo).

### ✅ Final Answer
```
final_answer(answer)
```
Provide the final answer to the user.

## Usage Examples

### Ask Questions

```bash
# Math calculations
python main.py ask "What is 15% of 230 plus the square root of 81?"

# With verbose reasoning
python main.py ask "What is deep learning?" --verbose

# Date queries
python main.py ask "What day will it be in 45 days?"
```

### Interactive Mode

```bash
python main.py interactive
```

Commands in interactive mode:
- `/verbose` - Toggle reasoning display
- `/tools` - List available tools
- `/stats` - Show usage statistics
- `/quit` - Exit

### Demo Mode

```bash
python main.py demo
```

Runs through example scenarios showing the agent's capabilities.

## Sample Output

```
🤖 Agentic AI Assistant
============================================================
❓ Question: What is the square root of 144 plus 25 divided by 5?

🔄 Thinking...

────────────────────────────────────────────────────────────
📝 Step 1
────────────────────────────────────────────────────────────
💭 Thought: I need to calculate sqrt(144) + 25/5. Let me break this down.
🔧 Action: calculator
👁️ Observation: sqrt(144) + 25/5 = 17.0

════════════════════════════════════════════════════════════
✅ FINAL ANSWER
════════════════════════════════════════════════════════════

The square root of 144 is 12, and 25 divided by 5 is 5.
Adding them together: 12 + 5 = 17

────────────────────────────────────────────────────────────
📊 Stats: 2 steps | 1523ms | llama3-8b-8192
────────────────────────────────────────────────────────────
```

## Project Structure

```
03-agentic-workflow/
├── app/
│   ├── __init__.py
│   ├── tools.py           # Tool definitions
│   ├── tool_registry.py   # Tool management
│   ├── agent.py           # ReAct agent
│   └── llm.py             # LLM integration
├── data/
│   └── knowledge_base/    # Optional knowledge docs
├── main.py                # CLI application
└── README.md              # This file
```

## How Endee is Used

The agent uses Endee for semantic knowledge retrieval:

### 1. Knowledge Ingestion
```python
# Chunk and embed documents
chunks = process_documents(docs_path)
embeddings = embedder.embed_batch([c.content for c in chunks])

# Store in Endee
client.create_index("agent_knowledge_base", dimension=384)
client.insert_vectors(index_name, vectors)
```

### 2. Semantic Search Tool
```python
class KnowledgeBaseTool(Tool):
    def execute(self, query: str, num_results: int = 3):
        # Embed query
        query_embedding = self.embedder.embed(query)
        
        # Search Endee
        results = self.client.search(
            index_name="agent_knowledge_base",
            query_vector=query_embedding,
            k=num_results
        )
        
        return format_results(results)
```

### 3. Agent Uses Tool
```
Thought: I need to find information about neural networks.
Action: search_knowledge_base
Action Input: {"query": "neural networks architecture"}
Observation: Found 3 relevant results...
```

## Key Components

### Tools (`tools.py`)
- Base `Tool` class with schema generation
- Concrete implementations (calculator, datetime, etc.)
- Endee-backed knowledge search

### Tool Registry (`tool_registry.py`)
- Central tool management
- Schema generation for LLM
- Safe execution with error handling

### ReAct Agent (`agent.py`)
- Thought → Action → Observation loop
- LLM-based reasoning
- Streaming support
- Automatic answer synthesis

### LLM Integration (`llm.py`)
- Groq API client
- Conversation management
- Tool call parsing

## Configuration

### Environment Variables

```bash
# .env file
GROQ_API_KEY=your_groq_api_key_here
ENDEE_HOST=http://localhost:8080
```

### Agent Settings

In `main.py`:
- `MAX_STEPS = 8` - Maximum reasoning steps
- `INDEX_NAME` - Endee index for knowledge

In `agent.py`:
- `temperature = 0.1` - LLM temperature
- `model = "llama3-8b-8192"` - Default model

## Extending the Agent

### Adding a New Tool

1. Create tool class in `tools.py`:
```python
class MyTool(Tool):
    name = "my_tool"
    description = "Description for LLM"
    parameters = [
        ToolParameter(name="input", type="string", description="...")
    ]
    
    def execute(self, input: str) -> ToolResult:
        result = do_something(input)
        return ToolResult(success=True, output=result)
```

2. Add to `ALL_TOOLS` list in `tools.py`

3. Tool is automatically available to the agent!

### Custom Knowledge Base

```bash
# Add your documents
mkdir -p data/knowledge_base
cp my_docs/*.md data/knowledge_base/

# Ingest into Endee
python main.py ingest
```

## Troubleshooting

### "Cannot connect to Endee"
```bash
docker-compose up -d
docker ps | grep endee
```

### "GROQ_API_KEY not found"
```bash
cp .env.example .env
# Add your API key to .env
```

### Agent loops without answering
- Reduce `MAX_STEPS` if needed
- Check if tools are returning useful results
- Try more specific questions

### Slow responses
- First run downloads embedding model (~90MB)
- Groq API has rate limits on free tier
- Use smaller `num_results` for searches

## Learn More

- [ReAct Paper](https://arxiv.org/abs/2210.03629)
- [Endee Documentation](https://docs.endee.io)
- [Groq API](https://console.groq.com/docs)
- [LangChain Agents](https://python.langchain.com/docs/modules/agents/)
