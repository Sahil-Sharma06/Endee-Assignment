#!/usr/bin/env python3
"""
AI Agent CLI

An intelligent agent that can use tools to reason and answer questions.
Implements the ReAct (Reasoning + Acting) pattern.

Author: Sahil

Commands:
    run         - Run a single query
    chat        - Interactive chat mode
    tools       - List available tools
    demo        - Run demo scenarios
    setup       - Setup knowledge base documents

Usage:
    python main.py run "your question here"
    python main.py chat
    python main.py tools
    python main.py demo
    python main.py setup [--path PATH]
"""

import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv

env_path = Path(__file__).parent.parent / ".env"
load_dotenv(env_path)

from shared.endee_client import EndeeClient
from app.agent import ReActAgent, AgentWithKnowledge, AgentResponse
from app.tool_registry import create_default_registry


INDEX_NAME = "ai_agent_knowledge"
DEFAULT_DATA_PATH = Path(__file__).parent / "data" / "knowledge_base"
MAX_STEPS = 8


def print_step(step_num: int, thought: str, action: str = None, observation: str = None):
    """Print a reasoning step."""
    print(f"\n{'─'*60}")
    print(f"📝 Step {step_num}")
    print(f"{'─'*60}")
    
    thought_display = thought[:300] + "..." if len(thought) > 300 else thought
    print(f"💭 Thought: {thought_display}")
    
    if action:
        print(f"🔧 Action: {action}")
    
    if observation:
        obs_display = observation[:400] + "..." if len(observation) > 400 else observation
        print(f"👁️ Observation: {obs_display}")


def print_response(response: AgentResponse, verbose: bool = False):
    """Print the agent response."""
    if verbose:
        for step in response.steps:
            print_step(
                step.step_number,
                step.thought,
                step.action,
                step.observation
            )
    
    print(f"\n{'═'*60}")
    print(f"✅ FINAL ANSWER")
    print(f"{'═'*60}")
    print(f"\n{response.answer}\n")
    
    print(f"{'─'*60}")
    print(f"📊 Stats: {response.num_steps} steps | {response.total_time_ms:.0f}ms | {response.model}")
    print(f"{'─'*60}")


def get_agent(with_knowledge: bool = True) -> ReActAgent:
    """Create and return an agent instance."""
    if with_knowledge:
        return AgentWithKnowledge(
            index_name=INDEX_NAME,
            max_steps=MAX_STEPS,
            verbose=False
        )
    else:
        return ReActAgent(
            max_steps=MAX_STEPS,
            verbose=False
        )


def cmd_run(args):
    """Run a single query."""
    question = args.question
    
    print(f"\n🤖 AI Agent")
    print(f"{'='*60}")
    print(f"❓ Query: {question}\n")
    
    # Check Endee connection
    client = EndeeClient()
    if not client.health_check():
        print("⚠️  Endee not available. Running without knowledge base.")
        print("   Start Endee: docker-compose up -d\n")
        agent = get_agent(with_knowledge=False)
    else:
        agent = get_agent(with_knowledge=True)
        
        # Try to load existing knowledge
        try:
            # Check if index exists by trying a dummy search
            from shared.embeddings import EmbeddingService
            embedder = EmbeddingService()
            test_vec = embedder.embed("test")
            client.search(INDEX_NAME, test_vec, k=1)
            print("📚 Knowledge base loaded\n")
        except:
            print("📚 Knowledge base empty. Run 'setup' to add documents.\n")
    
    print("🔄 Thinking...")
    
    try:
        if args.verbose:
            # Stream updates
            for update in agent.stream_run(question):
                if update["type"] == "step":
                    print_step(
                        update["step_number"],
                        update["thought"],
                        update.get("action"),
                        update.get("observation")
                    )
            response = update  # Last update is the response
        else:
            response = agent.run(question)
        
        print_response(response, verbose=args.verbose)
        return 0
        
    except ValueError as e:
        print(f"\n❌ Configuration error: {e}")
        print("   Make sure GROQ_API_KEY is set in your .env file")
        return 1
    except Exception as e:
        print(f"\n❌ Error: {e}")
        return 1


def cmd_chat(args):
    """Interactive chat mode."""
    print(f"\n🤖 AI Agent - Chat Mode")
    print(f"{'='*60}")
    print("Ask questions and watch the agent reason through them.")
    print("Commands: /verbose, /tools, /stats, /help, /quit")
    print()
    
    # Check Endee
    client = EndeeClient()
    has_endee = client.health_check()
    
    if has_endee:
        agent = get_agent(with_knowledge=True)
        print("📚 Knowledge base available")
    else:
        agent = get_agent(with_knowledge=False)
        print("⚠️  Running without knowledge base (Endee not available)")
    
    print()
    
    verbose = False
    total_questions = 0
    
    while True:
        try:
            user_input = input("❓ You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n\n👋 Goodbye!")
            break
        
        if not user_input:
            continue
        
        # Handle commands
        if user_input.lower() in ["/quit", "/exit", "/q"]:
            print("👋 Goodbye!")
            break
        
        if user_input.lower() == "/help":
            print("\nCommands:")
            print("  /verbose  - Toggle verbose mode (show reasoning)")
            print("  /tools    - List available tools")
            print("  /stats    - Show session statistics")
            print("  /quit     - Exit\n")
            continue
        
        if user_input.lower() == "/verbose":
            verbose = not verbose
            print(f"🔧 Verbose mode: {'ON' if verbose else 'OFF'}\n")
            continue
        
        if user_input.lower() == "/tools":
            print("\n🔧 Available Tools:")
            print(agent.registry.get_tool_descriptions())
            print()
            continue
        
        if user_input.lower() == "/stats":
            stats = agent.registry.get_usage_stats()
            print(f"\n📊 Session Stats:")
            print(f"   Questions asked: {total_questions}")
            print(f"   Tool usage:")
            for tool, count in stats.items():
                if count > 0:
                    print(f"     • {tool}: {count}")
            print()
            continue
        
        # Run agent
        total_questions += 1
        print("\n🔄 Thinking...")
        
        try:
            response = agent.run(user_input)
            print_response(response, verbose=verbose)
            
        except ValueError as e:
            print(f"\n❌ Configuration error: {e}\n")
        except Exception as e:
            print(f"\n❌ Error: {e}\n")
    
    return 0


def cmd_tools(args):
    """List available tools."""
    print(f"\n🔧 Available Tools")
    print(f"{'='*60}")
    
    registry = create_default_registry()
    
    for tool_name in registry.list_tools():
        tool = registry.get(tool_name)
        print(f"\n📌 {tool.name}")
        print(f"   {tool.description[:100]}...")
        
        if tool.parameters:
            print(f"   Parameters:")
            for param in tool.parameters:
                req = "required" if param.required else "optional"
                print(f"     • {param.name} ({param.type}, {req})")
    
    print()
    return 0


def cmd_demo(args):
    """Run demo scenarios."""
    print(f"\n🎮 Agentic AI Demo")
    print(f"{'='*60}")
    
    demos = [
        {
            "name": "Calculator",
            "question": "What is the square root of 144 plus 25 divided by 5?"
        },
        {
            "name": "Date/Time",
            "question": "What is today's date and what day will it be in 30 days?"
        },
        {
            "name": "Text Processing",
            "question": "How many words are in the phrase 'The quick brown fox jumps over the lazy dog'?"
        },
        {
            "name": "Knowledge Search",
            "question": "What is deep learning and how does it differ from traditional machine learning?"
        }
    ]
    
    # Check Endee
    client = EndeeClient()
    has_endee = client.health_check()
    
    if has_endee:
        agent = get_agent(with_knowledge=True)
    else:
        agent = get_agent(with_knowledge=False)
        print("⚠️  Running without knowledge base\n")
    
    for i, demo in enumerate(demos, 1):
        print(f"\n{'─'*60}")
        print(f"Demo {i}: {demo['name']}")
        print(f"{'─'*60}")
        print(f"❓ {demo['question']}")
        print("\n🔄 Processing...")
        
        try:
            response = agent.run(demo["question"])
            
            print(f"\n✅ Answer: {response.answer[:300]}...")
            print(f"   ({response.num_steps} steps, {response.total_time_ms:.0f}ms)")
            
        except Exception as e:
            print(f"❌ Error: {e}")
        
        if i < len(demos):
            input("\nPress Enter for next demo...")
    
    print(f"\n{'='*60}")
    print("Demo complete!")
    print(f"{'='*60}\n")
    
    return 0


def cmd_setup(args):
    """Setup knowledge base documents."""
    data_path = Path(args.path) if args.path else DEFAULT_DATA_PATH
    
    print(f"\n📚 Knowledge Base Setup")
    print(f"{'='*60}")
    print(f"📁 Source: {data_path}")
    print(f"📊 Index: {INDEX_NAME}")
    print()
    
    # Check if path exists
    if not data_path.exists():
        print(f"❌ Error: Directory not found: {data_path}")
        print(f"   Creating sample knowledge base...")
        
        # Create sample documents
        data_path.mkdir(parents=True, exist_ok=True)
        create_sample_docs(data_path)
        print(f"   ✅ Created sample documents in {data_path}\n")
    
    # Check Endee
    client = EndeeClient()
    if not client.health_check():
        print("❌ Error: Cannot connect to Endee server.")
        print("   Start Endee: docker-compose up -d")
        return 1
    
    print("✅ Connected to Endee\n")
    
    try:
        agent = AgentWithKnowledge(index_name=INDEX_NAME)
        count = agent.ingest_documents(str(data_path))
        
        print(f"\n🎉 Successfully ingested {count} chunks!")
        print(f"   The agent can now answer questions about this knowledge.\n")
        
        return 0
        
    except Exception as e:
        print(f"❌ Error during ingestion: {e}")
        return 1


def create_sample_docs(path: Path):
    """Create sample knowledge base documents."""
    docs = {
        "ai_basics.md": """# Artificial Intelligence Basics

Artificial Intelligence (AI) is the simulation of human intelligence by machines.

## Key Concepts

- **Machine Learning**: Systems that learn from data
- **Deep Learning**: Neural networks with many layers
- **Natural Language Processing**: Understanding human language
- **Computer Vision**: Understanding images and video

## Applications

AI is used in healthcare, finance, transportation, and many other fields.
""",
        "vector_databases.md": """# Vector Databases

Vector databases store and search high-dimensional vectors efficiently.

## How They Work

1. Convert data to vectors (embeddings)
2. Store vectors with metadata
3. Search using similarity metrics

## Endee

Endee is a high-performance vector database built in C++.
It uses HNSW indexing for fast approximate nearest neighbor search.

## Use Cases

- Semantic search
- Recommendation systems
- RAG (Retrieval Augmented Generation)
- Image similarity search
""",
        "agents.md": """# AI Agents

AI agents are systems that can perceive, reason, and act autonomously.

## ReAct Pattern

ReAct combines reasoning and acting:
1. **Think** about the problem
2. **Act** using available tools
3. **Observe** the results
4. **Repeat** until solved

## Tools

Agents can use tools like:
- Calculators
- Search engines
- APIs
- Knowledge bases

## Applications

- Customer support
- Research assistants
- Task automation
- Data analysis
"""
    }
    
    for filename, content in docs.items():
        (path / filename).write_text(content, encoding="utf-8")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="AI Agent - Intelligent reasoning with tools",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run a query
  python main.py run "What is machine learning?"
  python main.py run "Calculate 15% of 85" --verbose

  # Chat mode
  python main.py chat

  # List tools
  python main.py tools

  # Run demos
  python main.py demo

  # Setup knowledge base
  python main.py setup
  python main.py setup --path ./my_docs
        """
    )
    
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    
    # Run command (formerly ask)
    run_parser = subparsers.add_parser("run", help="Run a single query")
    run_parser.add_argument("question", type=str, help="Query to process")
    run_parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Show detailed reasoning steps"
    )
    
    # Chat command (formerly interactive)
    chat_parser = subparsers.add_parser("chat", help="Interactive chat mode")
    
    # Tools command
    tools_parser = subparsers.add_parser("tools", help="List available tools")
    
    # Demo command
    demo_parser = subparsers.add_parser("demo", help="Run demo scenarios")
    
    # Setup command (formerly ingest)
    setup_parser = subparsers.add_parser("setup", help="Setup knowledge base documents")
    setup_parser.add_argument(
        "--path", "-p",
        type=str,
        help=f"Path to documents directory (default: {DEFAULT_DATA_PATH})"
    )
    
    # Parse arguments
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        return 0
    
    # Execute command
    commands = {
        "run": cmd_run,
        "chat": cmd_chat,
        "tools": cmd_tools,
        "demo": cmd_demo,
        "setup": cmd_setup,
    }
    
    return commands[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
