#!/usr/bin/env python3
"""
Knowledge Assistant CLI

An intelligent Q&A system powered by RAG (Retrieval-Augmented Generation).
Uses Endee vector database for retrieval and Groq LLM for generation.

Author: Sahil

Commands:
    load        - Load documents into the knowledge base
    ask         - Ask a single question
    chat        - Interactive chat mode
    stats       - Show system statistics
    clear       - Clear the knowledge base

Usage:
    python main.py load [--path PATH] [--recreate]
    python main.py ask "your question here" [--k 5]
    python main.py chat
    python main.py stats
    python main.py clear
"""

import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv

env_path = Path(__file__).parent.parent / ".env"
load_dotenv(env_path)

from shared.endee_client import EndeeClient
from app.rag import RAGSystem, RAGResponse


INDEX_NAME = "knowledge_assistant_db"
DEFAULT_DATA_PATH = Path(__file__).parent / "data" / "knowledge_base"
DEFAULT_CHUNK_SIZE = 500
DEFAULT_CHUNK_OVERLAP = 50
DEFAULT_TOP_K = 5


def get_rag_system() -> RAGSystem:
    """Create and return a RAGSystem instance."""
    return RAGSystem(
        index_name=INDEX_NAME,
        chunk_size=DEFAULT_CHUNK_SIZE,
        chunk_overlap=DEFAULT_CHUNK_OVERLAP,
        top_k=DEFAULT_TOP_K,
        data_dir=str(Path(__file__).parent / "data")
    )


def print_response(response: RAGResponse, show_sources: bool = True, show_stats: bool = False):
    """Pretty print a RAG response."""
    print(f"\n💬 Answer:\n")
    print(response.answer)
    
    if show_sources and response.sources:
        print(f"\n📚 Sources:")
        seen_docs = set()
        for source in response.sources:
            doc_title = source.chunk.doc_title
            if doc_title not in seen_docs:
                seen_docs.add(doc_title)
                print(f"   • {doc_title} (relevance: {source.score:.3f})")
    
    if show_stats:
        print(f"\n📊 Stats:")
        print(f"   • Model: {response.model}")
        print(f"   • Tokens: {response.tokens_used.get('total_tokens', 'N/A')}")
        if response.retrieval_time_ms > 0:
            print(f"   • Retrieval: {response.retrieval_time_ms:.1f}ms")
        if response.generation_time_ms > 0:
            print(f"   • Generation: {response.generation_time_ms:.1f}ms")


def cmd_load(args):
    """Load documents into the knowledge base."""
    data_path = Path(args.path) if args.path else DEFAULT_DATA_PATH
    
    if not data_path.exists():
        print(f"❌ Error: Directory not found: {data_path}")
        return 1
    
    print(f"\n📚 Knowledge Assistant - Loading Documents")
    print(f"{'='*50}")
    print(f"📁 Source: {data_path}")
    print(f"📊 Index: {INDEX_NAME}")
    print(f"🔪 Chunk size: {DEFAULT_CHUNK_SIZE} characters")
    print()
    
    rag = get_rag_system()
    if not rag.vector_store.client.health_check():
        print("❌ Error: Cannot connect to Endee server.")
        print("   Make sure Endee is running: docker-compose up -d")
        return 1
    
    print("✅ Connected to Endee\n")
    
    try:
        count = rag.ingest_directory(str(data_path), recreate_index=args.recreate)
        
        if count > 0:
            print(f"\n🎉 Successfully loaded {count} chunks!")
            
            stats = rag.get_stats()
            print(f"\n📊 Knowledge Base Stats:")
            print(f"   • Total chunks: {stats['total_chunks']}")
            print(f"   • Documents: {stats['total_documents']}")
            print(f"   • Avg chunk size: {stats['avg_chunk_size']} chars")
        else:
            print("\n⚠️  No documents were loaded.")
        
        return 0
        
    except Exception as e:
        print(f"❌ Error during loading: {e}")
        return 1


def cmd_ask(args):
    """Ask a single question."""
    question = args.question
    
    print(f"\n🤖 Knowledge Assistant")
    print(f"{'='*50}")
    print(f"❓ Question: {question}")
    
    rag = get_rag_system()
    
    if not rag.vector_store.client.health_check():
        print("\n❌ Error: Cannot connect to Endee server.")
        return 1
    
    if not rag.load_existing():
        print("\n⚠️  Knowledge base is empty. Run 'ingest' command first.")
        return 1
    
    try:
        print("\n🔄 Thinking...")
        response = rag.ask(question, top_k=args.k)
        print_response(response, show_sources=args.sources, show_stats=args.stats)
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
    print(f"\n🤖 Knowledge Assistant - Chat Mode")
    print(f"{'='*50}")
    print("Ask questions about the knowledge base.")
    print("Commands: /clear (clear history), /stats, /help, /quit")
    print()
    
    rag = get_rag_system()
    
    if not rag.vector_store.client.health_check():
        print("❌ Error: Cannot connect to Endee server.")
        return 1
    
    if not rag.load_existing():
        print("⚠️  Knowledge base is empty. Run 'load' command first.")
        return 1
    
    stats = rag.get_stats()
    print(f"📚 Loaded {stats['total_chunks']} chunks from {stats['total_documents']} documents\n")
    
    while True:
        try:
            user_input = input("❓ You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n\n👋 Goodbye!")
            break
        
        if not user_input:
            continue
        
        if user_input.lower() in ["/quit", "/exit", "/q"]:
            print("👋 Goodbye!")
            break
        
        if user_input.lower() == "/help":
            print("\nCommands:")
            print("  /clear  - Clear conversation history")
            print("  /stats  - Show system statistics")
            print("  /quit   - Exit interactive mode")
            print("\nJust type your question to ask the AI!\n")
            continue
        
        if user_input.lower() == "/clear":
            rag.clear_chat_history()
            print("🧹 Conversation history cleared.\n")
            continue
        
        if user_input.lower() == "/stats":
            stats = rag.get_stats()
            print(f"\n📊 System Stats:")
            print(f"   • Index: {stats['index_name']}")
            print(f"   • Chunks: {stats['total_chunks']}")
            print(f"   • Documents: {stats['total_documents']}")
            print(f"   • Avg chunk size: {stats['avg_chunk_size']} chars")
            print(f"   • Conversation turns: {len(rag.pipeline.conversation_history)}\n")
            continue
        
        try:
            response = rag.chat(user_input)
            print(f"\n🤖 Assistant: {response.answer}")
            
            if response.sources:
                sources = set(s.chunk.doc_title for s in response.sources[:3])
                print(f"   📚 Sources: {', '.join(sources)}")
            print()
            
        except ValueError as e:
            print(f"\n❌ Configuration error: {e}")
            print("   Make sure GROQ_API_KEY is set in your .env file\n")
        except Exception as e:
            print(f"\n❌ Error: {e}\n")
    
    return 0


def cmd_stats(args):
    """Show system statistics."""
    print(f"\n📊 RAG System Statistics")
    print(f"{'='*50}")
    
    rag = get_rag_system()
    
    if not rag.vector_store.client.health_check():
        print("❌ Endee: Not connected")
        print("   Run: docker-compose up -d")
        return 1
    
    print("✅ Endee: Connected")
    
    if rag.load_existing():
        stats = rag.get_stats()
        print(f"\n📚 Knowledge Base:")
        print(f"   • Index name: {stats['index_name']}")
        print(f"   • Total chunks: {stats['total_chunks']}")
        print(f"   • Documents: {stats['total_documents']}")
        print(f"   • Avg chunk size: {stats['avg_chunk_size']} chars")
        
        if 'documents' in stats:
            print(f"\n📄 Documents:")
            for doc in stats['documents']:
                print(f"   • {doc}")
    else:
        print("\n📚 Knowledge Base: Empty")
        print("   Run 'ingest' command to add documents")
    
    try:
        from app.llm import GroqLLM
        llm = GroqLLM()
        print(f"\n🤖 LLM:")
        print(f"   • Provider: Groq")
        print(f"   • Model: {llm.model}")
        print(f"   • Status: Connected")
    except Exception as e:
        print(f"\n🤖 LLM: Not configured")
        print(f"   Set GROQ_API_KEY in .env file")
    
    print()
    return 0


def cmd_clear(args):
    """Clear the knowledge base."""
    print(f"\n🗑️  Clear Knowledge Base")
    print(f"{'='*50}")
    
    if not args.yes:
        confirm = input("Are you sure you want to clear all data? (y/N): ")
        if confirm.lower() != 'y':
            print("Cancelled.")
            return 0
    
    rag = get_rag_system()
    
    if not rag.vector_store.client.health_check():
        print("❌ Error: Cannot connect to Endee server.")
        return 1
    
    try:
        rag.vector_store.clear()
        
        metadata_path = Path(__file__).parent / "data" / "chunks_metadata.json"
        if metadata_path.exists():
            metadata_path.unlink()
        
        print("✅ Knowledge base cleared.")
        return 0
        
    except Exception as e:
        print(f"❌ Error: {e}")
        return 1


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Knowledge Assistant - Ask questions using Endee and Groq",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py load                        # Load from default knowledge_base folder
  python main.py load --path ./my_docs       # Load from custom directory
  python main.py load --recreate             # Rebuild index from scratch

  python main.py ask "What is machine learning?"
  python main.py ask "Explain deep learning" --k 10 --sources
  python main.py ask "What are LLMs?" --stats

  python main.py chat

  python main.py stats
  python main.py clear
        """
    )
    
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    
    # Load command (formerly ingest)
    load_parser = subparsers.add_parser("load", help="Load documents into knowledge base")
    load_parser.add_argument(
        "--path", "-p",
        type=str,
        help=f"Path to documents directory (default: {DEFAULT_DATA_PATH})"
    )
    load_parser.add_argument(
        "--recreate", "-r",
        action="store_true",
        help="Delete existing index and rebuild"
    )
    
    # Ask command (formerly query)
    ask_parser = subparsers.add_parser("ask", help="Ask a single question")
    ask_parser.add_argument("question", type=str, help="Question to ask")
    ask_parser.add_argument(
        "--k", "-k",
        type=int,
        default=DEFAULT_TOP_K,
        help=f"Number of chunks to retrieve (default: {DEFAULT_TOP_K})"
    )
    ask_parser.add_argument(
        "--sources", "-s",
        action="store_true",
        default=True,
        help="Show source documents (default: True)"
    )
    ask_parser.add_argument(
        "--no-sources",
        action="store_false",
        dest="sources",
        help="Hide source documents"
    )
    ask_parser.add_argument(
        "--stats",
        action="store_true",
        help="Show performance statistics"
    )
    
    # Chat command (formerly interactive)
    chat_parser = subparsers.add_parser("chat", help="Interactive chat mode")
    
    stats_parser = subparsers.add_parser("stats", help="Show system statistics")
    
    clear_parser = subparsers.add_parser("clear", help="Clear the knowledge base")
    clear_parser.add_argument(
        "--yes", "-y",
        action="store_true",
        help="Skip confirmation prompt"
    )
    
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        return 0
    
    commands = {
        "load": cmd_load,
        "ask": cmd_ask,
        "chat": cmd_chat,
        "stats": cmd_stats,
        "clear": cmd_clear,
    }
    
    return commands[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
