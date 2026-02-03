#!/usr/bin/env python3
"""
Smart Search Engine CLI

A command-line interface for intelligent document search using Endee vector database.

Author: Sahil

Commands:
    build   - Build search index from documents
    find    - Find documents by meaning
    similar - Find documents similar to a given document
    list    - List all indexed documents
    interactive - Interactive search mode

Usage:
    python main.py build [--path PATH] [--recreate]
    python main.py find "your query here" [--k 10]
    python main.py similar <doc_id> [--k 5]
    python main.py list
    python main.py interactive
"""

import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv

env_path = Path(__file__).parent.parent / ".env"
load_dotenv(env_path)

from shared.endee_client import EndeeClient
from shared.embeddings import EmbeddingService
from app.indexer import DocumentIndexer
from app.search_engine import SemanticSearchEngine, print_results


INDEX_NAME = "smart_search_index"
DEFAULT_DATA_PATH = Path(__file__).parent / "data" / "articles"
DOCUMENT_STORE_PATH = Path(__file__).parent / "data" / "document_store.json"


def get_indexer() -> DocumentIndexer:
    """Create and return a DocumentIndexer instance."""
    client = EndeeClient()
    embedder = EmbeddingService()
    return DocumentIndexer(INDEX_NAME, client, embedder)


def get_search_engine(indexer: DocumentIndexer) -> SemanticSearchEngine:
    """Create and return a SemanticSearchEngine instance."""
    return SemanticSearchEngine(indexer)


def cmd_build(args):
    """Build search index from documents."""
    data_path = Path(args.path) if args.path else DEFAULT_DATA_PATH
    
    if not data_path.exists():
        print(f"❌ Error: Directory not found: {data_path}")
        return 1
    
    print(f"\n🔍 Smart Search Engine - Building Index")
    print(f"{'='*50}")
    print(f"📁 Source: {data_path}")
    print(f"📊 Index: {INDEX_NAME}")
    print()
    
    # Check Endee connection
    indexer = get_indexer()
    if not indexer.client.health_check():
        print("❌ Error: Cannot connect to Endee server.")
        print("   Make sure Endee is running: docker-compose up -d")
        return 1
    
    print("✅ Connected to Endee\n")
    
    indexer.create_index(recreate=args.recreate)
    count = indexer.index_from_directory(str(data_path))
    
    if count > 0:
        indexer.save_document_store(str(DOCUMENT_STORE_PATH))
        print(f"\n🎉 Successfully indexed {count} documents!")
    else:
        print("\n⚠️  No documents were indexed.")
    
    return 0


def cmd_find(args):
    """Find documents by meaning."""
    query = args.query
    k = args.k
    
    print(f"\n🔍 Smart Search")
    print(f"{'='*50}")
    print(f"📝 Query: \"{query}\"")
    print(f"🔢 Results: top {k}")
    print()
    
    indexer = get_indexer()
    
    if not indexer.client.health_check():
        print("❌ Error: Cannot connect to Endee server.")
        return 1
    
    if DOCUMENT_STORE_PATH.exists():
        indexer.load_document_store(str(DOCUMENT_STORE_PATH))
    else:
        print("⚠️  Document store not found. Run 'index' command first.")
        print("   Searching will return IDs only without document content.")
    
    engine = get_search_engine(indexer)
    
    print("🔎 Searching...")
    results = engine.search(query, k=k)
    
    print_results(results, show_content=args.show_content)
    
    return 0


def cmd_similar(args):
    """Find documents similar to a given document."""
    doc_id = args.doc_id
    k = args.k
    
    print(f"\n🔍 Find Similar Documents")
    print(f"{'='*50}")
    print(f"📄 Reference Document: {doc_id}")
    print(f"🔢 Results: top {k}")
    print()
    
    indexer = get_indexer()
    
    if not indexer.client.health_check():
        print("❌ Error: Cannot connect to Endee server.")
        return 1
    
    if DOCUMENT_STORE_PATH.exists():
        indexer.load_document_store(str(DOCUMENT_STORE_PATH))
    else:
        print("❌ Error: Document store not found. Run 'index' command first.")
        return 1
    
    doc = indexer.get_document(doc_id)
    if not doc:
        print(f"❌ Error: Document not found: {doc_id}")
        print("\nAvailable documents:")
        for d in indexer.get_all_documents():
            print(f"   - {d.id}: {d.title}")
        return 1
    
    print(f"📖 \"{doc.title}\"")
    
    engine = get_search_engine(indexer)
    results = engine.find_similar(doc_id, k=k)
    
    print_results(results, show_content=False)
    
    return 0


def cmd_list(args):
    """List all indexed documents."""
    print(f"\n📋 Indexed Documents")
    print(f"{'='*50}")
    
    indexer = get_indexer()
    
    if not indexer.client.health_check():
        print("❌ Error: Cannot connect to Endee server.")
        return 1
    
    # Load document store
    if DOCUMENT_STORE_PATH.exists():
        indexer.load_document_store(str(DOCUMENT_STORE_PATH))
    else:
        print("⚠️  No documents indexed yet. Run 'index' command first.")
        return 0
    
    docs = indexer.get_all_documents()
    
    if not docs:
        print("No documents found.")
        return 0
    
    print(f"\nFound {len(docs)} documents:\n")
    
    for doc in docs:
        preview = doc.content[:100] + "..." if len(doc.content) > 100 else doc.content
        preview = preview.replace("\n", " ")
        print(f"📄 {doc.id}")
        print(f"   Title: {doc.title}")
        print(f"   Preview: {preview}")
        print()
    
    return 0


def cmd_interactive(args):
    """Interactive search mode."""
    print(f"\n🔍 Semantic Search - Interactive Mode")
    print(f"{'='*50}")
    print("Enter your search queries. Type 'quit' or 'exit' to stop.")
    print("Type 'help' for more commands.\n")
    
    indexer = get_indexer()
    
    if not indexer.client.health_check():
        print("❌ Error: Cannot connect to Endee server.")
        return 1
    
    if DOCUMENT_STORE_PATH.exists():
        indexer.load_document_store(str(DOCUMENT_STORE_PATH))
    else:
        print("⚠️  Document store not found. Run 'index' command first.")
        return 1
    
    engine = get_search_engine(indexer)
    
    while True:
        try:
            query = input("\n🔎 Search: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n\n👋 Goodbye!")
            break
        
        if not query:
            continue
        
        if query.lower() in ["quit", "exit", "q"]:
            print("👋 Goodbye!")
            break
        
        if query.lower() == "help":
            print("\nCommands:")
            print("  <query>     - Search for documents")
            print("  /similar <id> - Find similar documents")
            print("  /list       - List all documents")
            print("  /k <num>    - Set number of results (default: 5)")
            print("  quit/exit   - Exit interactive mode")
            continue
        
        if query.startswith("/similar "):
            doc_id = query[9:].strip()
            try:
                results = engine.find_similar(doc_id, k=5)
                print_results(results)
            except ValueError as e:
                print(f"❌ Error: {e}")
            continue
        
        if query == "/list":
            docs = indexer.get_all_documents()
            print(f"\n📋 {len(docs)} documents:")
            for doc in docs:
                print(f"   - {doc.id}: {doc.title}")
            continue
        
        results = engine.search(query, k=5)
        print_results(results, show_content=False)
    
    return 0


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Smart Search Engine - Find documents by meaning using Endee",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py build                    # Build index from sample articles
  python main.py build --path ./my_docs   # Build index from custom directory
  python main.py build --recreate         # Rebuild index from scratch
  
  python main.py find "machine learning"
  python main.py find "how do neural networks work" --k 5
  python main.py find "AI applications" --show-content
  
  python main.py similar machine_learning --k 3
  
  python main.py list
  
  python main.py interactive
        """
    )
    
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    
    # Build command (formerly index)
    build_parser = subparsers.add_parser("build", help="Build search index from documents")
    build_parser.add_argument(
        "--path", "-p",
        type=str,
        help=f"Path to documents directory (default: {DEFAULT_DATA_PATH})"
    )
    build_parser.add_argument(
        "--recreate", "-r",
        action="store_true",
        help="Delete existing index and rebuild"
    )
    
    # Find command (formerly search)
    find_parser = subparsers.add_parser("find", help="Find documents by meaning")
    find_parser.add_argument("query", type=str, help="Search query")
    find_parser.add_argument(
        "--k", "-k",
        type=int,
        default=5,
        help="Number of results to return (default: 5)"
    )
    find_parser.add_argument(
        "--show-content", "-c",
        action="store_true",
        help="Show document content preview"
    )
    
    similar_parser = subparsers.add_parser("similar", help="Find similar documents")
    similar_parser.add_argument("doc_id", type=str, help="Document ID to find similar documents for")
    similar_parser.add_argument(
        "--k", "-k",
        type=int,
        default=5,
        help="Number of similar documents to return (default: 5)"
    )
    
    list_parser = subparsers.add_parser("list", help="List all indexed documents")
    
    interactive_parser = subparsers.add_parser("interactive", help="Interactive search mode")
    
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        return 0
    
    commands = {
        "build": cmd_build,
        "find": cmd_find,
        "similar": cmd_similar,
        "list": cmd_list,
        "interactive": cmd_interactive,
    }
    
    return commands[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
