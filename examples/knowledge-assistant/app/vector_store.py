"""Vector store wrapper around Endee for RAG."""

import json
import sys
from pathlib import Path
from typing import List, Optional, Dict, Any
from dataclasses import dataclass

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from shared.endee_client import EndeeClient, get_client, SearchResult
from shared.embeddings import EmbeddingService, get_embedder
from app.document_processor import TextChunk, Document


@dataclass
class RetrievedChunk:
    """A chunk retrieved from the vector store with its score."""
    chunk: TextChunk
    score: float
    rank: int


class VectorStore:
    """Vector store for RAG using Endee."""
    
    def __init__(
        self,
        index_name: str,
        endee_client: Optional[EndeeClient] = None,
        embedder: Optional[EmbeddingService] = None,
        metadata_path: Optional[str] = None
    ):
        self.index_name = index_name
        self.client = endee_client or get_client()
        self.embedder = embedder or get_embedder()
        self.metadata_path = metadata_path
        
        # In-memory chunk store
        self._chunks: Dict[str, TextChunk] = {}
    
    def create_index(self, recreate: bool = False) -> bool:
        if self.client.index_exists(self.index_name):
            if recreate:
                print(f"🗑️  Deleting existing index: {self.index_name}")
                self.client.delete_index(self.index_name)
                self._chunks.clear()
            else:
                print(f"📋 Index '{self.index_name}' already exists")
                return False
        
        print(f"📦 Creating index: {self.index_name}")
        self.client.create_index(
            index_name=self.index_name,
            dimension=self.embedder.dimension,
            space_type="cosine",
            M=16,
            ef_con=200,
            precision="float32"
        )
        print(f"✅ Index created (dimension: {self.embedder.dimension})")
        return True
    
    def add_chunks(
        self,
        chunks: List[TextChunk],
        batch_size: int = 50,
        show_progress: bool = True
    ) -> int:
        """
        Add chunks to the vector store.
        
        Args:
            chunks: List of TextChunk objects
            batch_size: Batch size for insertion
            show_progress: Show progress information
        
        Returns:
            Number of chunks added
        """
        if not chunks:
            return 0
        
        total = len(chunks)
        if show_progress:
            print(f"📄 Adding {total} chunks to vector store...")
        
        # Generate embeddings
        texts = [chunk.content for chunk in chunks]
        embeddings = self.embedder.embed_batch(texts, show_progress=show_progress)
        
        # Store chunks in memory
        for chunk in chunks:
            self._chunks[chunk.id] = chunk
        
        # Insert into Endee in batches
        added = 0
        for i in range(0, total, batch_size):
            batch_chunks = chunks[i:i + batch_size]
            batch_embeddings = embeddings[i:i + batch_size]
            
            vectors = [
                {"id": chunk.id, "vector": emb}
                for chunk, emb in zip(batch_chunks, batch_embeddings)
            ]
            
            self.client.insert_vectors(self.index_name, vectors, use_msgpack=False)
            added += len(batch_chunks)
            
            if show_progress:
                print(f"   Added {added}/{total} chunks")
        
        # Save metadata
        if self.metadata_path:
            self.save_metadata()
        
        if show_progress:
            print(f"✅ Successfully added {added} chunks")
        
        return added
    
    def add_chunk(self, chunk: TextChunk) -> bool:
        """Add a single chunk to the store."""
        embedding = self.embedder.embed(chunk.content)
        self._chunks[chunk.id] = chunk
        
        self.client.insert_vectors(
            self.index_name,
            [{"id": chunk.id, "vector": embedding}],
            use_msgpack=False
        )
        
        return True
    
    def search(
        self,
        query: str,
        k: int = 5,
        min_score: Optional[float] = None,
        ef: Optional[int] = None
    ) -> List[RetrievedChunk]:
        """
        Search for relevant chunks.
        
        Args:
            query: Search query text
            k: Number of chunks to retrieve
            min_score: Minimum similarity score
            ef: Search quality parameter
        
        Returns:
            List of RetrievedChunk objects
        """
        # Generate query embedding
        query_embedding = self.embedder.embed(query)
        
        # Search in Endee
        results = self.client.search(
            index_name=self.index_name,
            query_vector=query_embedding,
            k=k,
            ef=ef
        )
        
        # Convert to RetrievedChunk
        retrieved = []
        for rank, result in enumerate(results, start=1):
            chunk = self._chunks.get(result.id)
            
            if chunk is None:
                # Create placeholder if not in memory
                chunk = TextChunk(
                    id=result.id,
                    content="[Content not loaded]",
                    doc_id="unknown",
                    doc_title="Unknown",
                    chunk_index=0,
                    start_char=0,
                    end_char=0
                )
            
            if min_score is not None and result.score < min_score:
                continue
            
            retrieved.append(RetrievedChunk(
                chunk=chunk,
                score=result.score,
                rank=rank
            ))
        
        return retrieved
    
    def search_with_context(
        self,
        query: str,
        k: int = 5,
        context_window: int = 0
    ) -> List[RetrievedChunk]:
        """
        Search and optionally include surrounding chunks for more context.
        
        Args:
            query: Search query
            k: Number of results
            context_window: Number of surrounding chunks to include (0 = none)
        
        Returns:
            Retrieved chunks with optional context
        """
        results = self.search(query, k=k)
        
        if context_window == 0:
            return results
        
        # Expand with surrounding chunks
        expanded = []
        seen_ids = set()
        
        for result in results:
            doc_id = result.chunk.doc_id
            chunk_idx = result.chunk.chunk_index
            
            # Get surrounding chunk IDs
            for offset in range(-context_window, context_window + 1):
                target_idx = chunk_idx + offset
                if target_idx < 0:
                    continue
                
                chunk_id = f"{doc_id}_chunk_{target_idx}"
                
                if chunk_id in seen_ids:
                    continue
                seen_ids.add(chunk_id)
                
                chunk = self._chunks.get(chunk_id)
                if chunk:
                    # Use original score for the main chunk, reduced for context
                    score = result.score if offset == 0 else result.score * 0.5
                    expanded.append(RetrievedChunk(
                        chunk=chunk,
                        score=score,
                        rank=len(expanded) + 1
                    ))
        
        # Re-sort by score
        expanded.sort(key=lambda x: x.score, reverse=True)
        for i, item in enumerate(expanded, start=1):
            item.rank = i
        
        return expanded[:k + context_window * 2]
    
    def get_chunk(self, chunk_id: str) -> Optional[TextChunk]:
        """Get a chunk by ID."""
        return self._chunks.get(chunk_id)
    
    def get_all_chunks(self) -> List[TextChunk]:
        """Get all stored chunks."""
        return list(self._chunks.values())
    
    def get_chunks_by_document(self, doc_id: str) -> List[TextChunk]:
        """Get all chunks from a specific document."""
        return [
            chunk for chunk in self._chunks.values()
            if chunk.doc_id == doc_id
        ]
    
    def delete_chunk(self, chunk_id: str) -> bool:
        """Delete a chunk from the store."""
        if chunk_id in self._chunks:
            del self._chunks[chunk_id]
            self.client.delete_vector(self.index_name, chunk_id)
            return True
        return False
    
    def clear(self) -> bool:
        """Clear all chunks and recreate index."""
        self._chunks.clear()
        return self.create_index(recreate=True)
    
    # ==================== Persistence ====================
    
    def save_metadata(self, path: Optional[str] = None) -> None:
        """Save chunk metadata to a JSON file."""
        save_path = path or self.metadata_path
        if not save_path:
            return
        
        data = {}
        for chunk_id, chunk in self._chunks.items():
            data[chunk_id] = {
                "id": chunk.id,
                "content": chunk.content,
                "doc_id": chunk.doc_id,
                "doc_title": chunk.doc_title,
                "chunk_index": chunk.chunk_index,
                "start_char": chunk.start_char,
                "end_char": chunk.end_char,
                "metadata": chunk.metadata
            }
        
        with open(save_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        
        print(f"💾 Saved {len(data)} chunks to {save_path}")
    
    def load_metadata(self, path: Optional[str] = None) -> int:
        """Load chunk metadata from a JSON file."""
        load_path = path or self.metadata_path
        if not load_path:
            return 0
        
        path_obj = Path(load_path)
        if not path_obj.exists():
            return 0
        
        with open(load_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        
        for chunk_id, chunk_data in data.items():
            self._chunks[chunk_id] = TextChunk(
                id=chunk_data["id"],
                content=chunk_data["content"],
                doc_id=chunk_data["doc_id"],
                doc_title=chunk_data["doc_title"],
                chunk_index=chunk_data["chunk_index"],
                start_char=chunk_data["start_char"],
                end_char=chunk_data["end_char"],
                metadata=chunk_data.get("metadata", {})
            )
        
        print(f"📂 Loaded {len(data)} chunks from {load_path}")
        return len(data)
    
    # ==================== Stats ====================
    
    def get_stats(self) -> Dict[str, Any]:
        """Get statistics about the vector store."""
        chunks = list(self._chunks.values())
        
        if not chunks:
            return {
                "total_chunks": 0,
                "total_documents": 0,
                "avg_chunk_size": 0
            }
        
        doc_ids = set(chunk.doc_id for chunk in chunks)
        total_chars = sum(len(chunk.content) for chunk in chunks)
        
        return {
            "total_chunks": len(chunks),
            "total_documents": len(doc_ids),
            "avg_chunk_size": total_chars // len(chunks),
            "documents": list(doc_ids)
        }


def format_retrieved_chunks(chunks: List[RetrievedChunk], show_content: bool = True) -> str:
    """Format retrieved chunks for display."""
    if not chunks:
        return "No chunks retrieved."
    
    lines = [f"Retrieved {len(chunks)} chunks:\n"]
    
    for rc in chunks:
        lines.append(f"[{rc.rank}] Score: {rc.score:.4f}")
        lines.append(f"    Document: {rc.chunk.doc_title}")
        lines.append(f"    Chunk ID: {rc.chunk.id}")
        
        if show_content:
            preview = rc.chunk.content[:200] + "..." if len(rc.chunk.content) > 200 else rc.chunk.content
            preview = preview.replace("\n", " ")
            lines.append(f"    Content: {preview}")
        
        lines.append("")
    
    return "\n".join(lines)


if __name__ == "__main__":
    # Test the vector store
    print("Testing Vector Store...")
    
    from app.document_processor import DocumentProcessor, Document
    
    # Create test document
    doc = Document(
        id="test_doc",
        title="AI Overview",
        content="""
        Artificial Intelligence is transforming the world.
        Machine learning enables computers to learn from data.
        Deep learning uses neural networks with many layers.
        Natural language processing helps computers understand text.
        Computer vision enables machines to interpret images.
        """,
        source="test"
    )
    
    # Process into chunks
    processor = DocumentProcessor(chunk_size=100, chunk_overlap=20)
    chunks = processor.process_document(doc)
    
    print(f"📄 Created {len(chunks)} chunks")
    
    try:
        # Create vector store
        store = VectorStore("test_rag_store")
        store.create_index(recreate=True)
        
        # Add chunks
        store.add_chunks(chunks)
        
        # Search
        query = "How do machines understand language?"
        print(f"\n🔍 Searching: '{query}'")
        
        results = store.search(query, k=3)
        print(format_retrieved_chunks(results))
        
        # Stats
        stats = store.get_stats()
        print(f"📊 Stats: {stats}")
        
    except Exception as e:
        print(f"\n⚠️  Error: {e}")
        print("   Make sure Endee is running: docker-compose up -d")
