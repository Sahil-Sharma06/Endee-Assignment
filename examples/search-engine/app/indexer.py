"""Document indexer for Endee vector database."""

import os
import sys
from pathlib import Path
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from shared.endee_client import EndeeClient, get_client
from shared.embeddings import EmbeddingService, get_embedder


@dataclass
class Document:
    """Represents a document to be indexed."""
    id: str
    title: str
    content: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    @property
    def text_for_embedding(self) -> str:
        """Get the text to be embedded (title + content)."""
        return f"{self.title}\n\n{self.content}"


class DocumentIndexer:
    """Indexes documents into Endee for semantic search."""
    
    def __init__(
        self,
        index_name: str,
        endee_client: Optional[EndeeClient] = None,
        embedder: Optional[EmbeddingService] = None
    ):
        self.index_name = index_name
        self.client = endee_client or get_client()
        self.embedder = embedder or get_embedder()
        self._document_store: Dict[str, Document] = {}
    
    def create_index(self, recreate: bool = False) -> bool:
        if self.client.index_exists(self.index_name):
            if recreate:
                print(f"🗑️  Deleting existing index: {self.index_name}")
                self.client.delete_index(self.index_name)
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
        print(f"✅ Index created with dimension {self.embedder.dimension}")
        return True
    
    def index_document(self, doc: Document) -> bool:
        embedding = self.embedder.embed(doc.text_for_embedding)
        self._document_store[doc.id] = doc
        
        self.client.insert_vectors(
            index_name=self.index_name,
            vectors=[{"id": doc.id, "vector": embedding}]
        )
        
        return True
    
    def index_documents(
        self,
        documents: List[Document],
        batch_size: int = 50,
        show_progress: bool = True
    ) -> int:
        if not documents:
            return 0
        
        total = len(documents)
        if show_progress:
            print(f"📄 Indexing {total} documents...")
        
        texts = [doc.text_for_embedding for doc in documents]
        embeddings = self.embedder.embed_batch(texts, show_progress=show_progress)
        
        for doc in documents:
            self._document_store[doc.id] = doc
        
        indexed = 0
        for i in range(0, total, batch_size):
            batch_docs = documents[i:i + batch_size]
            batch_embeddings = embeddings[i:i + batch_size]
            
            vectors = [
                {"id": doc.id, "vector": emb}
                for doc, emb in zip(batch_docs, batch_embeddings)
            ]
            
            self.client.insert_vectors(self.index_name, vectors, use_msgpack=False)
            indexed += len(batch_docs)
            
            if show_progress:
                print(f"   Indexed {indexed}/{total} documents")
        
        if show_progress:
            print(f"✅ Successfully indexed {indexed} documents")
        
        return indexed
    
    def index_from_directory(
        self,
        directory: str,
        extensions: List[str] = [".txt", ".md"],
        recursive: bool = True
    ) -> int:
        dir_path = Path(directory)
        if not dir_path.exists():
            raise FileNotFoundError(f"Directory not found: {directory}")
        
        documents = []
        pattern = "**/*" if recursive else "*"
        
        for ext in extensions:
            for file_path in dir_path.glob(f"{pattern}{ext}"):
                if file_path.is_file():
                    doc = self._load_document_from_file(file_path)
                    if doc:
                        documents.append(doc)
        
        print(f"📂 Found {len(documents)} documents in {directory}")
        return self.index_documents(documents)
    
    def _load_document_from_file(self, file_path: Path) -> Optional[Document]:
        """Load a document from a file."""
        try:
            content = file_path.read_text(encoding="utf-8")
            
            # Use filename as title (without extension)
            title = file_path.stem.replace("_", " ").replace("-", " ").title()
            
            # Generate unique ID from path
            doc_id = file_path.stem
            
            return Document(
                id=doc_id,
                title=title,
                content=content,
                metadata={
                    "source": str(file_path),
                    "extension": file_path.suffix,
                    "indexed_at": datetime.now().isoformat()
                }
            )
        except Exception as e:
            print(f"⚠️  Failed to load {file_path}: {e}")
            return None
    
    def get_document(self, doc_id: str) -> Optional[Document]:
        """Retrieve a document by ID."""
        return self._document_store.get(doc_id)
    
    def get_all_documents(self) -> List[Document]:
        """Get all indexed documents."""
        return list(self._document_store.values())
    
    def save_document_store(self, path: str) -> None:
        """Save document store to a JSON file for persistence."""
        import json
        
        data = {
            doc_id: {
                "id": doc.id,
                "title": doc.title,
                "content": doc.content,
                "metadata": doc.metadata
            }
            for doc_id, doc in self._document_store.items()
        }
        
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        
        print(f"💾 Saved {len(data)} documents to {path}")
    
    def load_document_store(self, path: str) -> int:
        """Load document store from a JSON file."""
        import json
        
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        
        for doc_id, doc_data in data.items():
            self._document_store[doc_id] = Document(
                id=doc_data["id"],
                title=doc_data["title"],
                content=doc_data["content"],
                metadata=doc_data.get("metadata", {})
            )
        
        print(f"📂 Loaded {len(data)} documents from {path}")
        return len(data)


if __name__ == "__main__":
    print("Testing Document Indexer...")
    
    # Create test documents
    docs = [
        Document(
            id="doc1",
            title="Introduction to Machine Learning",
            content="Machine learning is a subset of artificial intelligence that enables systems to learn from data."
        ),
        Document(
            id="doc2",
            title="Deep Learning Fundamentals",
            content="Deep learning uses neural networks with multiple layers to model complex patterns in data."
        ),
        Document(
            id="doc3",
            title="Natural Language Processing",
            content="NLP enables computers to understand, interpret, and generate human language."
        ),
    ]
    
    try:
        indexer = DocumentIndexer("test_articles")
        indexer.create_index(recreate=True)
        count = indexer.index_documents(docs)
        print(f"\n✅ Indexed {count} test documents")
    except Exception as e:
        print(f"\n⚠️  Could not connect to Endee: {e}")
        print("   Make sure Endee is running: docker-compose up -d")
