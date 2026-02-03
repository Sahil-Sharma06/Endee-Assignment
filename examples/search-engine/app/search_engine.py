"""Semantic search engine using Endee vector database."""

import sys
from pathlib import Path
from typing import List, Optional, Dict, Any
from dataclasses import dataclass

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from shared.endee_client import EndeeClient, get_client, SearchResult
from shared.embeddings import EmbeddingService, get_embedder
from app.indexer import Document, DocumentIndexer


@dataclass
class SemanticSearchResult:
    """Represents a semantic search result with document and score."""
    document: Document
    score: float
    rank: int
    
    def __str__(self) -> str:
        return f"[{self.rank}] (score: {self.score:.4f}) {self.document.title}"


class SemanticSearchEngine:
    """Semantic search engine using Endee vector database."""
    
    def __init__(
        self,
        indexer: DocumentIndexer,
        endee_client: Optional[EndeeClient] = None,
        embedder: Optional[EmbeddingService] = None
    ):
        self.indexer = indexer
        self.client = endee_client or indexer.client
        self.embedder = embedder or indexer.embedder
        self.index_name = indexer.index_name
    
    def search(
        self,
        query: str,
        k: int = 10,
        min_score: Optional[float] = None,
        ef: Optional[int] = None
    ) -> List[SemanticSearchResult]:
        query_embedding = self.embedder.embed(query)
        
        results = self.client.search(
            index_name=self.index_name,
            query_vector=query_embedding,
            k=k,
            ef=ef
        )
        
        search_results = []
        for rank, result in enumerate(results, start=1):
            doc = self.indexer.get_document(result.id)
            
            if doc is None:
                doc = Document(
                    id=result.id,
                    title=f"Document {result.id}",
                    content="[Content not available]"
                )
            
            if min_score is not None and result.score < min_score:
                continue
            
            search_results.append(SemanticSearchResult(
                document=doc,
                score=result.score,
                rank=rank
            ))
        
        return search_results
    
    def search_with_context(
        self,
        query: str,
        k: int = 5,
        context_length: int = 200
    ) -> List[Dict[str, Any]]:
        results = self.search(query, k=k)
        
        formatted_results = []
        for result in results:
            content = result.document.content
            preview = content[:context_length] + "..." if len(content) > context_length else content
            
            formatted_results.append({
                "rank": result.rank,
                "title": result.document.title,
                "preview": preview,
                "score": result.score,
                "id": result.document.id,
                "content": content,
                "metadata": result.document.metadata
            })
        
        return formatted_results
    
    def find_similar(
        self,
        doc_id: str,
        k: int = 5,
        exclude_self: bool = True
    ) -> List[SemanticSearchResult]:
        doc = self.indexer.get_document(doc_id)
        if doc is None:
            raise ValueError(f"Document not found: {doc_id}")
        
        results = self.search(doc.text_for_embedding, k=k + (1 if exclude_self else 0))
        
        if exclude_self:
            results = [r for r in results if r.document.id != doc_id][:k]
            for i, result in enumerate(results, start=1):
                result.rank = i
        
        return results
    
    def multi_query_search(
        self,
        queries: List[str],
        k: int = 10,
        aggregation: str = "max"
    ) -> List[SemanticSearchResult]:
        doc_scores: Dict[str, List[float]] = {}
        doc_map: Dict[str, Document] = {}
        
        for query in queries:
            results = self.search(query, k=k)
            for result in results:
                doc_id = result.document.id
                if doc_id not in doc_scores:
                    doc_scores[doc_id] = []
                    doc_map[doc_id] = result.document
                doc_scores[doc_id].append(result.score)
        
        aggregated = []
        for doc_id, scores in doc_scores.items():
            if aggregation == "max":
                final_score = max(scores)
            elif aggregation == "avg":
                final_score = sum(scores) / len(scores)
            else:
                final_score = sum(scores)
            
            aggregated.append((doc_id, final_score))
        
        aggregated.sort(key=lambda x: x[1], reverse=True)
        
        results = []
        for rank, (doc_id, score) in enumerate(aggregated[:k], start=1):
            results.append(SemanticSearchResult(
                document=doc_map[doc_id],
                score=score,
                rank=rank
            ))
        
        return results


def print_results(results: List[SemanticSearchResult], show_content: bool = False) -> None:
    if not results:
        print("No results found.")
        return
    
    print(f"\n{'='*60}")
    print(f"Found {len(results)} results:")
    print('='*60)
    
    for result in results:
        print(f"\n📄 [{result.rank}] {result.document.title}")
        print(f"   Score: {result.score:.4f}")
        print(f"   ID: {result.document.id}")
        
        if show_content:
            content = result.document.content
            preview = content[:300] + "..." if len(content) > 300 else content
            print(f"   Content: {preview}")
        
        if result.document.metadata:
            source = result.document.metadata.get("source", "")
            if source:
                print(f"   Source: {source}")
    
    print(f"\n{'='*60}\n")


if __name__ == "__main__":
    print("Testing Semantic Search Engine...")
    print("Note: Run indexer.py first to index documents.\n")
    
    try:
        from app.indexer import Document
        
        indexer = DocumentIndexer("test_articles")
        
        docs = [
            Document(
                id="ai_intro",
                title="Introduction to Artificial Intelligence",
                content="""Artificial intelligence (AI) is the simulation of human intelligence 
                processes by computer systems. These processes include learning, reasoning, 
                and self-correction. AI applications include expert systems, natural language 
                processing, speech recognition, and machine vision."""
            ),
            Document(
                id="ml_basics",
                title="Machine Learning Basics",
                content="""Machine learning is a type of artificial intelligence that allows 
                software applications to become more accurate at predicting outcomes without 
                being explicitly programmed. Machine learning algorithms use historical data 
                as input to predict new output values."""
            ),
            Document(
                id="deep_learning",
                title="Deep Learning Explained",
                content="""Deep learning is a subset of machine learning that uses neural 
                networks with many layers. These deep neural networks can learn complex 
                patterns in large amounts of data. Applications include image recognition, 
                natural language processing, and autonomous vehicles."""
            ),
            Document(
                id="nlp_overview",
                title="Natural Language Processing",
                content="""Natural Language Processing (NLP) is a branch of AI that helps 
                computers understand, interpret, and manipulate human language. NLP combines 
                computational linguistics with machine learning and deep learning models."""
            ),
        ]
        
        indexer.create_index(recreate=True)
        indexer.index_documents(docs)
        
        engine = SemanticSearchEngine(indexer)
        
        queries = [
            "How do computers understand human language?",
            "What is the difference between AI and machine learning?",
            "Neural networks and deep learning applications",
        ]
        
        for query in queries:
            print(f"\n🔍 Query: '{query}'")
            results = engine.search(query, k=3)
            print_results(results, show_content=False)
            
    except Exception as e:
        print(f"\n⚠️  Error: {e}")
        print("   Make sure Endee is running: docker-compose up -d")
