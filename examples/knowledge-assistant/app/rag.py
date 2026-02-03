"""RAG system combining Endee retrieval with Groq LLM generation."""

import sys
from pathlib import Path
from typing import List, Optional, Dict, Any, Tuple
from dataclasses import dataclass, field
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from app.document_processor import DocumentProcessor, TextChunk, Document
from app.vector_store import VectorStore, RetrievedChunk
from app.llm import (
    GroqLLM, 
    LLMResponse, 
    Message,
    RAG_SYSTEM_PROMPT,
    CONVERSATIONAL_RAG_SYSTEM_PROMPT,
    create_rag_prompt,
    get_llm
)


@dataclass
class RAGResponse:
    """Complete RAG response with answer and sources."""
    answer: str
    sources: List[RetrievedChunk]
    query: str
    model: str
    tokens_used: Dict[str, int]
    retrieval_time_ms: float = 0
    generation_time_ms: float = 0
    
    def format_with_sources(self) -> str:
        """Format answer with source citations."""
        lines = [self.answer, "\n", "📚 Sources:"]
        
        seen_docs = set()
        for source in self.sources:
            doc_title = source.chunk.doc_title
            if doc_title not in seen_docs:
                seen_docs.add(doc_title)
                lines.append(f"  - {doc_title} (score: {source.score:.3f})")
        
        return "\n".join(lines)


@dataclass
class ConversationTurn:
    """A single turn in a conversation."""
    role: str  # "user" or "assistant"
    content: str
    sources: List[str] = field(default_factory=list)
    timestamp: datetime = field(default_factory=datetime.now)


class RAGPipeline:
    """RAG pipeline combining Endee vector search with Groq LLM."""
    
    def __init__(
        self,
        vector_store: VectorStore,
        llm: Optional[GroqLLM] = None,
        top_k: int = 5,
        min_score: float = 0.3,
        max_context_tokens: int = 3000
    ):
        self.vector_store = vector_store
        self.llm = llm or get_llm()
        self.top_k = top_k
        self.min_score = min_score
        self.max_context_tokens = max_context_tokens
        
        # Conversation history for multi-turn chat
        self.conversation_history: List[ConversationTurn] = []
    
    def query(
        self,
        question: str,
        top_k: Optional[int] = None,
        include_sources: bool = True
    ) -> RAGResponse:
        """
        Answer a question using RAG.
        
        Args:
            question: User's question
            top_k: Override default top_k
            include_sources: Whether to include source information
        
        Returns:
            RAGResponse with answer and sources
        """
        import time
        
        k = top_k or self.top_k
        
        # Step 1: Retrieve relevant chunks
        start_time = time.time()
        retrieved_chunks = self.vector_store.search(
            query=question,
            k=k,
            min_score=self.min_score
        )
        retrieval_time = (time.time() - start_time) * 1000
        
        if not retrieved_chunks:
            return RAGResponse(
                answer="I couldn't find any relevant information in the knowledge base to answer your question.",
                sources=[],
                query=question,
                model=self.llm.model,
                tokens_used={"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                retrieval_time_ms=retrieval_time
            )
        
        # Step 2: Build context from chunks
        context = self._build_context(retrieved_chunks)
        
        # Step 3: Create prompt and generate response
        prompt = create_rag_prompt(context, question)
        
        start_time = time.time()
        response = self.llm.generate(
            prompt=prompt,
            system_prompt=RAG_SYSTEM_PROMPT,
            temperature=0.3  # Lower temperature for factual responses
        )
        generation_time = (time.time() - start_time) * 1000
        
        return RAGResponse(
            answer=response.content,
            sources=retrieved_chunks if include_sources else [],
            query=question,
            model=response.model,
            tokens_used=response.usage,
            retrieval_time_ms=retrieval_time,
            generation_time_ms=generation_time
        )
    
    def query_stream(
        self,
        question: str,
        top_k: Optional[int] = None
    ):
        """
        Stream a RAG response.
        
        Args:
            question: User's question
            top_k: Override default top_k
        
        Yields:
            Text chunks as they're generated
        """
        k = top_k or self.top_k
        
        # Retrieve chunks
        retrieved_chunks = self.vector_store.search(
            query=question,
            k=k,
            min_score=self.min_score
        )
        
        if not retrieved_chunks:
            yield "I couldn't find any relevant information to answer your question."
            return
        
        # Build context and stream response
        context = self._build_context(retrieved_chunks)
        prompt = create_rag_prompt(context, question)
        
        for chunk in self.llm.generate_stream(
            prompt=prompt,
            system_prompt=RAG_SYSTEM_PROMPT,
            temperature=0.3
        ):
            yield chunk
    
    def chat(
        self,
        message: str,
        top_k: Optional[int] = None
    ) -> RAGResponse:
        """
        Conversational RAG with history.
        
        Args:
            message: User's message
            top_k: Override top_k
        
        Returns:
            RAGResponse
        """
        k = top_k or self.top_k
        
        # Add user message to history
        self.conversation_history.append(
            ConversationTurn(role="user", content=message)
        )
        
        # Retrieve relevant chunks
        retrieved_chunks = self.vector_store.search(
            query=message,
            k=k,
            min_score=self.min_score
        )
        
        # Build context
        context = self._build_context(retrieved_chunks) if retrieved_chunks else ""
        
        # Build conversation context
        conversation_context = self._build_conversation_context()
        
        # Create enhanced prompt
        if context:
            prompt = f"""Previous conversation:
{conversation_context}

Retrieved context:
{context}

Current question: {message}

Answer based on the context and conversation:"""
        else:
            prompt = f"""Previous conversation:
{conversation_context}

Current question: {message}

Answer (note: no relevant context was found in the knowledge base):"""
        
        # Generate response
        response = self.llm.generate(
            prompt=prompt,
            system_prompt=CONVERSATIONAL_RAG_SYSTEM_PROMPT,
            temperature=0.5
        )
        
        # Add assistant response to history
        source_titles = [rc.chunk.doc_title for rc in retrieved_chunks]
        self.conversation_history.append(
            ConversationTurn(
                role="assistant",
                content=response.content,
                sources=source_titles
            )
        )
        
        return RAGResponse(
            answer=response.content,
            sources=retrieved_chunks,
            query=message,
            model=response.model,
            tokens_used=response.usage
        )
    
    def clear_history(self):
        """Clear conversation history."""
        self.conversation_history.clear()
    
    def _build_context(self, chunks: List[RetrievedChunk]) -> str:
        """Build context string from retrieved chunks."""
        context_parts = []
        total_tokens = 0
        
        for rc in chunks:
            chunk_text = f"[From: {rc.chunk.doc_title}]\n{rc.chunk.content}"
            chunk_tokens = self.llm.count_tokens(chunk_text)
            
            if total_tokens + chunk_tokens > self.max_context_tokens:
                break
            
            context_parts.append(chunk_text)
            total_tokens += chunk_tokens
        
        return "\n\n---\n\n".join(context_parts)
    
    def _build_conversation_context(self, max_turns: int = 5) -> str:
        """Build context from recent conversation history."""
        recent = self.conversation_history[-max_turns * 2:]  # User + assistant pairs
        
        lines = []
        for turn in recent[:-1]:  # Exclude current message
            role = "User" if turn.role == "user" else "Assistant"
            lines.append(f"{role}: {turn.content}")
        
        return "\n".join(lines) if lines else "(No previous conversation)"


class RAGSystem:
    """
    Complete RAG system with document ingestion and querying.
    
    Provides a high-level interface for:
    - Ingesting documents into the knowledge base
    - Querying the knowledge base
    - Managing the system
    
    Example:
        rag = RAGSystem("my_knowledge_base")
        rag.ingest_directory("./docs")
        response = rag.ask("What is AI?")
        print(response.answer)
    """
    
    def __init__(
        self,
        index_name: str,
        chunk_size: int = 500,
        chunk_overlap: int = 50,
        top_k: int = 5,
        data_dir: Optional[str] = None
    ):
        """
        Initialize the RAG system.
        
        Args:
            index_name: Name for the vector index
            chunk_size: Size of document chunks
            chunk_overlap: Overlap between chunks
            top_k: Number of chunks to retrieve
            data_dir: Directory for storing metadata
        """
        self.index_name = index_name
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.top_k = top_k
        
        # Set up data directory
        if data_dir:
            self.data_dir = Path(data_dir)
        else:
            self.data_dir = Path(__file__).parent.parent / "data"
        self.data_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize components
        self.processor = DocumentProcessor(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            strategy="sentence"
        )
        
        metadata_path = str(self.data_dir / "chunks_metadata.json")
        self.vector_store = VectorStore(
            index_name=index_name,
            metadata_path=metadata_path
        )
        
        self._llm: Optional[GroqLLM] = None
        self._pipeline: Optional[RAGPipeline] = None
    
    @property
    def llm(self) -> GroqLLM:
        """Lazy-load LLM."""
        if self._llm is None:
            self._llm = get_llm()
        return self._llm
    
    @property
    def pipeline(self) -> RAGPipeline:
        """Lazy-load RAG pipeline."""
        if self._pipeline is None:
            self._pipeline = RAGPipeline(
                vector_store=self.vector_store,
                llm=self.llm,
                top_k=self.top_k
            )
        return self._pipeline
    
    def ingest_directory(
        self,
        directory: str,
        recreate_index: bool = False
    ) -> int:
        """
        Ingest all documents from a directory.
        
        Args:
            directory: Path to documents
            recreate_index: Whether to recreate the index
        
        Returns:
            Number of chunks indexed
        """
        print(f"📂 Loading documents from: {directory}")
        
        # Load documents
        docs = self.processor.load_directory(directory)
        print(f"📄 Found {len(docs)} documents")
        
        if not docs:
            return 0
        
        # Process into chunks
        all_chunks = []
        for doc in docs:
            chunks = self.processor.process_document(doc)
            all_chunks.extend(chunks)
            print(f"   - {doc.title}: {len(chunks)} chunks")
        
        print(f"🔪 Total chunks: {len(all_chunks)}")
        
        # Create index and add chunks
        self.vector_store.create_index(recreate=recreate_index)
        count = self.vector_store.add_chunks(all_chunks)
        
        return count
    
    def ingest_document(self, file_path: str) -> int:
        """Ingest a single document."""
        doc = self.processor.load_document(file_path)
        chunks = self.processor.process_document(doc)
        return self.vector_store.add_chunks(chunks)
    
    def ingest_text(
        self,
        text: str,
        doc_id: str,
        title: str
    ) -> int:
        """Ingest raw text as a document."""
        doc = Document(id=doc_id, title=title, content=text)
        chunks = self.processor.process_document(doc)
        return self.vector_store.add_chunks(chunks)
    
    def ask(self, question: str, top_k: Optional[int] = None) -> RAGResponse:
        """
        Ask a question.
        
        Args:
            question: The question to ask
            top_k: Optional override for number of chunks
        
        Returns:
            RAGResponse with answer and sources
        """
        return self.pipeline.query(question, top_k=top_k)
    
    def chat(self, message: str) -> RAGResponse:
        """
        Send a message in conversational mode.
        
        Args:
            message: User message
        
        Returns:
            RAGResponse
        """
        return self.pipeline.chat(message)
    
    def clear_chat_history(self):
        """Clear conversation history."""
        self.pipeline.clear_history()
    
    def load_existing(self) -> bool:
        """Load existing index and metadata."""
        if not self.vector_store.client.index_exists(self.index_name):
            return False
        
        metadata_path = self.data_dir / "chunks_metadata.json"
        if metadata_path.exists():
            self.vector_store.load_metadata(str(metadata_path))
            return True
        
        return False
    
    def get_stats(self) -> Dict[str, Any]:
        """Get system statistics."""
        store_stats = self.vector_store.get_stats()
        return {
            "index_name": self.index_name,
            "chunk_size": self.chunk_size,
            "top_k": self.top_k,
            **store_stats
        }


def create_rag_system(
    index_name: str = "rag_knowledge_base",
    chunk_size: int = 500,
    top_k: int = 5
) -> RAGSystem:
    """
    Create a RAG system with default settings.
    
    Args:
        index_name: Name for the index
        chunk_size: Document chunk size
        top_k: Number of chunks to retrieve
    
    Returns:
        Configured RAGSystem
    """
    return RAGSystem(
        index_name=index_name,
        chunk_size=chunk_size,
        top_k=top_k
    )


if __name__ == "__main__":
    # Test the RAG system
    print("Testing RAG Pipeline...")
    
    from app.document_processor import Document
    
    # Create test documents
    docs = [
        Document(
            id="ai_basics",
            title="AI Basics",
            content="""
            Artificial Intelligence (AI) is the simulation of human intelligence by machines.
            It includes learning, reasoning, and self-correction. AI can be narrow (specific tasks)
            or general (human-like cognition). Machine learning is a subset of AI that learns from data.
            """,
            source="test"
        ),
        Document(
            id="ml_intro",
            title="Machine Learning Introduction",
            content="""
            Machine learning algorithms learn patterns from data without explicit programming.
            There are three main types: supervised learning (labeled data), unsupervised learning
            (finding patterns), and reinforcement learning (learning through rewards).
            Popular frameworks include TensorFlow, PyTorch, and scikit-learn.
            """,
            source="test"
        ),
    ]
    
    try:
        # Create RAG system
        rag = RAGSystem("test_rag_system")
        
        # Check Endee connection
        if not rag.vector_store.client.health_check():
            raise Exception("Endee not running")
        
        print("✅ Connected to Endee")
        
        # Process and ingest documents
        rag.vector_store.create_index(recreate=True)
        
        for doc in docs:
            chunks = rag.processor.process_document(doc)
            rag.vector_store.add_chunks(chunks, show_progress=False)
        
        print(f"✅ Ingested {len(docs)} documents")
        
        # Test query
        print("\n🔍 Testing RAG query...")
        question = "What is machine learning and what are its types?"
        
        response = rag.ask(question)
        
        print(f"\n❓ Question: {question}")
        print(f"\n💬 Answer: {response.answer}")
        print(f"\n{response.format_with_sources()}")
        print(f"\n📊 Tokens used: {response.tokens_used}")
        print(f"⏱️  Retrieval: {response.retrieval_time_ms:.1f}ms, Generation: {response.generation_time_ms:.1f}ms")
        
    except ValueError as e:
        print(f"\n⚠️  Configuration error: {e}")
        print("   Make sure GROQ_API_KEY is set in your .env file")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        print("   Make sure Endee is running: docker-compose up -d")
