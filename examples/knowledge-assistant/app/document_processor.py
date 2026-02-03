"""Document chunking processor for RAG."""

import re
import sys
from pathlib import Path
from typing import List, Optional, Dict, Any, Generator
from dataclasses import dataclass, field
from datetime import datetime
import hashlib

sys.path.insert(0, str(Path(__file__).parent.parent.parent))


@dataclass
class TextChunk:
    """Represents a chunk of text from a document."""
    id: str
    content: str
    doc_id: str
    doc_title: str
    chunk_index: int
    start_char: int
    end_char: int
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    @property
    def token_estimate(self) -> int:
        """Rough estimate of tokens (words / 0.75)."""
        return int(len(self.content.split()) / 0.75)


@dataclass  
class Document:
    """Represents a source document."""
    id: str
    title: str
    content: str
    source: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


class DocumentProcessor:
    """Processes documents into chunks suitable for RAG."""
    
    def __init__(
        self,
        chunk_size: int = 500,
        chunk_overlap: int = 50,
        min_chunk_size: int = 100,
        strategy: str = "sentence"
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_chunk_size = min_chunk_size
        self.strategy = strategy
        
        # Sentence splitting pattern
        self.sentence_pattern = re.compile(r'(?<=[.!?])\s+(?=[A-Z])')
        
        # Paragraph pattern (double newline or more)
        self.paragraph_pattern = re.compile(r'\n\s*\n')
        
        # Heading pattern for markdown
        self.heading_pattern = re.compile(r'^#{1,6}\s+', re.MULTILINE)
    
    def process_document(self, doc: Document) -> List[TextChunk]:
        # Clean and normalize text
        text = self._clean_text(doc.content)
        
        # Choose chunking strategy
        if self.strategy == "fixed":
            raw_chunks = self._chunk_fixed(text)
        elif self.strategy == "sentence":
            raw_chunks = self._chunk_by_sentence(text)
        elif self.strategy == "paragraph":
            raw_chunks = self._chunk_by_paragraph(text)
        elif self.strategy == "semantic":
            raw_chunks = self._chunk_semantic(text)
        else:
            raise ValueError(f"Unknown chunking strategy: {self.strategy}")
        
        # Create TextChunk objects
        chunks = []
        for i, (content, start, end) in enumerate(raw_chunks):
            chunk_id = self._generate_chunk_id(doc.id, i)
            
            chunks.append(TextChunk(
                id=chunk_id,
                content=content,
                doc_id=doc.id,
                doc_title=doc.title,
                chunk_index=i,
                start_char=start,
                end_char=end,
                metadata={
                    "source": doc.source,
                    "doc_metadata": doc.metadata,
                    "chunk_strategy": self.strategy
                }
            ))
        
        return chunks
    
    def process_documents(self, docs: List[Document]) -> List[TextChunk]:
        """Process multiple documents into chunks."""
        all_chunks = []
        for doc in docs:
            chunks = self.process_document(doc)
            all_chunks.extend(chunks)
        return all_chunks
    
    def _clean_text(self, text: str) -> str:
        """Clean and normalize text."""
        # Normalize whitespace
        text = re.sub(r'\r\n', '\n', text)
        text = re.sub(r'\t', ' ', text)
        text = re.sub(r' +', ' ', text)
        
        # Remove excessive newlines (keep max 2)
        text = re.sub(r'\n{3,}', '\n\n', text)
        
        return text.strip()
    
    def _chunk_fixed(self, text: str) -> List[tuple]:
        """Split text into fixed-size chunks with overlap."""
        chunks = []
        start = 0
        
        while start < len(text):
            end = start + self.chunk_size
            
            # Try to break at a space
            if end < len(text):
                space_idx = text.rfind(' ', start, end)
                if space_idx > start + self.min_chunk_size:
                    end = space_idx
            
            chunk_text = text[start:end].strip()
            if len(chunk_text) >= self.min_chunk_size:
                chunks.append((chunk_text, start, end))
            
            start = end - self.chunk_overlap
        
        return chunks
    
    def _chunk_by_sentence(self, text: str) -> List[tuple]:
        """Split text by sentences, grouping into chunk_size."""
        # Split into sentences
        sentences = self.sentence_pattern.split(text)
        
        chunks = []
        current_chunk = ""
        current_start = 0
        char_pos = 0
        
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue
            
            # Check if adding this sentence would exceed chunk size
            if len(current_chunk) + len(sentence) + 1 > self.chunk_size and current_chunk:
                chunks.append((current_chunk.strip(), current_start, char_pos))
                
                # Start new chunk with overlap
                overlap_start = max(0, len(current_chunk) - self.chunk_overlap)
                current_chunk = current_chunk[overlap_start:] + " " + sentence
                current_start = char_pos - (len(current_chunk) - len(sentence) - 1)
            else:
                if current_chunk:
                    current_chunk += " " + sentence
                else:
                    current_chunk = sentence
                    current_start = char_pos
            
            char_pos += len(sentence) + 1
        
        # Add remaining chunk
        if current_chunk and len(current_chunk) >= self.min_chunk_size:
            chunks.append((current_chunk.strip(), current_start, char_pos))
        
        return chunks
    
    def _chunk_by_paragraph(self, text: str) -> List[tuple]:
        """Split text by paragraphs, grouping into chunk_size."""
        paragraphs = self.paragraph_pattern.split(text)
        
        chunks = []
        current_chunk = ""
        current_start = 0
        char_pos = 0
        
        for para in paragraphs:
            para = para.strip()
            if not para:
                continue
            
            if len(current_chunk) + len(para) + 2 > self.chunk_size and current_chunk:
                chunks.append((current_chunk.strip(), current_start, char_pos))
                current_chunk = para
                current_start = char_pos
            else:
                if current_chunk:
                    current_chunk += "\n\n" + para
                else:
                    current_chunk = para
                    current_start = char_pos
            
            char_pos += len(para) + 2
        
        if current_chunk and len(current_chunk) >= self.min_chunk_size:
            chunks.append((current_chunk.strip(), current_start, char_pos))
        
        return chunks
    
    def _chunk_semantic(self, text: str) -> List[tuple]:
        """Split text at semantic boundaries (headings, sections)."""
        # Split at headings
        parts = self.heading_pattern.split(text)
        headings = self.heading_pattern.findall(text)
        
        sections = []
        for i, part in enumerate(parts):
            if i > 0 and i - 1 < len(headings):
                sections.append(headings[i - 1] + part)
            else:
                sections.append(part)
        
        # Group sections into chunks
        chunks = []
        current_chunk = ""
        current_start = 0
        char_pos = 0
        
        for section in sections:
            section = section.strip()
            if not section:
                continue
            
            if len(current_chunk) + len(section) + 2 > self.chunk_size and current_chunk:
                chunks.append((current_chunk.strip(), current_start, char_pos))
                current_chunk = section
                current_start = char_pos
            else:
                if current_chunk:
                    current_chunk += "\n\n" + section
                else:
                    current_chunk = section
                    current_start = char_pos
            
            char_pos += len(section) + 2
        
        if current_chunk and len(current_chunk) >= self.min_chunk_size:
            chunks.append((current_chunk.strip(), current_start, char_pos))
        
        return chunks
    
    def _generate_chunk_id(self, doc_id: str, chunk_index: int) -> str:
        """Generate a unique chunk ID."""
        return f"{doc_id}_chunk_{chunk_index}"
    
    # ==================== File Loading ====================
    
    def load_document(self, file_path: str) -> Document:
        """Load a document from a file."""
        path = Path(file_path)
        
        if not path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        
        content = path.read_text(encoding="utf-8")
        
        # Extract title from first heading or filename
        title = self._extract_title(content, path.stem)
        
        return Document(
            id=path.stem,
            title=title,
            content=content,
            source=str(path),
            metadata={
                "extension": path.suffix,
                "loaded_at": datetime.now().isoformat()
            }
        )
    
    def load_directory(
        self,
        directory: str,
        extensions: List[str] = [".txt", ".md"],
        recursive: bool = True
    ) -> List[Document]:
        """Load all documents from a directory."""
        dir_path = Path(directory)
        
        if not dir_path.exists():
            raise FileNotFoundError(f"Directory not found: {directory}")
        
        documents = []
        pattern = "**/*" if recursive else "*"
        
        for ext in extensions:
            for file_path in dir_path.glob(f"{pattern}{ext}"):
                if file_path.is_file():
                    try:
                        doc = self.load_document(str(file_path))
                        documents.append(doc)
                    except Exception as e:
                        print(f"⚠️  Failed to load {file_path}: {e}")
        
        return documents
    
    def _extract_title(self, content: str, fallback: str) -> str:
        """Extract title from content (first heading) or use fallback."""
        # Try to find first markdown heading
        match = re.match(r'^#\s+(.+)$', content, re.MULTILINE)
        if match:
            return match.group(1).strip()
        
        # Use fallback (cleaned filename)
        return fallback.replace("_", " ").replace("-", " ").title()


def load_and_chunk(
    path: str,
    chunk_size: int = 500,
    chunk_overlap: int = 50,
    strategy: str = "sentence"
) -> List[TextChunk]:
    """
    Convenience function to load and chunk documents.
    
    Args:
        path: File or directory path
        chunk_size: Target chunk size
        chunk_overlap: Overlap between chunks
        strategy: Chunking strategy
    
    Returns:
        List of TextChunk objects
    """
    processor = DocumentProcessor(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        strategy=strategy
    )
    
    path_obj = Path(path)
    
    if path_obj.is_file():
        doc = processor.load_document(path)
        return processor.process_document(doc)
    elif path_obj.is_dir():
        docs = processor.load_directory(path)
        return processor.process_documents(docs)
    else:
        raise ValueError(f"Path not found: {path}")


if __name__ == "__main__":
    # Test the document processor
    print("Testing Document Processor...")
    
    sample_text = """
# Introduction to AI

Artificial Intelligence (AI) is a fascinating field that aims to create 
intelligent machines. It encompasses many subfields including machine learning,
natural language processing, and computer vision.

## Machine Learning

Machine learning is a subset of AI that enables systems to learn from data.
It uses algorithms to find patterns and make predictions without explicit programming.

### Types of Machine Learning

There are three main types: supervised learning, unsupervised learning, and 
reinforcement learning. Each has its own use cases and applications.

## Applications

AI is used in healthcare, finance, transportation, and many other industries.
The possibilities are endless as technology continues to advance.
    """
    
    doc = Document(
        id="test_doc",
        title="Introduction to AI",
        content=sample_text,
        source="test"
    )
    
    processor = DocumentProcessor(chunk_size=300, chunk_overlap=50, strategy="semantic")
    chunks = processor.process_document(doc)
    
    print(f"\n📄 Document: {doc.title}")
    print(f"📊 Total length: {len(doc.content)} characters")
    print(f"🔪 Chunks created: {len(chunks)}")
    print()
    
    for chunk in chunks:
        print(f"📦 Chunk {chunk.chunk_index}:")
        print(f"   ID: {chunk.id}")
        print(f"   Length: {len(chunk.content)} chars")
        print(f"   Preview: {chunk.content[:100]}...")
        print()
