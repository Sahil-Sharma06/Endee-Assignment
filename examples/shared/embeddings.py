"""Text embedding service using sentence-transformers."""

import os
from typing import List, Union, Optional
from functools import lru_cache

import numpy as np
from sentence_transformers import SentenceTransformer


DEFAULT_MODEL = "all-MiniLM-L6-v2"


class EmbeddingService:
    """Text embedding service using sentence-transformers."""
    
    def __init__(self, model_name: Optional[str] = None):
        self.model_name = model_name or os.getenv("EMBEDDING_MODEL", DEFAULT_MODEL)
        self._model: Optional[SentenceTransformer] = None
    
    @property
    def model(self) -> SentenceTransformer:
        """Lazy load the model on first use."""
        if self._model is None:
            print(f"📥 Loading embedding model: {self.model_name}")
            self._model = SentenceTransformer(self.model_name)
            print(f"✅ Model loaded! Dimension: {self.dimension}")
        return self._model
    
    @property
    def dimension(self) -> int:
        """Get the embedding dimension."""
        return self.model.get_sentence_embedding_dimension()
    
    def embed(self, text: str, normalize: bool = True) -> List[float]:
        embedding = self.model.encode(
            text,
            normalize_embeddings=normalize,
            show_progress_bar=False
        )
        return embedding.tolist()
    
    def embed_batch(
        self,
        texts: List[str],
        normalize: bool = True,
        batch_size: int = 32,
        show_progress: bool = False
    ) -> List[List[float]]:
        embeddings = self.model.encode(
            texts,
            normalize_embeddings=normalize,
            batch_size=batch_size,
            show_progress_bar=show_progress
        )
        return embeddings.tolist()
    
    def similarity(self, text1: str, text2: str) -> float:
        emb1 = np.array(self.embed(text1))
        emb2 = np.array(self.embed(text2))
        return float(np.dot(emb1, emb2))


@lru_cache(maxsize=1)
def get_embedder(model_name: Optional[str] = None) -> EmbeddingService:
    return EmbeddingService(model_name)


def embed_text(text: str) -> List[float]:
    return get_embedder().embed(text)


def embed_texts(texts: List[str], show_progress: bool = False) -> List[List[float]]:
    return get_embedder().embed_batch(texts, show_progress=show_progress)


if __name__ == "__main__":
    print("Testing Embedding Service...")
    
    embedder = EmbeddingService()
    
    text = "Artificial intelligence is transforming the world."
    vector = embedder.embed(text)
    print(f"\n📝 Text: '{text}'")
    print(f"📊 Dimension: {len(vector)}")
    print(f"🔢 First 5 values: {vector[:5]}")
    
    texts = [
        "Machine learning is a subset of AI.",
        "The weather is nice today.",
        "Deep learning uses neural networks."
    ]
    
    print(f"\n🔍 Similarity to: '{text}'")
    for t in texts:
        sim = embedder.similarity(text, t)
        print(f"   {sim:.4f} - '{t}'")
    
    print(f"\n📦 Batch embedding {len(texts)} texts...")
    vectors = embedder.embed_batch(texts)
    print(f"   Generated {len(vectors)} vectors of dimension {len(vectors[0])}")
