# Vector Databases and Embeddings

Vector databases are specialized database systems designed to store, index, and search high-dimensional vector embeddings. They form the foundation of modern AI applications including semantic search, recommendation systems, and retrieval-augmented generation (RAG).

## Understanding Embeddings

### What are Embeddings?

Embeddings are numerical representations that capture the semantic meaning of data:
- Text, images, audio → Fixed-length vectors
- Similar items have similar vectors
- Enable mathematical operations on meaning

### How Embeddings Work

Machine learning models transform data into vectors:
1. Input data (text, image, etc.)
2. Neural network processes the input
3. Output: dense vector of floating-point numbers
4. Vector captures semantic meaning

### Example
"I love pizza" → [0.23, -0.45, 0.12, ..., 0.67] (384 or more dimensions)
"Pizza is my favorite food" → [0.21, -0.43, 0.14, ..., 0.65] (similar vector!)

## Embedding Models

### Text Embeddings
- **Sentence Transformers**: all-MiniLM-L6-v2, all-mpnet-base-v2
- **OpenAI**: text-embedding-ada-002, text-embedding-3-large
- **Cohere**: embed-english-v3.0
- **Google**: text-embedding-004

### Image Embeddings
- **CLIP**: Joint text-image embeddings
- **ResNet**: Image feature extraction
- **ViT**: Vision Transformer

### Multimodal Embeddings
- **CLIP**: Text and images
- **ImageBind**: Multiple modalities

## Vector Similarity

### Distance Metrics

**Cosine Similarity**
- Measures angle between vectors
- Range: -1 to 1 (1 = identical direction)
- Most common for text embeddings
- Ignores magnitude, focuses on direction

**Euclidean Distance (L2)**
- Straight-line distance in space
- Smaller = more similar
- Good when magnitude matters

**Inner Product (Dot Product)**
- Fast to compute
- Works well with normalized vectors
- Often used interchangeably with cosine

## Vector Databases

### Why Vector Databases?

Traditional databases:
- Exact matching (WHERE name = 'John')
- Cannot efficiently search by similarity
- Not designed for high-dimensional data

Vector databases:
- Similarity search (find similar vectors)
- Efficient indexing for high dimensions
- Scale to billions of vectors

### Key Features

1. **Vector Storage**: Efficient storage of high-dimensional vectors
2. **Indexing**: Specialized structures for fast search
3. **Similarity Search**: Find nearest neighbors
4. **Filtering**: Combine with metadata filters
5. **Scalability**: Handle billions of vectors

## Indexing Algorithms

### HNSW (Hierarchical Navigable Small World)
- Graph-based approach
- Very fast search
- High accuracy
- Good for dynamic data
- Used by Endee, Pinecone, Weaviate

### IVF (Inverted File Index)
- Clustering-based
- Divides space into regions
- Searches only relevant clusters
- Good for large static datasets

### Product Quantization (PQ)
- Compresses vectors
- Trades accuracy for memory
- Enables billion-scale search

### Flat Index
- Exact brute-force search
- Perfect accuracy
- Slow for large datasets
- Used for small datasets or evaluation

## Popular Vector Databases

### Open Source
- **Endee**: High-performance, HNSW-based
- **Milvus**: Feature-rich, scalable
- **Weaviate**: GraphQL API, hybrid search
- **Qdrant**: Rust-based, efficient
- **Chroma**: Simple, developer-friendly

### Managed Services
- **Pinecone**: Fully managed, scalable
- **Weaviate Cloud**: Managed Weaviate
- **Zilliz Cloud**: Managed Milvus

### Database Extensions
- **pgvector**: PostgreSQL extension
- **Elasticsearch**: Vector search capabilities
- **MongoDB Atlas**: Vector search

## Endee Vector Database

Endee is a high-performance open-source vector database featuring:

### Core Features
- HNSW-based indexing for fast search
- Multiple quantization levels (FLOAT32, INT8, Binary)
- REST API for easy integration
- Docker deployment

### Supported Operations
- Create/delete indexes
- Insert vectors (single or batch)
- Search by vector similarity
- Filter by metadata
- Backup and restore

### Configuration Options
- **Dimension**: Vector size (384, 768, 1536, etc.)
- **Space Type**: cosine, l2, ip
- **M**: HNSW connections per layer
- **ef_construction**: Build-time search width

## Building Applications with Vector Databases

### Semantic Search
1. Embed documents into vectors
2. Store in vector database
3. Embed user query
4. Search for similar vectors
5. Return matching documents

### Recommendation Systems
1. Embed items (products, movies, etc.)
2. Embed user preferences
3. Find similar items
4. Recommend top matches

### RAG (Retrieval-Augmented Generation)
1. Chunk documents
2. Embed and store chunks
3. Embed user question
4. Retrieve relevant chunks
5. Send to LLM with context
6. Generate grounded answer

### Anomaly Detection
1. Embed normal examples
2. For new data, check similarity
3. Low similarity = potential anomaly

## Best Practices

1. **Choose the right embedding model** for your use case
2. **Normalize vectors** for cosine similarity
3. **Chunk appropriately** for documents
4. **Use metadata filtering** to narrow search
5. **Monitor recall** and latency tradeoffs
6. **Update indexes** as data changes
7. **Backup regularly** for persistence
