# GenAI/RAG - Coding Interview Practice

## SECTION 1: Warm-up Problems

### Problem 1.1: Implement Cosine Similarity

**Level**: Easy | **Time**: 10 min

```python
def cosine_similarity(vec1, vec2):
    """Calculate cosine similarity between two vectors"""
    import math
    
    # Calculate dot product
    dot_product = sum(a * b for a, b in zip(vec1, vec2))
    
    # Calculate magnitudes
    mag1 = math.sqrt(sum(x**2 for x in vec1))
    mag2 = math.sqrt(sum(x**2 for x in vec2))
    
    # Avoid division by zero
    if mag1 == 0 or mag2 == 0:
        return 0
    
    return dot_product / (mag1 * mag2)

# Test
vec1 = [1, 0, 0]
vec2 = [1, 0, 0]
print(cosine_similarity(vec1, vec2))  # 1.0 (identical)

vec1 = [1, 0, 0]
vec2 = [0, 1, 0]
print(cosine_similarity(vec1, vec2))  # 0.0 (orthogonal)
```

---

### Problem 1.2: Find Top-K Similar Documents

**Level**: Easy | **Time**: 15 min

```python
def find_top_k_similar(query_embedding, document_embeddings, k=3):
    """Find k most similar documents to query"""
    similarities = []
    
    for idx, doc_emb in enumerate(document_embeddings):
        sim = cosine_similarity(query_embedding, doc_emb)
        similarities.append((idx, sim))
    
    # Sort by similarity (descending)
    similarities.sort(key=lambda x: x[1], reverse=True)
    
    # Return top-k indices and scores
    return [(idx, score) for idx, score in similarities[:k]]

# Test
query = [0.5, -0.3, 0.8]
docs = [
    [0.4, -0.2, 0.85],  # Similar
    [0.1, 0.9, -0.1],   # Not similar
    [0.48, -0.28, 0.82] # Very similar
]

results = find_top_k_similar(query, docs, k=2)
print(results)  # [(2, 0.998...), (0, 0.938...)]
```

**Follow-up**: "How would you optimize this for 1M documents?"
- Use numpy for vectorized operations
- Use heapq.nlargest for efficiency
- Use approximation algorithms (LSH, hierarchical clustering)

---

### Problem 1.3: Implement Simple Text Chunking

**Level**: Easy | **Time**: 15 min

```python
def chunk_text_simple(text, chunk_size=100):
    """Split text into non-overlapping chunks"""
    chunks = []
    for i in range(0, len(text), chunk_size):
        chunk = text[i:i+chunk_size].strip()
        if chunk:
            chunks.append(chunk)
    return chunks

# Test
text = "Hello world. This is a test. The text continues here."
chunks = chunk_text_simple(text, chunk_size=20)
for i, chunk in enumerate(chunks):
    print(f"Chunk {i}: '{chunk}'")

# Output:
# Chunk 0: 'Hello world.'
# Chunk 1: 'This is a test. The'
# Chunk 2: 'text continues here.'
```

---

### Problem 1.4: Implement Chunking with Overlap

**Level**: Medium | **Time**: 20 min

```python
def chunk_text_with_overlap(text, chunk_size=100, overlap=20):
    """Split text into overlapping chunks"""
    chunks = []
    start = 0
    
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunk = text[start:end].strip()
        
        if chunk:
            chunks.append(chunk)
        
        # Stop if we've reached the end
        if end == len(text):
            break
        
        # Move start with overlap
        start = end - overlap
    
    return chunks

# Test
text = "A" * 150  # 150 character text
chunks = chunk_text_with_overlap(text, chunk_size=50, overlap=10)
print(f"Created {len(chunks)} chunks")

# Verify overlap
for i in range(len(chunks) - 1):
    print(f"Chunk {i} ends with: {chunks[i][-10:]}")
    print(f"Chunk {i+1} starts with: {chunks[i+1][:10]}")
    # Should have overlap of ~10 chars
```

---

## SECTION 2: Core Algorithm Problems

### Problem 2.1: Implement Vector Deduplication

**Level**: Medium | **Time**: 25 min

```python
import hashlib
from typing import List, Dict

def fingerprint(item: Dict) -> str:
    """Create unique hash for deduplication"""
    source = str(item.get("source", ""))
    chunk_id = str(item.get("chunk_id", ""))
    text = str(item.get("text", ""))
    
    combined = f"{source}|{chunk_id}|{text}"
    return hashlib.sha256(combined.encode()).hexdigest()

def deduplicate_vectors(items: List[Dict]) -> List[Dict]:
    """Remove duplicates while preserving order"""
    seen = set()
    result = []
    
    for item in items:
        fp = fingerprint(item)
        if fp not in seen:
            seen.add(fp)
            result.append(item)
    
    return result

# Test
items = [
    {"source": "doc1.pdf", "chunk_id": 0, "text": "Hello"},
    {"source": "doc1.pdf", "chunk_id": 1, "text": "World"},
    {"source": "doc1.pdf", "chunk_id": 0, "text": "Hello"},  # Duplicate
    {"source": "doc2.pdf", "chunk_id": 0, "text": "Hello"},  # Different source
]

unique = deduplicate_vectors(items)
print(f"Original: {len(items)}, After dedup: {len(unique)}")
# Output: Original: 4, After dedup: 3
```

**Interview Question**: "What if you need to detect SIMILAR duplicates (not exact)?"
- Use embedding similarity threshold
- Compare embeddings instead of fingerprints
- Trade-off: Slower but catches near-duplicates

---

### Problem 2.2: Implement Simple Vector Store

**Level**: Medium | **Time**: 30 min

```python
import json
from pathlib import Path
from typing import List, Dict
import numpy as np

class SimpleVectorStore:
    """Minimal in-memory vector store with persistence"""
    
    def __init__(self, storage_path: str = "store.json"):
        self.storage_path = Path(storage_path)
        self.vectors: List[List[float]] = []
        self.metadata: List[Dict] = []
        self._load()
    
    def _load(self):
        """Load from disk"""
        if self.storage_path.exists():
            data = json.loads(self.storage_path.read_text())
            self.vectors = data.get("vectors", [])
            self.metadata = data.get("metadata", [])
    
    def _save(self):
        """Save to disk"""
        data = {
            "vectors": self.vectors,
            "metadata": self.metadata
        }
        self.storage_path.write_text(json.dumps(data))
    
    def add(self, vector: List[float], metadata: Dict):
        """Add vector with metadata"""
        self.vectors.append(vector)
        self.metadata.append(metadata)
        self._save()
    
    def search(self, query_vector: List[float], top_k: int = 3) -> List[Dict]:
        """Find top_k most similar vectors"""
        if not self.vectors:
            return []
        
        query = np.array(query_vector, dtype=np.float32)
        similarities = []
        
        for idx, vec in enumerate(self.vectors):
            vec = np.array(vec, dtype=np.float32)
            # Cosine similarity
            dot = np.dot(query, vec)
            norm = np.linalg.norm(query) * np.linalg.norm(vec)
            if norm > 0:
                sim = dot / norm
            else:
                sim = 0
            similarities.append((idx, sim))
        
        # Sort and get top_k
        similarities.sort(key=lambda x: x[1], reverse=True)
        
        results = []
        for idx, score in similarities[:top_k]:
            result = dict(self.metadata[idx])
            result["score"] = float(score)
            results.append(result)
        
        return results
    
    def size(self) -> int:
        """Return number of stored vectors"""
        return len(self.vectors)

# Test
store = SimpleVectorStore("/tmp/test_store.json")

# Add vectors
store.add([0.5, -0.3, 0.8], {"doc": "report.pdf", "chunk": 0})
store.add([0.4, -0.2, 0.85], {"doc": "report.pdf", "chunk": 1})
store.add([0.1, 0.9, -0.1], {"doc": "other.pdf", "chunk": 0})

# Search
query = [0.48, -0.28, 0.82]
results = store.search(query, top_k=2)

for r in results:
    print(f"{r['doc']} chunk {r['chunk']}: score {r['score']:.3f}")
```

**Follow-up**: "How would you optimize this for 10M vectors?"
- Use numpy arrays instead of lists
- Implement approximate search (hierarchical clustering)
- Use quantization to reduce memory
- Batch process embeddings

---

### Problem 2.3: Implement Hybrid Search (Semantic + Keyword)

**Level**: Hard | **Time**: 45 min

```python
import re
from typing import List, Dict, Set

class BM25:
    """Simplified BM25 implementation"""
    
    def __init__(self, documents: List[str], k1=1.5, b=0.75):
        self.documents = documents
        self.k1 = k1
        self.b = b
        self.avgdl = sum(len(self._tokenize(d)) for d in documents) / len(documents)
        self.idf = self._compute_idf()
    
    def _tokenize(self, text: str) -> List[str]:
        """Simple tokenization"""
        text = text.lower()
        tokens = re.findall(r'\w+', text)
        return tokens
    
    def _compute_idf(self) -> Dict[str, float]:
        """Compute IDF for all terms"""
        idf = {}
        for doc in self.documents:
            tokens = set(self._tokenize(doc))
            for token in tokens:
                idf[token] = idf.get(token, 0) + 1
        
        # IDF formula
        n_docs = len(self.documents)
        for token in idf:
            idf[token] = __import__('math').log((n_docs - idf[token] + 0.5) / (idf[token] + 0.5) + 1)
        
        return idf
    
    def score(self, query: str, doc: str) -> float:
        """Calculate BM25 score"""
        query_tokens = self._tokenize(query)
        doc_tokens = self._tokenize(doc)
        doc_len = len(doc_tokens)
        
        score = 0
        for token in query_tokens:
            if token not in doc_tokens:
                continue
            
            freq = doc_tokens.count(token)
            idf = self.idf.get(token, 0)
            
            # BM25 formula
            score += idf * (self.k1 + 1) * freq / (self.k1 * (1 - self.b + self.b * doc_len / self.avgdl) + freq)
        
        return score

class HybridSearch:
    """Combine semantic and keyword search"""
    
    def __init__(self, documents: List[str], embedder_fn):
        self.documents = documents
        self.embedder_fn = embedder_fn  # Function to embed text
        self.doc_embeddings = [embedder_fn(doc) for doc in documents]
        self.bm25 = BM25(documents)
    
    def search(self, query: str, top_k: int = 5, alpha=0.7) -> List[Dict]:
        """
        Hybrid search
        alpha=0.7 means 70% semantic, 30% keyword
        """
        import numpy as np
        
        # Semantic search
        query_emb = np.array(self.embedder_fn(query))
        semantic_scores = []
        
        for doc_emb in self.doc_embeddings:
            doc_emb = np.array(doc_emb)
            dot = np.dot(query_emb, doc_emb)
            norm = np.linalg.norm(query_emb) * np.linalg.norm(doc_emb)
            sim = dot / norm if norm > 0 else 0
            semantic_scores.append(sim)
        
        # Keyword search
        keyword_scores = [self.bm25.score(query, doc) for doc in self.documents]
        
        # Normalize scores to [0, 1]
        semantic_scores = np.array(semantic_scores)
        keyword_scores = np.array(keyword_scores)
        
        if semantic_scores.max() > 0:
            semantic_scores = semantic_scores / semantic_scores.max()
        if keyword_scores.max() > 0:
            keyword_scores = keyword_scores / keyword_scores.max()
        
        # Combine scores
        combined_scores = alpha * semantic_scores + (1 - alpha) * keyword_scores
        
        # Get top-k
        top_indices = np.argsort(-combined_scores)[:top_k]
        
        results = []
        for idx in top_indices:
            results.append({
                "document": self.documents[idx],
                "semantic_score": float(semantic_scores[idx]),
                "keyword_score": float(keyword_scores[idx]),
                "combined_score": float(combined_scores[idx])
            })
        
        return results

# Test
def mock_embedder(text: str):
    """Mock embedder - in reality use SentenceTransformer"""
    import hashlib
    h = hashlib.md5(text.encode()).digest()
    return [float(b) / 256 for b in h]

documents = [
    "Apple is a technology company",
    "Orange is a fruit",
    "Apple pie is delicious"
]

searcher = HybridSearch(documents, mock_embedder)
results = searcher.search("fruit", top_k=2)

for r in results:
    print(f"Doc: {r['document']}")
    print(f"  Semantic: {r['semantic_score']:.3f}, Keyword: {r['keyword_score']:.3f}, Combined: {r['combined_score']:.3f}")
```

---

### Problem 2.4: Implement RAG Pipeline

**Level**: Hard | **Time**: 60 min

```python
from typing import List, Dict, Optional
import numpy as np

class RAGPipeline:
    """Complete RAG system"""
    
    def __init__(self, embedder_fn, llm_fn, chunk_size=100, chunk_overlap=20):
        self.embedder_fn = embedder_fn
        self.llm_fn = llm_fn
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.documents: List[Dict] = []
        self.embeddings: List[np.ndarray] = []
    
    def ingest(self, documents: List[str], sources: List[str] = None):
        """
        Phase 1: Ingest and index documents
        
        Args:
            documents: List of document texts
            sources: List of source names (default: "doc_0", "doc_1", ...)
        """
        if sources is None:
            sources = [f"doc_{i}" for i in range(len(documents))]
        
        all_chunks = []
        all_embeddings = []
        
        for doc_idx, (text, source) in enumerate(zip(documents, sources)):
            # Chunk the document
            chunks = self._chunk_text(text)
            
            for chunk_idx, chunk in enumerate(chunks):
                # Generate embedding
                embedding = self._embed(chunk)
                
                # Store
                all_chunks.append({
                    "source": source,
                    "chunk_id": chunk_idx,
                    "text": chunk
                })
                all_embeddings.append(embedding)
        
        # Deduplicate
        all_chunks, all_embeddings = self._deduplicate(all_chunks, all_embeddings)
        
        self.documents = all_chunks
        self.embeddings = all_embeddings
    
    def query(self, question: str, top_k: int = 3) -> Dict:
        """
        Phase 2-3: Retrieve and generate
        
        Args:
            question: User question
            top_k: Number of chunks to retrieve
        
        Returns:
            {
                "answer": "...",
                "sources": [...]
            }
        """
        if not self.documents:
            return {"answer": "No documents ingested", "sources": []}
        
        # Embed question
        q_embedding = self._embed(question)
        
        # Search for relevant chunks
        retrieved = self._search(q_embedding, top_k)
        
        if not retrieved:
            return {"answer": "No relevant documents found", "sources": []}
        
        # Extract context
        context_texts = [item["text"] for item in retrieved]
        
        # Generate answer
        answer = self._generate(question, context_texts)
        
        return {
            "answer": answer,
            "sources": retrieved
        }
    
    def _chunk_text(self, text: str) -> List[str]:
        """Break text into overlapping chunks"""
        chunks = []
        start = 0
        
        while start < len(text):
            end = min(start + self.chunk_size, len(text))
            chunk = text[start:end].strip()
            
            if chunk:
                chunks.append(chunk)
            
            if end == len(text):
                break
            
            start = end - self.chunk_overlap
        
        return chunks
    
    def _embed(self, text: str) -> np.ndarray:
        """Generate embedding for text"""
        return np.array(self.embedder_fn(text))
    
    def _search(self, query_embedding: np.ndarray, top_k: int) -> List[Dict]:
        """Find top-k most similar chunks"""
        similarities = []
        
        for idx, doc_emb in enumerate(self.embeddings):
            dot = np.dot(query_embedding, doc_emb)
            norm = np.linalg.norm(query_embedding) * np.linalg.norm(doc_emb)
            sim = dot / norm if norm > 0 else 0
            similarities.append((idx, sim))
        
        # Sort and get top-k
        similarities.sort(key=lambda x: x[1], reverse=True)
        
        results = []
        for idx, score in similarities[:top_k]:
            result = dict(self.documents[idx])
            result["score"] = float(score)
            results.append(result)
        
        return results
    
    def _deduplicate(self, documents: List[Dict], embeddings: List[np.ndarray]):
        """Remove duplicate documents"""
        import hashlib
        
        seen = set()
        unique_docs = []
        unique_embs = []
        
        for doc, emb in zip(documents, embeddings):
            # Create fingerprint
            key = (doc.get("source"), doc.get("chunk_id"), doc.get("text"))
            fp = hashlib.sha256(str(key).encode()).hexdigest()
            
            if fp not in seen:
                seen.add(fp)
                unique_docs.append(doc)
                unique_embs.append(emb)
        
        return unique_docs, unique_embs
    
    def _generate(self, question: str, context: List[str]) -> str:
        """Generate answer using LLM"""
        context_text = "\n\n".join(f"[Context {i+1}]\n{c}" for i, c in enumerate(context))
        prompt = f"Question: {question}\n\nContext:\n{context_text}\n\nAnswer:"
        return self.llm_fn(prompt)

# Test
def mock_embedder(text: str):
    """Mock embedder"""
    import hashlib
    h = hashlib.md5(text.encode()).digest()
    return [float(b) / 256 for b in h]

def mock_llm(prompt: str):
    """Mock LLM"""
    if "Apple" in prompt:
        return "Apple is a technology company known for iPhones and Macs."
    elif "fruit" in prompt:
        return "Based on the context, I found information about fruits."
    return "I don't have enough information to answer that."

# Create RAG
rag = RAGPipeline(mock_embedder, mock_llm)

# Ingest documents
docs = [
    "Apple is a technology company. They make iPhones, Macs, and iPads.",
    "Orange is a citrus fruit. It's rich in vitamin C.",
    "Banana is a tropical fruit. It's high in potassium."
]

rag.ingest(docs, sources=["tech.txt", "fruit1.txt", "fruit2.txt"])

# Query
result = rag.query("What does Apple make?")
print(f"Answer: {result['answer']}")
print(f"Sources: {[s['source'] for s in result['sources']]}")
```

---

## SECTION 3: System Design Problems

### Problem 3.1: Design a Scalable RAG System

**Level**: Hard | **Time**: 60 min

**Prompt**:
"Design a RAG system for a healthcare company with 500K medical documents. Requirements: 
- Support 1000 concurrent users
- Query latency < 2 seconds
- 99.9% uptime
- HIPAA compliance
- Auto-scaling
- Cost-effective"

**Answer Structure**:

```
1. REQUIREMENTS ANALYSIS
   - Read/write: 80% read (queries), 20% write (ingestion)
   - Data: 500K docs × 384 dims × 4 bytes = ~750GB
   - Queries: 1000 users × 10 queries/day = 10K queries/day
   - Peak: 1000 concurrent users × 1 query/10s = 100 queries/s

2. ARCHITECTURE
   
   ┌─────────────────────────────────────────────────┐
   │ Frontend                                        │
   │ - Web UI + Mobile (React/Flutter)              │
   │ - Real-time chat interface                     │
   └────────────┬────────────────────────────────────┘
                │
   ┌────────────▼────────────────────────────────────┐
   │ API Gateway (Load Balancer)                     │
   │ - CloudFlare for DDoS protection               │
   │ - Route traffic to 10 backend instances        │
   └────────────┬────────────────────────────────────┘
                │
   ┌────────────▼────────────────────────────────────┐
   │ FastAPI Servers (Docker)                        │
   │ - 10 instances (auto-scale 5-50)              │
   │ - Each handles query & embedding logic         │
   │ - Horizontal scaling with K8s                  │
   └────────────┬───────────────────┬───────────────┘
                │                   │
        ┌───────▼─────────┐  ┌──────▼────────┐
        │ Cache Layer     │  │ Vector Store   │
        │ (Redis)         │  │ (Pinecone)     │
        │ - Embed cache   │  │ - 500K vectors │
        │ - Query results │  │ - Multi-region │
        │ - TTL: 24h      │  │ - Pod scaling  │
        └────────────────┘  └────────────────┘

3. DATA PIPELINE
   
   Medical Docs ──┬──> PII Anonymization
                  │
                  └──> Chunking (500 chars)
                       │
                       └──> Embedding Service (batch 32)
                            │
                            └──> Pinecone Upsert
                                 │
                                 └──> Index (with metadata)

4. QUERY PIPELINE
   
   User Query ──> Embed (with cache) ──> Search (top-20)
                                          │
                                          ├──> Deduplicate
                                          │
                                          ├──> Re-rank (BM25)
                                          │
                                          └──> LLM (GPT-4)
                                               │
                                               └──> Validate Source
                                                    │
                                                    └──> Response

5. OPTIMIZATION
   - Embed caching: 1 embed/user/day = 80% cache hits
   - Re-ranking: Top-20 → top-4 for LLM
   - Query expansion: 3 variations + original
   - Async processing: Embed in background

6. SCALING CALCULATIONS
   
   Concurrent Requests: 100 queries/s
   Query Latency Breakdown:
   - Embed query: 50ms (cached: 5ms, hit rate 80%) = avg 13ms
   - Vector search: 10ms
   - Re-rank: 50ms
   - LLM: 1000ms (bottleneck!)
   - Total: ~1073ms target < 2000ms ✓
   
   Throughput:
   - 100 queries/s × 1s latency = 100 concurrent
   - With 10 servers: 10 queries/s per server ✓

7. RELIABILITY
   - Replication: Pinecone with 3-way replication
   - Backup: Daily snapshots to S3
   - Circuit breaker: Fall back to keyword search if LLM fails
   - Monitoring: DataDog + custom metrics
   - SLA: 99.9% = 43 min downtime/month

8. SECURITY & COMPLIANCE
   - Encryption: TLS in transit, AES-256 at rest
   - PII: Remove before embedding
   - HIPAA: BAA signed with Pinecone
   - Access: OAuth 2.0 + RBAC
   - Audit: Log all queries with timestamp/user
   - Data residency: Keep in US regions only
```

---

### Problem 3.2: Optimize RAG for 100M Documents

**Level**: Hard | **Time**: 45 min

**Approach**:

```
Current System (fails at 100M):
- FAISS: 100M × 384 × 4 bytes = ~150GB memory (too large!)
- Search: O(n) = 100M operations (too slow!)

Solution 1: Hierarchical Clustering
- Cluster 100M vectors into 1000 groups (100K each)
- Store cluster centroids (1000 × 384 = 384KB)
- Query → find nearest cluster → search within cluster
- Speedup: 1000x

Solution 2: Quantization
- fp32 (4 bytes) → int8 (1 byte)
- Memory: 150GB → 37.5GB
- Quality: ~5% loss (acceptable)

Solution 3: Pruning
- Keep only top 10M recent vectors
- Archive old documents (cold storage)
- 90% reduction

Solution 4: Distributed Search
- Shard across 10 servers (10M vectors each)
- Parallel search on all shards
- Aggregate results

Solution 5: Approximation
- FAISS IndexIVFPQ: 1000 clusters + product quantization
- Memory: ~5GB
- Latency: 1ms per query
- Trade-off: 2% accuracy loss

Combined Approach:
┌─────────────────────────┐
│ 100M Documents          │
├─────────────────────────┤
│ Hierarchical Clustering │ (1000 clusters)
│ + Quantization (int8)   │ (1 byte per dim)
│ + Pruning (keep 10M)    │ (recent only)
├─────────────────────────┤
│ Final: 10M × 384 × 1    │ = 3.8GB memory ✓
│ Search: 10M/1000 × 0.01s│ = 100ms latency ✓
└─────────────────────────┘
```

---

## SECTION 4: Behavioral Questions

### Q1: "Tell me about a challenge you faced in RAG development"

**Structure**: STAR (Situation, Task, Action, Result)

```
Situation:
"In my RAG project, I uploaded the same document twice by mistake."

Task:
"The system indexed it twice, creating duplicate chunks. Queries would
return the same answer 2x from different vector IDs."

Action:
"I implemented fingerprinting - creating a SHA256 hash of
(source, chunk_id, text). Before adding new vectors, I check if the
fingerprint already exists. If it does, I skip it."

Result:
"Eliminated duplicates without extra compute. The deduplication rate
was ~15% (genuine duplicates caught). This improved retrieval quality
and reduced storage by 15%."

Learning:
"This taught me that in production systems, data quality is crucial.
A simple fingerprinting approach can prevent subtle bugs."
```

---

### Q2: "How do you handle the trade-off between speed and accuracy?"

```
Problem: RAG has inherent trade-offs:
- Exact search (FAISS IndexFlatIP) vs Approximate (IVF)
- Large context (accurate) vs Small context (fast)
- Complex re-ranking vs Simple ranking

My Approach:
1. Measure baseline: 0.5s latency, 0.92 accuracy
2. Prioritize based on use case
   - Real-time chat? → Optimize for speed (< 100ms)
   - Batch search? → Optimize for accuracy

3. Use tiered approach:
   - Fast retrieval (IVF): 50ms, top-100 candidates
   - Moderate ranking (BM25): 100ms, rerank to top-20
   - Slow refinement (cross-encoder): 200ms, final ranking top-4

4. Monitor tradeoff:
   - Collect queries + human ratings
   - Track P@4 (precision at 4) vs latency
   - Adjust thresholds monthly

5. Cache to improve both:
   - 80% of queries are duplicates
   - Cache hit: 5ms (fast) + 100% accuracy

Final: 50ms avg (80% cache) to 350ms (new query), 0.91 accuracy
```

---

## SECTION 5: Mock Interview

**Scenario**: You're interviewing for a Senior ML Engineer role at an AI startup.

**Interviewer**: "We want to build a copilot that answers questions about our codebase. We have 100K files. Walk me through your design."

**Your Response**:

```
"That's interesting. Let me clarify requirements first:

1. Q: How large are the files (in tokens)?
   A: ~500 lines average
   
2. Q: How many concurrent users?
   A: ~50 initially, scaling to 1000

3. Q: Latency requirement?
   A: <2 seconds

4. Q: Do we have a code embedding model?
   A: No, but I'd recommend CodeBERT or GraphCodeBERT

Great, here's my design:

PHASE 1: INDEXING (One-time)
┌─────────────────────────────────────┐
│ 100K Code Files                     │
├─────────────────────────────────────┤
│ 1. Extract functions (AST parsing)  │
│ 2. Add context (imports, dependencies) │
│ 3. Chunk by function (1-500 lines)  │
│ 4. Embed with CodeBERT              │
│ 5. Store in Pinecone with metadata  │
│    - Metadata: repo, file, function │
│    - Tags: language, complexity     │
└─────────────────────────────────────┘

PHASE 2: QUERYING
┌─────────────────────────────────────┐
│ User Query (e.g. 'auth function')   │
├─────────────────────────────────────┤
│ 1. Embed query with CodeBERT        │
│ 2. Search Pinecone (top-50)         │
│ 3. Re-rank with code-specific score │
│    - Matching function names        │
│    - Language match                 │
│ 4. Take top-5                       │
│ 5. Add context (imports, docs)      │
│ 6. Pass to GPT-4 (code expert)      │
│ 7. Format response with links       │
└─────────────────────────────────────┘

OPTIMIZATION:
- Cache frequent queries (debugging functions popular)
- Batch embed during off-hours
- Use code-specific models (not generic embeddings)
- Incremental updates (new commits)
- Syntax validation before serving

ALTERNATIVE: Hybrid with AST Search
- Use AST to find exact function names
- Combine with semantic search
- Better precision for code

Challenges:
- Code constantly changes → Need incremental update strategy
- Very long functions → Smart chunking at logic boundaries
- Cross-file dependencies → Need context retrieval
- Multi-language codebase → Model per language or multilingual

Would you like me to dive deeper into any aspect?"
```

---

**Final Tips for Coding Interviews**:

1. **Start Simple**: Begin with basic solution, optimize after
2. **Ask Questions**: Don't assume requirements
3. **Walk Through Examples**: Use concrete examples
4. **Discuss Trade-offs**: Speed vs memory, accuracy vs latency
5. **Think Out Loud**: Explain your reasoning
6. **Test Edge Cases**: Empty data, single item, large scale
7. **Optimize at End**: Don't premature optimize
8. **Use Data Structures**: numpy for vectors, dict for dedup, heapq for top-k
