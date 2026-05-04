# GenAI/RAG - Quick Reference & Advanced Topics

## QUICK REFERENCE: Key Formulas & Concepts

### 1. Cosine Similarity
```
cos(θ) = (A · B) / (||A|| × ||B||)

Range: -1 to 1
- 1 = identical (perfect match)
- 0 = orthogonal (no relation)
- -1 = opposite direction (contradictory)

Example:
A = [1, 0, 0]  (pointing East)
B = [1, 0, 0]  (pointing East)
cos(θ) = (1×1 + 0×0 + 0×0) / (1 × 1) = 1 ✓ Identical

A = [1, 0, 0]  (pointing East)
B = [0, 1, 0]  (pointing North)
cos(θ) = 0 ✓ Orthogonal
```

### 2. Token Calculation
```
Tokens ≈ Characters / 4
Tokens ≈ Words / 1.3

Example: "The cat sat" = 3 words ≈ 2.3 tokens

API Cost Calculation:
Cost = (input_tokens + output_tokens) × price_per_token

GPT-4o-mini:
$0.15 per 1M input tokens
$0.60 per 1M output tokens

Cost per query: (5000 input + 500 output) × $0.15/1M = $0.000825
```

### 3. Embedding Space Geometry
```
Similar documents cluster together
Dissimilar documents are far apart

In 384-dimensional space:
- Each dimension captures semantic aspect
- Distance between points = semantic dissimilarity
- K-means clustering exploits this

Practical implication:
- Query embedding ≈ nearby document embeddings
- Only search nearby clusters (Hierarchical IVF)
- 100x speedup with minimal accuracy loss
```

### 4. Memory Requirements
```
Storing N vectors of dimension D in memory:
Memory = N × D × bytes_per_number

FAISS (fp32): N × D × 4 bytes
FAISS (int8): N × D × 1 byte

Example: 1M vectors, 384 dimensions
fp32: 1M × 384 × 4 = ~1.5 GB
int8: 1M × 384 × 1 = ~384 MB (4x smaller)
```

---

## COMPARISON TABLE: Vector Databases

| Feature | FAISS | Pinecone | Milvus | Weaviate |
|---------|-------|----------|--------|----------|
| Hosting | Local | Cloud | Self/Cloud | Self/Cloud |
| Scaling | Limited | Unlimited | High | High |
| Speed | Very Fast | Fast | Fast | Moderate |
| Cost | Free | $$$ | Free | Free |
| Setup | Easy | Very Easy | Medium | Medium |
| Privacy | Excellent | Moderate | Excellent | Excellent |
| Metadata Filtering | Basic | Advanced | Advanced | Advanced |
| Use Case | Small-Med Projects | Enterprise | Large Scale | Production |

---

## COMMON EMBEDDING MODELS COMPARISON

| Model | Dimensions | Speed | Quality | Size | Use Case |
|-------|-----------|-------|---------|------|----------|
| all-MiniLM-L6-v2 | 384 | Very Fast | Good | 22MB | Your project, good balance |
| all-mpnet-base-v2 | 768 | Fast | Better | 109MB | Higher accuracy needed |
| bge-large-en-v1.5 | 1024 | Moderate | Best | 347MB | Production, accuracy critical |
| gte-small | 384 | Very Fast | Good | 26MB | Mobile/Edge |
| e5-large | 1024 | Moderate | Excellent | 347MB | Domain-specific |

---

## DECISION TREE: Choosing Architecture

```
START: Building RAG system?

1. Data Privacy Critical?
   YES → Use Ollama (local LLM) + FAISS
   NO  → Go to 2

2. Scale > 1M vectors?
   YES → Use Pinecone + GPT-4
   NO  → Go to 3

3. Real-time < 100ms?
   YES → Use Pinecone with IndexIVFPQ
   NO  → Go to 4

4. Budget < $100/month?
   YES → Use FAISS + Ollama (free)
   NO  → Use Pinecone + GPT-4 (production quality)

5. Multi-tenant required?
   YES → Pinecone (namespaces for isolation)
   NO  → FAISS works fine
```

---

## ADVANCED TOPICS

### 1. Query Expansion with LLM

**Idea**: User asks one question, LLM generates related questions, search all.

```python
def expand_query(user_query: str, llm: LLMClient) -> List[str]:
    """Expand query to multiple related queries"""
    
    expansion_prompt = f"""
    Original query: "{user_query}"
    
    Generate 3 alternative ways to ask the same question.
    Return as comma-separated list.
    
    Example:
    Original: "revenue"
    Variations: "earnings", "income", "sales"
    """
    
    variations = llm.answer("", [expansion_prompt])
    queries = [user_query] + [q.strip() for q in variations.split(",")]
    
    return queries

# Usage
original = "revenue"
expanded = expand_query(original)
# ["revenue", "earnings", "income", "sales"]

# Search all and combine results
all_results = []
for q in expanded:
    q_vec = embedder.encode([q])[0]
    results = vector_store.search(q_vec, top_k=4)
    all_results.extend(results)

# Deduplicate and rerank
final = dedupe_and_rerank(all_results, top_k=4)
```

---

### 2. Re-ranking with Cross-Encoders

**Idea**: Embeddings give approximate match. Use cross-encoder for precise ranking.

```python
from sentence_transformers import CrossEncoder

# Bi-encoder (your project uses this)
bi_encoder = SentenceTransformer("all-MiniLM-L6-v2")
query_emb = bi_encoder.encode(query)  # [0.1, 0.2, ...]
doc_embs = bi_encoder.encode(documents)

# Retrieve top 20
similarities = [dot_product(query_emb, doc_emb) for doc_emb in doc_embs]
candidates = sorted_by_similarity(similarities)[:20]

# Cross-encoder (much slower, but more accurate)
cross_encoder = CrossEncoder("ms-marco-MiniLM-L-12-v2")
texts = [(query, doc_text) for doc_text in candidates]
scores = cross_encoder.predict(texts)  # More accurate scores

# Final ranking
ranked = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)
results = ranked[:4]  # Top 4 after re-ranking
```

**Performance**:
```
Initial search: 1M docs × bi-encoder = 100ms (fast)
Re-rank top-20: cross-encoder = 500ms (accurate)
Total: 600ms vs 5s if we used only cross-encoder
```

---

### 3. Semantic Caching

**Idea**: Same query asked multiple times? Cache the answer.

```python
import redis
from hashlib import sha256

class SemanticCache:
    def __init__(self, redis_client, threshold=0.95):
        self.redis = redis_client
        self.threshold = threshold
        self.embedder = SentenceTransformer("all-MiniLM-L6-v2")
    
    def get_cached_answer(self, query: str) -> Optional[str]:
        """Check if similar query was cached"""
        query_emb = self.embedder.encode([query])[0]
        
        # Get all cached queries
        cached_queries = self.redis.hgetall("query_cache")
        
        for cached_q, cached_answer in cached_queries.items():
            cached_emb = json.loads(self.redis.get(f"emb:{cached_q}"))
            similarity = cosine_similarity(query_emb, cached_emb)
            
            if similarity > self.threshold:
                return cached_answer  # Cache hit!
        
        return None
    
    def cache_answer(self, query: str, answer: str):
        """Cache query-answer pair"""
        query_emb = self.embedder.encode([query])[0]
        
        cache_key = sha256(query.encode()).hexdigest()
        self.redis.hset("query_cache", cache_key, answer)
        self.redis.set(f"emb:{cache_key}", json.dumps(query_emb.tolist()))

# Usage
cache = SemanticCache(redis_client)

# First query
answer = cache.get_cached_answer("What is revenue?")
if answer:
    return answer  # Cache hit!

# Cache miss, compute
answer = rag.query("What is revenue?")
cache.cache_answer("What is revenue?", answer)

# Second query (slightly different)
answer = cache.get_cached_answer("How much revenue?")
# Similarity ~0.98 > 0.95 threshold
# Returns cached answer! (5 seconds saved)
```

---

### 4. Metadata Filtering

**Idea**: Search within documents from specific sources/dates/categories.

```python
# Your project doesn't have this, but here's how:

# Ingestion: attach metadata
chunks = chunk_text(doc_text)
for chunk in chunks:
    metadata = {
        "source": "quarterly_report_q3_2024.pdf",
        "chunk_id": chunk.id,
        "date": "2024-09-30",
        "category": "financial",
        "author": "CFO",
        "text": chunk.text
    }

# Pinecone supports metadata filtering
index.upsert(
    vectors=[...],
    metadata=[metadata for chunk in chunks],
    # Filter when querying
    filter={"category": {"$eq": "financial"}, "date": {"$gte": "2024-01-01"}}
)

# FAISS doesn't support native filtering, so:
results = vector_store.search(query_vec, top_k=100)  # Get more
filtered = [r for r in results if r['date'] >= '2024-01-01'][:4]
```

---

### 5. Streaming Responses

**Idea**: Return answer tokens as they arrive (better UX).

```python
# Your project currently does non-streaming
# Here's streaming setup:

@app.post("/chat-stream")
async def chat_stream(request: ChatRequest):
    async def generate():
        query_vec = embedder.encode([request.query])[0]
        results = vector_store.search(query_vec, top_k=4)
        context = [item.get("text", "") for item in results]
        
        # Stream tokens from LLM
        async for token in llm.answer_stream(request.query, context):
            yield token
    
    return StreamingResponse(generate(), media_type="text/event-stream")

# Frontend
async function askStream() {
    const response = await fetch('/chat-stream', {
        method: 'POST',
        body: JSON.stringify({query, top_k: 4})
    });
    
    const reader = response.body.getReader();
    let fullAnswer = "";
    
    while (true) {
        const {done, value} = await reader.read();
        if (done) break;
        
        const chunk = new TextDecoder().decode(value);
        fullAnswer += chunk;
        answerEl.textContent = fullAnswer;  // Real-time update
    }
}
```

---

### 6. Multi-Modal RAG (Text + Images)

**Idea**: Embed both text and images in same vector space.

```python
from transformers import CLIPProcessor, CLIPModel
from PIL import Image

class MultiModalRAG:
    def __init__(self):
        # CLIP understands both text and images
        self.model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
        self.processor = CLIPProcessor.from_pretrained(...)
    
    def embed_text(self, text: str):
        """Embed text"""
        inputs = self.processor(text=text, return_tensors="pt")
        text_features = self.model.get_text_features(**inputs)
        return text_features.detach().numpy()[0]
    
    def embed_image(self, image_path: str):
        """Embed image"""
        image = Image.open(image_path)
        inputs = self.processor(images=image, return_tensors="pt")
        image_features = self.model.get_image_features(**inputs)
        return image_features.detach().numpy()[0]
    
    def search(self, query: str, top_k: int = 4):
        """Search both text and images"""
        query_emb = self.embed_text(query)
        
        # Compare with text documents
        text_results = self.search_texts(query_emb, top_k=2)
        
        # Compare with images
        image_results = self.search_images(query_emb, top_k=2)
        
        # Combined results with images
        return text_results + image_results

# Usage
rag = MultiModalRAG()
results = rag.search("CEO in office", top_k=4)
# Returns: relevant text chunks + CEO images
```

---

### 7. Knowledge Graph + RAG

**Idea**: Structure documents as knowledge graph for better retrieval.

```
Documents contain entities and relationships:
"Apple Inc, founded by Steve Jobs in 1976, creates iPhone"

Extract:
Entity: Apple Inc
Entity: Steve Jobs
Entity: iPhone
Relationships:
- founded_by(Apple, Steve Jobs)
- creates(Apple, iPhone)
- founded_in(Apple, 1976)

Query: "What did Steve Jobs create?"
Graph lookup: created_by(?X, Steve Jobs) → iPhone
Better than keyword search!
```

---

### 8. Hybrid RAG (Multiple Strategies)

**Idea**: Use multiple retrieval methods and combine results.

```python
class HybridRAG:
    def __init__(self):
        self.semantic = SemanticSearch()  # Embeddings
        self.keyword = BM25Search()       # Keywords
        self.graph = GraphSearch()        # Knowledge graph
    
    def search(self, query: str, top_k: int = 4):
        """Combine all strategies"""
        
        # Get results from each method
        semantic_results = self.semantic.search(query, top_k=10)
        keyword_results = self.keyword.search(query, top_k=10)
        graph_results = self.graph.search(query, top_k=10)
        
        # Combine and weight
        combined = {}
        for r in semantic_results:
            combined[r['id']] = combined.get(r['id'], 0) + r['score'] * 0.5
        for r in keyword_results:
            combined[r['id']] = combined.get(r['id'], 0) + r['score'] * 0.3
        for r in graph_results:
            combined[r['id']] = combined.get(r['id'], 0) + r['score'] * 0.2
        
        # Top-k by combined score
        results = sorted(combined.items(), key=lambda x: x[1], reverse=True)[:top_k]
        return results

# Better coverage: semantic + keyword + structured
```

---

## ADVANCED TROUBLESHOOTING

### Problem: Low Retrieval Quality

**Diagnostic Steps**:
```python
def diagnose_retrieval(query: str):
    # 1. Check query embedding quality
    q_vec = embedder.encode([query])[0]
    print(f"Query embedding norm: {np.linalg.norm(q_vec)}")  # Should be ~1
    
    # 2. Check document embeddings
    doc_vecs = embedder.encode([d for d in documents])
    print(f"Avg doc similarity: {np.mean([dot(q_vec, d) for d in doc_vecs])}")
    
    # 3. Check vector store health
    print(f"Total vectors: {len(vector_store)}")
    print(f"Index type: {type(vector_store.index)}")
    
    # 4. Manual search accuracy
    results = vector_store.search(q_vec, top_k=10)
    for r in results:
        print(f"Score: {r['score']:.3f} | Text: {r['text'][:100]}")
    
    # 5. Embedding model performance
    test_pairs = [("CEO", "Chief Executive"), ("revenue", "earnings")]
    for q, d in test_pairs:
        q_emb = embedder.encode([q])[0]
        d_emb = embedder.encode([d])[0]
        sim = np.dot(q_emb, d_emb)
        print(f"'{q}' vs '{d}': {sim:.3f}")  # Should be high
```

---

### Problem: OOM (Out of Memory)

**Solutions**:
```python
# 1. Reduce embedding dimensions (trade quality for speed)
smaller_model = SentenceTransformer("gte-small")  # 384 dims instead of 1536

# 2. Use quantization
index = faiss.IndexIVFPQ(384, 1000, 16, 8)  # 8-bit instead of 32-bit

# 3. Batch process
for i in range(0, len(documents), 100):
    batch = documents[i:i+100]
    embeddings = embedder.encode(batch)  # Process 100 at a time
    vector_store.add(embeddings)

# 4. Delete old data
# Keep only recent documents, archive old ones
documents = documents[-1_000_000:]  # Keep last 1M

# 5. Use disk-based FAISS
import faiss
index = faiss.read_index_binary("index.bin")
# Memory-maps large indexes
```

---

### Problem: Slow Queries

**Solutions**:
```python
# 1. Use ANN instead of exact search
# FastSearch with IVF (Inverted File)
index = faiss.IndexIVFFlat(384, 1000)  # 100x faster

# 2. Cache frequent queries
cache = SemanticCache()

# 3. Reduce number of returned results
# Search top-20, filter, return top-4

# 4. Batch queries
queries = ["q1", "q2", "q3", "q4"]
query_embs = embedder.encode(queries)
results = index.search(query_embs, top_k=4)
# Vectorized: faster than sequential searches

# 5. Precompute common queries
popular_queries = ["revenue", "CEO", "product"]
for q in popular_queries:
    q_vec = embedder.encode([q])[0]
    faiss.write_index(q_vec, f"cache/{q}.bin")
```

---

## PERFORMANCE BENCHMARKS

```
Operations per second on typical hardware:

Embedding (SentenceTransformer):
- Single text: ~100 ops/sec (10ms per embedding)
- Batch 32: ~3000 ops/sec (efficient)
- GPU (RTX 3090): ~50000 ops/sec

Vector Search:
- FAISS IndexFlatIP (1M vectors): 100 queries/sec (10ms)
- FAISS with IVF (1M vectors): 1000 queries/sec (1ms)
- Pinecone (cloud): 500-1000 queries/sec (1-2ms latency)

LLM Generation:
- OpenAI GPT-4o-mini: 100-200 tokens/sec
- Ollama (local, 7B model): 10-50 tokens/sec
- Ollama (120B model): 1-5 tokens/sec

End-to-End RAG:
- Embedding query: 10ms
- Vector search: 1ms
- LLM generation (100 tokens): 500ms
- Total: ~500ms

With optimization:
- Cache hit (10% chance): 5ms
- Optimized search (IVF + GPU): 1ms
- Faster LLM: 100ms
- Improved total: ~100ms (5x faster)
```

---

## FINAL INTERVIEW TIPS

### Do's:
✓ Explain the problem RAG solves before diving into implementation  
✓ Use diagrams (draw on whiteboard/share visual)  
✓ Discuss trade-offs (speed vs accuracy, cost vs quality)  
✓ Mention your project specifics  
✓ Ask clarifying questions about requirements  
✓ Show you know production considerations

### Don'ts:
✗ Don't claim embeddings are magic (explain the mechanics)  
✗ Don't ignore deduplication in your system design  
✗ Don't assume infinite compute/storage  
✗ Don't dismiss local solutions (Ollama + FAISS can be production-ready)  
✗ Don't overthink - start simple, optimize when needed

### Strong Closing:
"RAG is fundamentally about augmenting LLM knowledge with your specific data. The architecture is simple (embed → search → augment → generate), but production challenges include data quality, deduplication, caching, and graceful degradation. Your project implements the core pipeline well, and can scale to millions of documents with the right infrastructure choices like Pinecone or distributed FAISS."
