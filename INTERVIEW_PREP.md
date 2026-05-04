# GenAI/RAG Interview Preparation Guide

## TABLE OF CONTENTS
1. [Part 1: Core GenAI Concepts](#part-1-core-genai-concepts)
2. [Part 2: RAG Architecture Deep Dive](#part-2-rag-architecture-deep-dive)
3. [Part 3: Your Project Architecture](#part-3-your-project-architecture)
4. [Part 4: Interview Questions & Answers](#part-4-interview-questions--answers)
5. [Part 5: Coding Patterns & Examples](#part-5-coding-patterns--examples)
6. [Part 6: Common Pitfalls & Solutions](#part-6-common-pitfalls--solutions)

---

# PART 1: CORE GenAI CONCEPTS

## 1.1 What is GenAI (Generative AI)?

**Definition**: Generative AI refers to AI systems that can create new content (text, images, code, etc.) based on patterns learned from training data.

**Key Components**:
- **Large Language Models (LLMs)**: Neural networks trained on massive amounts of text
- **Training**: Learning patterns from billions of tokens (words/subwords)
- **Inference**: Using the trained model to generate new text

**Why is it powerful?**
```
Input: "What is machine learning?"
LLM (trained on internet data) → Output: "Machine learning is a subset of AI..."
```

---

## 1.2 Understanding Embeddings

### What is an Embedding?

An **embedding** is a numerical representation (vector) of text that captures semantic meaning.

```
Word → Embedding (vector of numbers)
"King" → [0.2, -0.5, 0.8, 0.1, ...]  (e.g., 384 dimensions)
"Queen" → [0.25, -0.48, 0.79, 0.12, ...]
```

### Why Embeddings Matter

**Semantic Similarity**: Similar words have similar embeddings
```
Distance between "King" and "Queen" ≈ small (semantically related)
Distance between "King" and "Pizza" ≈ large (unrelated)
```

### How Embeddings Work

1. **Tokenization**: Break text into tokens
   ```
   "Hello world" → ["Hello", "world"]
   ```

2. **Encoding**: Convert tokens to embeddings using a model
   ```
   Model: sentence-transformers/all-MiniLM-L6-v2
   Input: "Hello world"
   Output: [0.1, 0.2, ..., -0.3] (384 dimensions)
   ```

3. **Similarity Calculation**: Use distance metrics
   ```
   Cosine Similarity (most common):
   score = (A · B) / (||A|| * ||B||)
   range: -1 to 1 (1 = identical, 0 = orthogonal, -1 = opposite)
   ```

### Real Example from Your Project

```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")

# Two sentences
sent1 = "The cat sat on the mat"
sent2 = "A kitten rested on the rug"

# Get embeddings
emb1 = model.encode(sent1)      # shape: (384,)
emb2 = model.encode(sent2)      # shape: (384,)

# Calculate similarity
import numpy as np
similarity = np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2))
print(similarity)  # ~0.85 (high because semantically similar)
```

---

## 1.3 Context Windows & Token Limits

### Understanding Tokens

A **token** is roughly 4 characters or 1 word.

```
"Hello world" = 2 tokens
"The quick brown fox" = 4 tokens
```

### Context Window

The **context window** is the maximum amount of information an LLM can process at once.

```
GPT-4o-mini: 128K tokens (~100,000 words)
Gemini 1.5: 1M tokens (~750,000 words)
Ollama (local): 4K-8K tokens (varies by model)
```

### Token Calculation Example

```python
# Your project uses this:
# Context block includes: system prompt + user prompt + retrieved chunks

tokens_used = len(system_prompt.split()) + len(user_prompt.split()) + sum(len(chunk.split()) for chunk in context)
# If this exceeds context window → error (context too long)
```

---

## 1.4 Temperature Parameter

**Temperature** controls creativity vs determinism in LLM responses.

```
Temperature = 0.0: Deterministic (same input = same output, boring)
Temperature = 0.5: Balanced
Temperature = 1.0: Creative (more varied outputs, can be inaccurate)

Your project uses: 0.2 (low temperature = factual answers)
```

---

## 1.5 The RAG Problem Without RAG

### Scenario 1: Ask LLM about company-specific data

```
Question: "What is Acme Corp's Q3 2024 revenue?"
LLM trained on data until April 2024: "I don't have that information"
```

### Scenario 2: Hallucination

```
Question: "Who is the CEO of Acme Corp?"
LLM (hallucinating): "John Smith" (completely made up)
```

### Scenario 3: Outdated Information

```
Question: "What's the latest product?"
LLM: "Product X" (released 3 years ago, now discontinued)
```

**Solution**: RAG (Retrieval Augmented Generation)

---

# PART 2: RAG ARCHITECTURE DEEP DIVE

## 2.1 What is RAG?

**RAG = Retrieval + Augmented + Generation**

```
┌─────────────────────────────────────────────────────────┐
│ 1. RETRIEVAL                                            │
│ User Question → Find similar documents from knowledge   │
│                                                         │
│ 2. AUGMENTATION                                         │
│ Combine retrieved docs + original question             │
│                                                         │
│ 3. GENERATION                                           │
│ Feed augmented prompt to LLM → Get answer              │
└─────────────────────────────────────────────────────────┘
```

---

## 2.2 The RAG Pipeline: Step-by-Step

### Phase 1: Ingestion (One-Time Setup)

```
[Raw Documents] (PDF, TXT, DOCX)
      ↓
[Chunking] → Break into overlapping pieces
      ↓
[Embeddings] → Convert chunks to vectors
      ↓
[Vector Store] → Store vectors + metadata
      ↓
[FAISS/Pinecone Index] → Ready for search
```

**Example from your project**:
```
Input: "company_report.pdf" (50 pages)
↓
Chunks: chunk_0 (900 chars), chunk_1 (900 chars), ...
↓
Embeddings: 
  chunk_0 → [0.1, 0.2, ..., -0.3] (384 dims)
  chunk_1 → [0.15, 0.22, ..., -0.28]
  ...
↓
Stored in FAISS with metadata: {"source": "company_report.pdf", "chunk_id": 0, ...}
```

### Phase 2: Query Processing (Real-Time)

```
User Question: "What did the company earn in Q3?"
      ↓
[Embed Question] → Convert to vector
      ↓
[Vector Search] → Find top-4 similar chunks
      ↓
[Augment Prompt] → Combine question + retrieved chunks
      ↓
[LLM] → Generate answer based on context
      ↓
Answer: "According to the report, Q3 revenue was $X million"
```

---

## 2.3 Chunking Strategy

### Why Chunking?

LLMs have token limits. Need to break large docs into manageable pieces.

### Chunking Parameters

```python
def chunk_text(text, chunk_size=900, overlap=150):
    """
    chunk_size: how many characters per chunk
    overlap: how many chars to repeat in next chunk
    """
```

### Visual Example

```
Full Text: "...50 pages of content..."

With overlap:
┌─────────────────────────────────┐
│ Chunk 0 (900 chars)             │
│ "The company was founded..."    │
└────────────────┬────────────────┘
                 │ (150 char overlap)
                 ├─────────────────────────────┐
                 │ Chunk 1 (900 chars)         │
                 │ "...in Silicon Valley..."   │
                 └────────────────┬────────────┘
                                  │ (150 char overlap)
                                  └─→ Chunk 2...
```

### Why Overlap?

```
Without overlap:
Chunk 1: "...The CEO announced..." 
Chunk 2: "...new product launch..."
→ Context break! We lose information about what product.

With overlap:
Chunk 1: "...The CEO announced the..." 
Chunk 2: "...announced the new product launch..."
→ Continuity preserved!
```

---

## 2.4 Vector Similarity Search

### The Search Process

```python
# User asks: "What is the company's strategy?"
query = "company strategy"

# Convert to embedding
query_embedding = embed(query)  # [0.12, -0.05, ..., 0.3]

# Compare with all stored chunks using cosine similarity
for each_chunk_embedding in vector_store:
    similarity_score = cosine_similarity(query_embedding, chunk_embedding)
    
# Get top-4 most similar chunks
top_results = sort_by_similarity(all_similarities)[:4]
```

### Example Scores

```
Chunk 5: "The company's strategy focuses on AI expansion..." 
Score: 0.89 ← Most similar

Chunk 12: "Our strategic initiatives for 2024..." 
Score: 0.85

Chunk 3: "Team members report to the VP..." 
Score: 0.45

Chunk 7: "Pizza is our favorite food..." 
Score: 0.01 ← Not relevant
```

---

## 2.5 Deduplication & Result Quality

### Why Deduplication?

```
Problem: Same information might appear in multiple chunks
→ LLM wastes context reading duplicates
→ Redundant source citations

Solution: Fingerprinting
```

### Your Project's Approach

```python
def _fingerprint(meta: dict) -> str:
    """Create unique ID for each chunk"""
    source = meta.get("source")      # "report.pdf"
    chunk_id = meta.get("chunk_id")  # 0
    text = meta.get("text")          # "The company..."
    
    # Combine and hash
    combined = f"{source}|{chunk_id}|{text}"
    return hashlib.sha1(combined).hexdigest()

# If we see this hash again → skip it
seen = {fingerprint(item) for item in existing_metadata}
for new_item in new_metadata:
    if fingerprint(new_item) not in seen:
        add_to_store(new_item)
```

---

# PART 3: YOUR PROJECT ARCHITECTURE

## 3.1 Project Structure Overview

```
RAG Knowledge Assistant
│
├── UI (Frontend)
│   ├── index.html ← User interface
│   ├── script.js ← API calls
│   └── styles.css ← Styling
│
├── API (Backend - FastAPI)
│   ├── /ingest ← Upload & index documents
│   ├── /chat ← Ask questions
│   └── /health ← Status check
│
├── Core Modules
│   ├── chunking.py ← Break docs into pieces
│   ├── embeddings.py ← Convert text to vectors
│   ├── llm.py ← Connect to LLM providers
│   ├── vector_store.py ← FAISS or Pinecone
│   ├── loaders.py ← Read PDF/TXT/DOCX
│   ├── schemas.py ← Data validation
│   └── config.py ← Settings from .env
│
├── Data
│   ├── raw/ ← Uploaded documents
│   └── index/ ← FAISS vectors + metadata
│
└── run.py ← Entry point (Uvicorn server)
```

---

## 3.2 Detailed Flow: Document Ingestion

### Step 1: User Uploads Files (UI)

```javascript
// ui/script.js
const files = fileInput.files;
const form = new FormData();
for (const file of files) {
    form.append('files', file);
}
await fetch('/ingest', { method: 'POST', body: form });
```

### Step 2: Save Files (API)

```python
# app/main.py - /ingest endpoint
for upload in files:
    suffix = Path(upload.filename).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:  # .pdf, .txt, .md, .docx
        continue
    
    target = raw_dir / upload.filename
    content = await upload.read()
    target.write_bytes(content)  # Save to disk
```

### Step 3: Load & Extract Text

```python
# app/loaders.py
full_text = load_document(target)  # Read PDF/TXT/DOCX

# For PDF:
reader = PdfReader(file_path)
pages = [page.extract_text() for page in reader.pages]
full_text = "\n".join(pages)

# For DOCX:
doc = Document(file_path)
full_text = "\n".join(paragraph.text for paragraph in doc.paragraphs)

# For TXT/MD:
full_text = file_path.read_text()
```

### Step 4: Chunk Text

```python
# app/chunking.py
chunks = chunk_text(full_text)

# Example:
# full_text = "The company was founded in 2010. Revenue grew 30% YoY..." (5000 chars)
# chunk_size = 900, overlap = 150
# Result:
#   Chunk 0: chars 0-900
#   Chunk 1: chars 750-1650 (overlap = 150)
#   Chunk 2: chars 1500-2400
#   ...
```

### Step 5: Generate Embeddings

```python
# app/embeddings.py
embedder = Embedder()
embeddings = embedder.encode(text_batch)

# For 100 chunks:
# Input: ["chunk_0_text", "chunk_1_text", ..., "chunk_99_text"]
# Output: [[0.1, 0.2, ..., -0.3], [...], ...]
#         (100 vectors, each with 384 dimensions)
```

### Step 6: Store in Vector DB

```python
# app/main.py - /ingest endpoint
vector_store.upsert(embeddings, metadata_batch)

# This calls either:
# - FaissStore.upsert() → stores in FAISS
# - PineconeStore.upsert() → stores in Pinecone
```

### Step 7: Deduplication in FaissStore

```python
# app/vector_store.py
def upsert(self, embeddings, metadata):
    existing = {_fingerprint(item) for item in self.metadata}
    filtered_vectors = []
    filtered_meta = []
    
    for vec, meta in zip(embeddings, metadata):
        fp = _fingerprint(meta)
        if fp in existing:
            continue  # Skip duplicate
        existing.add(fp)
        filtered_vectors.append(vec)
        filtered_meta.append(meta)
    
    if not filtered_vectors:
        return  # Nothing new to add
    
    # Convert to numpy and add to FAISS
    vectors = np.array(filtered_vectors, dtype="float32")
    if self.index is None:
        self.index = faiss.IndexFlatIP(vectors.shape[1])
    
    self.index.add(vectors)
    self.metadata.extend(filtered_meta)
    self._save()  # Persist to disk
```

---

## 3.3 Detailed Flow: Query Processing (Chat)

### Step 1: User Asks Question (UI)

```javascript
// ui/script.js
const query = "What is the company's revenue?";
const top_k = 4;

await fetch('/chat', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ query, top_k })
});
```

### Step 2: Embed Query (API)

```python
# app/main.py - /chat endpoint
query_vec = embedder.encode([request.query])[0]
# "What is the company's revenue?" → [0.05, -0.12, ..., 0.3]
```

### Step 3: Vector Search

```python
# app/vector_store.py - FAISS search
results = vector_store.search(query_vec, top_k=16)  # top_k * 4 for dedup

def search(self, query_vector, top_k=4):
    if self.index is None:
        return []
    
    q = np.array([query_vector], dtype="float32")
    scores, indices = self.index.search(q, top_k)
    
    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx < 0 or idx >= len(self.metadata):
            continue
        item = dict(self.metadata[idx])
        item["score"] = float(score)
        results.append(item)
    
    return results
    # Returns: [
    #     {
    #         "source": "report.pdf",
    #         "chunk_id": 5,
    #         "text": "Revenue in Q3 was $50M...",
    #         "score": 0.87
    #     },
    #     {...},
    #     ...
    # ]
```

### Step 4: Deduplication

```python
# app/main.py
def _dedupe_results(results, limit):
    seen = set()
    unique = []
    
    for item in results:
        key = (item.get("source"), item.get("chunk_id"), item.get("text"))
        if key in seen:
            continue
        seen.add(key)
        unique.append(item)
        if len(unique) >= limit:
            break
    
    return unique

results = _dedupe_results(results, request.top_k)
# Returns only 4 unique chunks
```

### Step 5: Prepare Context

```python
# app/main.py
context = [item.get("text", "") for item in results]
# ["Revenue in Q3 was $50M...", "Profit margin improved...", ...]

context_block = "\n\n".join(
    [f"[Chunk {idx + 1}]\n{chunk}" for idx, chunk in enumerate(context)]
)
# "[Chunk 1]\nRevenue in Q3 was $50M...\n\n[Chunk 2]\n..."
```

### Step 6: Call LLM

```python
# app/llm.py
SYSTEM_PROMPT = (
    "You are a helpful AI knowledge assistant. "
    "Use only the retrieved context when possible. "
    "If the context is insufficient, say what is missing clearly."
)

user_prompt = (
    f"Question:\n{query}\n\n"
    f"Retrieved Context:\n{context_block}\n\n"
    "Return a concise answer with key details."
)

# For Ollama:
url = f"{settings.ollama_base_url}/api/chat"
payload = {
    "model": "gpt-oss:120b",
    "stream": False,
    "messages": [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt}
    ],
    "options": {"temperature": 0.2}
}
response = httpx.post(url, json=payload)
answer = response.json()["message"]["content"]
```

### Step 7: Return Response

```python
# app/main.py
sources = [
    SourceChunk(
        source=item.get("source"),
        chunk_id=int(item.get("chunk_id")),
        score=float(item.get("score")),
        text=item.get("text")
    )
    for item in results
]

return ChatResponse(answer=answer, sources=sources)
# Frontend displays:
# - Answer from LLM
# - Retrieved source chunks with similarity scores
```

---

## 3.4 FAISS vs Pinecone: Your Choices

### FAISS (Your Current Choice)

```
Pros:
✓ Local, fast (no network latency)
✓ Free, no API keys
✓ Full control over data
✓ Good for small-medium datasets

Cons:
✗ Must run on same machine
✗ No auto-scaling
✗ Need manual updates
✗ Not distributed
```

**Your implementation**:
```python
class FaissStore(VectorStore):
    def __init__(self, index_dir: str):
        self.faiss_file = index_dir / "index.faiss"
        self.meta_file = index_dir / "metadata.json"
        self.index = faiss.IndexFlatIP(...)  # Inner product similarity
```

### Pinecone (Alternative)

```
Pros:
✓ Cloud-hosted, scalable
✓ No local storage needed
✓ Auto-sharding for large datasets
✓ Built-in performance monitoring

Cons:
✗ API key required
✗ Network latency
✗ Costs $
✗ Data privacy concerns
```

**Your implementation support**:
```python
class PineconeStore(VectorStore):
    def __init__(self):
        pc = Pinecone(api_key=settings.pinecone_api_key)
        self.index = pc.Index(settings.pinecone_index)
```

---

## 3.5 LLM Provider Integration

Your project supports 3 providers:

### 1. Ollama (Local)

```
Pros:
✓ Completely offline
✓ No API keys
✓ Privacy-focused
✓ Free

Cons:
✗ Requires local setup
✗ Slower than cloud
✗ Limited model selection

Your config:
OLLAMA_BASE_URL=https://ollama.com
OLLAMA_MODEL=gpt-oss:120b
```

### 2. OpenAI

```
Pros:
✓ Most capable models (GPT-4o-mini)
✓ Fast, reliable
✓ Good for production

Cons:
✗ Requires API key + payment
✗ Data sent to OpenAI
✗ Rate limits

Your config:
OPENAI_API_KEY=sk-...
OPENAI_MODEL=gpt-4o-mini
```

### 3. Gemini

```
Pros:
✓ Free tier available
✓ Good multilingual support
✓ Strong reasoning

Cons:
✗ API key required
✗ Different latency characteristics

Your config:
GEMINI_API_KEY=AIza...
GEMINI_MODEL=gemini-1.5-flash
```

---

# PART 4: INTERVIEW QUESTIONS & ANSWERS

## 4.1 Basic Conceptual Questions

### Q1: Explain RAG in simple terms

**Answer**:
RAG stands for Retrieval Augmented Generation. It's a technique to improve LLM responses by:

1. **Retrieval**: Search your documents to find relevant information
2. **Augmentation**: Combine the found information with the user's question
3. **Generation**: Feed this combined context to an LLM to generate accurate answers

**Example**:
```
Without RAG:
User: "What is our Q3 revenue?"
LLM: "I don't have access to real-time data"

With RAG:
User: "What is our Q3 revenue?"
System finds: "Q3 2024 revenue was $50 million"
LLM: "Based on the retrieved documents, Q3 revenue was $50 million"
```

---

### Q2: Why can't we just use LLMs directly without RAG?

**Answer**:
Three main problems:

1. **Knowledge Cutoff**: LLMs have a training date. They don't know about recent events.
   ```
   LLM trained until April 2024 doesn't know about May 2024 developments.
   ```

2. **Hallucination**: LLMs can confidently make up false information.
   ```
   User: "Who founded our startup?"
   LLM (hallucinating): "Jane Doe" (completely false)
   ```

3. **Proprietary/Private Data**: LLMs haven't seen company-specific information.
   ```
   User: "What's our internal security policy?"
   LLM: "I don't have access to that"
   ```

RAG solves all three by providing ground truth from your documents.

---

### Q3: What is an embedding? Why not just do keyword search?

**Answer**:
An **embedding** is a numerical vector that represents the semantic meaning of text.

**Keyword Search Limitation**:
```
Documents:
1. "The cat sat on the mat"
2. "The feline rested on the rug"

Query: "Where did the kitten sit?"

Keyword search: No match (kitten ≠ cat, sit ≠ sat)
Result: "No results found" ❌

Semantic search (embeddings):
Similarity("kitten", "cat") = 0.92 (very similar)
Similarity("sit", "sat") = 0.88 (very similar)
Result: Both documents found ✓
```

**Why Embeddings are Better**:
- Handle synonyms (cat ↔ feline)
- Understand negations (not bad ≠ good, but semantically related)
- Work across languages
- Scale to large documents

---

### Q4: What's the difference between embedding dimensions?

**Answer**:
Higher dimensions = more expressive, but more compute.

```
Your model: all-MiniLM-L6-v2 → 384 dimensions

Smaller model (e.g., 96 dims):
- Faster
- Less memory
- Lower quality

Larger model (e.g., 1536 dims):
- More accurate
- Slower
- More memory
```

**Vector Size Example**:
```
1000 documents
384 dimensions per embedding
Total: 1000 × 384 × 4 bytes = ~1.5 MB

vs.

1000 documents
1536 dimensions
Total: 1000 × 1536 × 4 bytes = ~6 MB
```

Your choice of 384 dims is optimal for local inference (FAISS).

---

### Q5: What happens if you don't use chunks?

**Answer**:
**Scenario**: Try to embed entire 50-page PDF without chunking.

**Problems**:

1. **Token Limit Exceeded**:
   ```
   50 pages × 500 words/page = 25,000 tokens
   Context window = 8,000 tokens
   Result: Cannot process ✗
   ```

2. **Low Retrieval Quality**:
   ```
   Embedding entire document captures overall theme
   But specific details get diluted
   Search returns entire document, not specific answers
   ```

3. **LLM Context Overflow**:
   ```
   If retrieval works, LLM gets 25,000 tokens of context
   But context window limit = 8,000 tokens
   Result: OOM error ✗
   ```

**Solution**: Chunks (900 chars each) solve all three problems.

---

## 4.2 Architecture & Design Questions

### Q6: Design a RAG system from scratch for a healthcare company

**Answer**:
Requirements:
- Security: HIPAA compliance needed
- Data: Medical records (PDFs, images)
- Scale: 100K+ documents
- Latency: <2 seconds per query

**Architecture**:
```
┌──────────────────────────────────────────────────┐
│ Input Layer                                      │
│ PDF/Text medical records (encrypted at rest)     │
└────────┬─────────────────────────────────────────┘
         │
┌────────▼─────────────────────────────────────────┐
│ Ingestion Pipeline (runs daily)                  │
│ 1. Load documents (keep local, no cloud)         │
│ 2. Anonymize PII (remove patient names, SSN)     │
│ 3. Chunk (500 chars for medical precision)       │
│ 4. Generate embeddings (medical-specific model)  │
│ 5. Upsert to Pinecone (with encryption keys)     │
└────────┬─────────────────────────────────────────┘
         │
┌────────▼─────────────────────────────────────────┐
│ Query Processing (real-time)                     │
│ 1. Embed query                                   │
│ 2. Search Pinecone for top-10 similar docs       │
│ 3. Re-rank using BM25 (keyword precision)        │
│ 4. Deduplicate & limit to top-4                  │
│ 5. Augment prompt with context                   │
│ 6. Call medical-fine-tuned LLM (gpt-4)           │
│ 7. Validate answer against source docs           │
└────────┬─────────────────────────────────────────┘
         │
┌────────▼─────────────────────────────────────────┐
│ Output Layer                                     │
│ Answer + source citations + confidence score     │
│ Log all queries for audit trail                  │
└──────────────────────────────────────────────────┘
```

**Key Decisions**:
- Chunk size: 500 chars (smaller for precision)
- Embedding model: domain-specific (trained on medical texts)
- Vector store: Pinecone (scalable, supports filtering)
- LLM: GPT-4 (highest accuracy for critical domain)
- Re-ranking: BM25 hybrid (keyword + semantic)
- Validation: Ensure citations match retrieved docs

---

### Q7: How would you optimize a RAG system for 10M documents?

**Answer**:

**Problem**: Current FAISS approach won't scale.
```
10M documents
384 dimensions
Memory needed: 10M × 384 × 4 bytes = ~14.7 GB
Search latency: Linear with vector count → slow ✗
```

**Optimization Strategy**:

1. **Use Approximate Nearest Neighbor (ANN)**:
   ```python
   # Instead of: faiss.IndexFlatIP (exact search)
   # Use: faiss.IndexIVFFlat (hierarchical search)
   
   index = faiss.IndexIVFFlat(dimension=384, nlist=1000)
   # 1000 clusters (IVF = Inverted File)
   # Search: ~1K distances instead of 10M
   # Trade-off: 5% accuracy loss for 100x speed
   ```

2. **Hierarchical Clustering**:
   ```
   All documents → 1000 clusters
   Query → Find closest cluster (fast)
   Search within cluster only
   Result: 100K docs searched instead of 10M
   ```

3. **Caching**:
   ```python
   @cache(ttl=3600)
   def search(query_text):
       # Cache results for 1 hour
       # 80% of queries repeat
       # Reduces actual searches by 80%
   ```

4. **Batch Processing**:
   ```python
   # Instead of processing one document at a time
   # Process 1000 documents in parallel
   # Embedding speed: 1 doc/s → 100 docs/s
   ```

5. **Reduce Embedding Dimension**:
   ```python
   # Use smaller model (96 dims instead of 384)
   # Memory: 2.5x reduction
   # Speed: 3x faster
   # Quality impact: ~10% reduction (acceptable)
   ```

6. **Quantization** (convert floats to ints):
   ```python
   # 32-bit floats → 8-bit ints
   # 4x memory reduction
   # Minimal accuracy loss
   
   # FAISS supports:
   faiss.IndexIVFPQ(dimension=384, nlist=1000, m=16, nbits=8)
   # PQ = Product Quantization
   ```

7. **Hybrid Search**:
   ```python
   # 70% semantic search (embedding)
   # 30% keyword search (BM25)
   # Combines strengths of both approaches
   ```

**Result**:
- Search latency: 5s → 50ms
- Memory: 14.7GB → 1.5GB
- Throughput: 1 query/s → 1000 queries/s

---

### Q8: How do you handle updates to the knowledge base?

**Answer**:

**Three Scenarios**:

1. **Add New Document**:
   ```python
   # Your project handles this:
   new_chunks = chunk_document(new_pdf)
   embeddings = encode(new_chunks)
   vector_store.upsert(embeddings, metadata)
   # Deduplication ensures no duplicates
   ```

2. **Update Existing Document**:
   ```
   Problem: Document updated but old version still in index
   Solution: Version everything
   
   Approach 1 (versioning):
   - Old: {source: "report.pdf", version: 1, chunk_id: 5}
   - New: {source: "report.pdf", version: 2, chunk_id: 5}
   - Query filter: version=latest
   
   Approach 2 (full reindex):
   - Delete all chunks from "report.pdf"
   - Re-ingest from scratch
   - Trade-off: Clean but slower
   ```

3. **Delete Document**:
   ```python
   # Filter by source before search
   results = vector_store.search(query_vec, top_k=4)
   results = [r for r in results if r['source'] != 'deleted_file.pdf']
   ```

**Your Project**:
Uses **fingerprinting** for deduplication:
```python
def _fingerprint(meta):
    source, chunk_id, text = meta['source'], meta['chunk_id'], meta['text']
    return sha1(f"{source}|{chunk_id}|{text}".encode()).hexdigest()

# Re-ingesting same file:
# Same fingerprint → skipped
# No duplicates created ✓
```

---

## 4.3 Production & Optimization Questions

### Q9: How do you monitor RAG quality in production?

**Answer**:

**Metrics to Track**:

1. **Retrieval Quality**:
   ```
   - Precision@K: "Of top-4 retrieved chunks, how many are relevant?"
   - Recall: "Of all relevant chunks in DB, how many were retrieved?"
   - MRR (Mean Reciprocal Rank): "At what position was the first relevant result?"
   
   Ideal: Precision@4 > 0.9, MRR > 0.7
   ```

2. **LLM Generation Quality**:
   ```
   - Faithfulness: "Does the answer match retrieved context?"
   - Hallucination rate: "% of answers with made-up info"
   - Citation accuracy: "Are cited sources correct?"
   
   Measure: Manual human review of 100 random queries/month
   ```

3. **Performance**:
   ```
   - Query latency: Track p50, p95, p99
   - Embedding latency: Should be <500ms
   - Search latency: Should be <100ms
   - LLM latency: Depends on model (100ms-5s)
   
   Target: End-to-end <5 seconds
   ```

4. **Data Quality**:
   ```
   - Document coverage: "What % of queries find relevant docs?"
   - Chunk quality: "Are chunks too large/small/overlapping?"
   - Deduplication rate: "What % of new ingestions are duplicates?"
   
   Target: Coverage > 85%
   ```

**Implementation**:
```python
from datetime import datetime
import logging

logger = logging.getLogger(__name__)

@app.post("/chat")
def chat(request: ChatRequest):
    start = time.time()
    
    # Track retrieval
    results = vector_store.search(query_vec, top_k=4)
    retrieval_time = time.time() - start
    retrieval_score = sum(r['score'] for r in results) / len(results)
    
    # Track LLM
    llm_start = time.time()
    answer = llm.answer(request.query, context)
    llm_time = time.time() - llm_start
    
    # Log metrics
    logger.info({
        'timestamp': datetime.now(),
        'query': request.query,
        'retrieval_time_ms': retrieval_time * 1000,
        'llm_time_ms': llm_time * 1000,
        'avg_score': retrieval_score,
        'results_count': len(results)
    })
    
    return ChatResponse(answer=answer, sources=sources)
```

---

### Q10: How would you improve answer quality?

**Answer**:

**Problem**: LLM sometimes returns partially relevant or outdated info.

**Solutions**:

1. **Better Chunk Boundaries**:
   ```python
   # Current: Fixed 900 char chunks (naive)
   # Better: Semantic chunking (break at paragraph/section ends)
   
   import nltk
   sections = split_by_sentences(text)  # Break at sentences
   chunks = []
   current = ""
   for section in sections:
       if len(current) + len(section) < 900:
           current += section
       else:
           if current:
               chunks.append(current)
           current = section
   ```

2. **Re-ranking Retrieved Results**:
   ```python
   # Current: Use only cosine similarity (one signal)
   # Better: Combine multiple signals
   
   import bm25s
   
   results = vector_store.search(query_vec, top_k=20)
   
   # Rescore with BM25 (keyword precision)
   texts = [r['text'] for r in results]
   bm25_scores = bm25_ranker.get_scores(query_text, texts)
   
   # Combine scores
   combined_scores = [
       0.7 * semantic_score + 0.3 * bm25_score
       for semantic_score, bm25_score in zip(..., bm25_scores)
   ]
   
   results = sorted_by(combined_scores)[:4]
   ```

3. **Prompt Engineering**:
   ```python
   # Current prompt:
   SYSTEM_PROMPT = "You are a helpful AI assistant. Use context when possible."
   
   # Better prompt:
   SYSTEM_PROMPT = """You are an expert Q&A assistant. 
   
   Rules:
   1. ONLY use information from the context provided
   2. If context is insufficient, explicitly say "Not found in documents"
   3. If multiple sources say different things, mention all viewpoints
   4. Cite specific chunks: [Chunk 1: Page 5]
   5. If you're unsure, ask for clarification
   6. Do NOT make up information
   
   Your response format:
   - Direct answer to the question
   - Supporting evidence from context
   - Source citations
   - Confidence level (High/Medium/Low)
   """
   ```

4. **Query Expansion**:
   ```python
   # Current: Search only for user's exact query
   # Better: Generate related queries and search all
   
   original_query = "revenue"
   expanded_queries = llm.expand_query(original_query)
   # ["revenue", "earnings", "income", "sales", "profit"]
   
   all_results = []
   for q in expanded_queries:
       q_vec = embedder.encode([q])[0]
       results = vector_store.search(q_vec, top_k=4)
       all_results.extend(results)
   
   # Rerank combined results
   results = dedupe_and_rerank(all_results)[:4]
   ```

5. **Confidence Scoring**:
   ```python
   # Current: Return answer as-is
   # Better: Attach confidence score
   
   def get_confidence(query, results, answer):
       confidence = 0.0
       
       # Factor 1: Average retrieval score
       avg_score = sum(r['score'] for r in results) / len(results)
       confidence += avg_score * 0.4  # 40% weight
       
       # Factor 2: Query-answer alignment
       answer_vec = embedder.encode([answer])[0]
       query_vec = embedder.encode([query])[0]
       alignment = cosine_similarity(answer_vec, query_vec)
       confidence += alignment * 0.3  # 30% weight
       
       # Factor 3: Source diversity
       sources = len(set(r['source'] for r in results))
       diversity_score = min(sources / 3, 1.0)  # Max 3 sources
       confidence += diversity_score * 0.3  # 30% weight
       
       return confidence
   
   confidence = get_confidence(query, results, answer)
   if confidence < 0.5:
       answer = "Low confidence. " + answer
   ```

---

## 4.4 Technical Deep-Dive Questions

### Q11: Explain how your project detects and prevents duplicate chunks

**Answer**:

**The Problem**:
```
Scenario: User uploads report.pdf twice
First upload: 100 chunks indexed
Second upload: Same 100 chunks ingested again
Result: Index now has 200 identical chunks
Impact: Duplicate citations, wasted storage, LLM confusion
```

**Your Solution: Fingerprinting**:

```python
def _fingerprint(meta: dict) -> str:
    """Create deterministic hash of chunk"""
    source = str(meta.get("source", ""))
    chunk_id = str(meta.get("chunk_id", ""))
    text = str(meta.get("text", ""))
    
    # Combine and hash
    raw = f"{source}|{chunk_id}|{text}".encode("utf-8")
    return hashlib.sha1(raw).hexdigest()

# Example:
meta1 = {"source": "report.pdf", "chunk_id": 0, "text": "Revenue Q3..."}
meta2 = {"source": "report.pdf", "chunk_id": 0, "text": "Revenue Q3..."}

fp1 = _fingerprint(meta1)  # "a1b2c3d4e5f6..."
fp2 = _fingerprint(meta2)  # "a1b2c3d4e5f6..." (identical!)

# Detection
existing = {fp1, fp2, ...}
for new_meta in new_batch:
    if _fingerprint(new_meta) in existing:
        skip(new_meta)  # Duplicate!
    else:
        add(new_meta)   # New chunk
```

**Why This Works**:
1. **Deterministic**: Same input = same hash always
2. **Unique**: Different chunks have different hashes (SHA1 collision rare)
3. **Fast**: Hash lookup is O(1)
4. **Simple**: No complex comparison logic needed

**Alternative Approaches**:

| Approach | Pros | Cons |
|----------|------|------|
| **Fingerprinting** (your choice) | Fast, simple, exact | Doesn't catch similar chunks |
| **Semantic Similarity** | Catches "same meaning" duplicates | Slow, threshold tuning |
| **Database Unique Constraints** | Prevents duplicates at DB layer | Tight coupling to DB schema |
| **Bloom Filters** | Memory efficient | Probabilistic (false positives) |

---

### Q12: How does FAISS IndexFlatIP work for similarity search?

**Answer**:

**IndexFlatIP = Flat Index with Inner Product**

```
"Flat" = exhaustive search (check all vectors)
"IP" = Inner Product (dot product) similarity
```

**Step-by-Step Example**:

```
Goal: Find 4 most similar vectors to query
Query: [0.5, -0.3, 0.8] (normalized)

Stored vectors (normalized):
vec_0: [0.4, -0.2, 0.85]
vec_1: [0.1, 0.9, -0.1]
vec_2: [0.48, -0.28, 0.82]
vec_3: [-0.2, 0.1, 0.5]

Calculate inner product (dot product) with query:
query · vec_0 = (0.5×0.4) + (-0.3×-0.2) + (0.8×0.85)
              = 0.2 + 0.06 + 0.68 = 0.94 ← Highest!

query · vec_1 = (0.5×0.1) + (-0.3×0.9) + (0.8×-0.1)
              = 0.05 - 0.27 - 0.08 = -0.30

query · vec_2 = (0.5×0.48) + (-0.3×-0.28) + (0.8×0.82)
              = 0.24 + 0.084 + 0.656 = 0.98 ← Even higher!

query · vec_3 = (0.5×-0.2) + (-0.3×0.1) + (0.8×0.5)
              = -0.1 - 0.03 + 0.4 = 0.27

Ranked:
1. vec_2: 0.98 ← Most similar
2. vec_0: 0.94
3. vec_3: 0.27
4. vec_1: -0.30
```

**Your Code**:
```python
class FaissStore(VectorStore):
    def __init__(self, index_dir: str):
        # Create IndexFlatIP
        # dimension = 384 (from embedding model)
        # Inner Product similarity
        self.index = faiss.IndexFlatIP(384)
    
    def search(self, query_vector, top_k=4):
        q = np.array([query_vector], dtype="float32")
        # FAISS search: find top_k vectors with highest dot product
        scores, indices = self.index.search(q, top_k)
        
        # scores: [[0.98, 0.94, 0.27, -0.30]] (inner products)
        # indices: [[2, 0, 3, 1]] (vector indices)
        
        return results
```

**Why Inner Product?**
- Normalized embeddings: IP = Cosine Similarity (more intuitive)
- Faster than Euclidean distance
- Higher is better (intuitive)

**Complexity**:
```
Time: O(n × d) where n = # vectors, d = dimensions
Space: O(n × d)

With 1M vectors and 384 dims:
Time per search: 384M operations (~100ms on GPU)
Space: ~1.5GB
```

---

### Q13: Your project uses Ollama. How do you handle local LLM inference?

**Answer**:

**Ollama Architecture**:
```
┌─────────────────────────────────────┐
│ Your FastAPI Application            │
│ (LLMClient._answer_ollama)           │
└──────────────┬──────────────────────┘
               │ HTTP POST
               ▼
┌─────────────────────────────────────┐
│ Ollama Server                       │
│ (http://localhost:11434)            │
│ - Manages model loading             │
│ - GPU memory management             │
│ - Context window handling           │
└──────────────┬──────────────────────┘
               │ Model inference
               ▼
┌─────────────────────────────────────┐
│ GPU/CPU                             │
│ Generate tokens sequentially        │
└─────────────────────────────────────┘
```

**Your Implementation**:
```python
def _answer_ollama(self, user_prompt: str) -> str:
    url = f"{settings.ollama_base_url.rstrip('/')}/api/chat"
    # URL: http://localhost:11434/api/chat
    
    headers = {"Content-Type": "application/json"}
    if settings.ollama_api_key:
        headers["Authorization"] = f"Bearer {settings.ollama_api_key}"
    
    payload = {
        "model": settings.ollama_model,        # "gpt-oss:120b"
        "stream": False,                       # Get full response at once
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt}
        ],
        "options": {
            "temperature": settings.llm_temperature  # 0.2
        }
    }
    
    # Make HTTP request
    response = httpx.post(url, json=payload, timeout=60.0)
    response.raise_for_status()
    
    # Parse response
    data = response.json()
    message_content = data["message"]["content"]
    return message_content
```

**Streaming vs Non-Streaming**:

```python
# Your setup: stream=False
# Single response after full generation
# Pros: Simple to handle, easier error handling
# Cons: Full latency before first token appears

# Alternative: stream=True
async def _answer_ollama_streaming(self, user_prompt: str):
    # Get generator of token chunks
    async for chunk in httpx.stream(...):
        # Process and yield each token
        # Pros: Lower perceived latency
        # Cons: More complex handling, harder error recovery
```

**Memory Management**:
```
Model: gpt-oss:120b (120 billion parameters)
Memory per model:
- Parameters: 120B × 2 bytes = 240GB (full precision)
- Quantized 4-bit: 120B × 0.5 bytes = 60GB
- Quantized 8-bit: 120B × 1 byte = 120GB

Context: 4K tokens × 384 embeddings = ~1.5MB

Typical setup:
- GPU: 24GB (high-end consumer GPU)
- Ollama quantizes model to fit
- Dynamic loading/unloading of models
```

**Error Handling**:
```python
try:
    response = httpx.post(url, json=payload, timeout=60.0)
    response.raise_for_status()
except httpx.ConnectError:
    # Ollama server not running
    return "Error: Cannot connect to Ollama server at " + url
except httpx.TimeoutException:
    # Model too slow (120B might be too large)
    return "Error: Ollama response timeout. Consider smaller model."
except Exception as exc:
    return f"Ollama error: {str(exc)}"
```

---

## 4.5 Data Privacy & Security Questions

### Q14: How would you implement privacy-preserving RAG?

**Answer**:

**Privacy Concerns**:
1. Documents exposed to cloud LLM provider
2. Queries logged/stored by provider
3. Embeddings sent over network
4. Vector store accessible to attackers

**Solutions**:

1. **Use Local LLM Only** (Your project supports this!):
   ```
   Ollama (local) ✓ Private
   OpenAI (cloud) ✗ Exposes data to third party
   ```

2. **Encrypt at Rest**:
   ```python
   from cryptography.fernet import Fernet
   
   # Store encrypted documents
   cipher = Fernet(encryption_key)
   encrypted_text = cipher.encrypt(document.encode())
   
   # Decrypt only when processing
   decrypted_text = cipher.decrypt(encrypted_text).decode()
   ```

3. **Encrypt in Transit**:
   ```
   HTTPS/TLS for all API calls
   Your project: FastAPI + HTTPS setup
   ```

4. **PII Anonymization**:
   ```python
   import re
   
   def anonymize_pii(text):
       # Remove emails
       text = re.sub(r'\S+@\S+', '[EMAIL]', text)
       
       # Remove phone numbers
       text = re.sub(r'\d{3}-\d{3}-\d{4}', '[PHONE]', text)
       
       # Remove SSN
       text = re.sub(r'\d{3}-\d{2}-\d{4}', '[SSN]', text)
       
       return text
   
   document = "Contact John at john@company.com or 555-123-4567"
   anonymized = anonymize_pii(document)
   # "Contact John at [EMAIL] or [PHONE]"
   ```

5. **Federated Learning**:
   ```
   Store documents locally (one per user)
   Compute embeddings locally
   Share only embeddings (not documents)
   Aggregate for global search
   ```

6. **Differential Privacy**:
   ```python
   # Add noise to embeddings to prevent membership inference
   import numpy as np
   
   noise = np.random.normal(0, epsilon, size=embedding.shape)
   private_embedding = embedding + noise
   ```

---

### Q15: How do you handle authentication in production RAG?

**Answer**:

**Current Setup**: No authentication (demo)
```python
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Open to everyone!
)
```

**Production Setup**:

```python
from fastapi.security import HTTPBearer, HTTPAuthCredential
from jose import JWTError, jwt
from fastapi import Security, HTTPException

security = HTTPBearer()

def verify_token(credentials: HTTPAuthCredential = Security(security)):
    token = credentials.credentials
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=["HS256"])
        user_id = payload.get("sub")
        if user_id is None:
            raise HTTPException(status_code=401)
        return user_id
    except JWTError:
        raise HTTPException(status_code=401)

@app.post("/chat")
def chat(request: ChatRequest, user_id: str = Depends(verify_token)):
    # Only authenticated users can access
    logger.info(f"User {user_id} asked: {request.query}")
    return ChatResponse(...)

@app.post("/ingest")
def ingest(files, user_id: str = Depends(verify_token)):
    # Only authenticated users can upload
    logger.info(f"User {user_id} uploaded {len(files)} files")
    return IngestResponse(...)
```

**Multi-Tenant Setup**:
```python
@app.post("/chat")
def chat(request: ChatRequest, user_id: str = Depends(verify_token)):
    # Search only user's own documents
    results = vector_store.search(
        query_vec,
        top_k=4,
        filter={"user_id": user_id}  # Only their docs
    )
    return ChatResponse(...)
```

---

# PART 5: CODING PATTERNS & EXAMPLES

## 5.1 Common Interview Coding Problems

### Problem 1: Implement Basic Embedding Similarity Search

```python
import numpy as np
from typing import List, Tuple

def cosine_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
    """Calculate cosine similarity between two vectors"""
    dot_product = np.dot(vec1, vec2)
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)
    return dot_product / (norm1 * norm2)

def find_similar_documents(query_embedding: List[float], 
                          document_embeddings: List[List[float]], 
                          top_k: int = 3) -> List[Tuple[int, float]]:
    """Find top_k most similar documents to query"""
    query = np.array(query_embedding)
    similarities = []
    
    for idx, doc_embedding in enumerate(document_embeddings):
        doc = np.array(doc_embedding)
        sim = cosine_similarity(query, doc)
        similarities.append((idx, sim))
    
    # Sort by similarity descending
    similarities.sort(key=lambda x: x[1], reverse=True)
    
    return similarities[:top_k]

# Example
query = [0.5, -0.3, 0.8]
docs = [
    [0.4, -0.2, 0.85],  # Similar
    [0.1, 0.9, -0.1],   # Not similar
    [0.48, -0.28, 0.82] # Very similar
]

results = find_similar_documents(query, docs, top_k=2)
print(results)  # [(2, 0.998), (0, 0.938)]
```

---

### Problem 2: Implement Text Chunking with Overlap

```python
def chunk_text_with_overlap(text: str, 
                            chunk_size: int = 100,
                            overlap: int = 20) -> List[str]:
    """Break text into overlapping chunks"""
    chunks = []
    start = 0
    
    while start < len(text):
        # Calculate end position
        end = min(start + chunk_size, len(text))
        
        # Extract chunk and ensure valid characters
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        
        # If we've reached the end, stop
        if end == len(text):
            break
        
        # Move start position with overlap
        start = max(0, end - overlap)
    
    return chunks

# Example
text = "Hello world! This is a test. The text continues here."
chunks = chunk_text_with_overlap(text, chunk_size=20, overlap=5)
for i, chunk in enumerate(chunks):
    print(f"Chunk {i}: {chunk}")

# Output:
# Chunk 0: Hello world!
# Chunk 1: world! This is a test.
# Chunk 2: is a test. The text
# Chunk 3: continues here.
```

---

### Problem 3: Implement Basic Vector Store

```python
from typing import List, Dict
import json
from pathlib import Path

class SimpleVectorStore:
    """Minimal vector store similar to your FAISS implementation"""
    
    def __init__(self, storage_path: str = "vectors.json"):
        self.storage_path = Path(storage_path)
        self.vectors: List[List[float]] = []
        self.metadata: List[Dict] = []
        self._load()
    
    def _load(self):
        """Load from disk if exists"""
        if self.storage_path.exists():
            data = json.loads(self.storage_path.read_text())
            self.vectors = data.get("vectors", [])
            self.metadata = data.get("metadata", [])
    
    def _save(self):
        """Save to disk"""
        data = {"vectors": self.vectors, "metadata": self.metadata}
        self.storage_path.write_text(json.dumps(data))
    
    def add(self, vector: List[float], metadata: Dict):
        """Add vector with metadata"""
        self.vectors.append(vector)
        self.metadata.append(metadata)
        self._save()
    
    def search(self, query_vector: List[float], top_k: int = 3) -> List[Dict]:
        """Find top_k similar vectors"""
        import numpy as np
        
        query = np.array(query_vector)
        similarities = []
        
        for idx, vec in enumerate(self.vectors):
            vec = np.array(vec)
            # Cosine similarity
            sim = np.dot(query, vec) / (np.linalg.norm(query) * np.linalg.norm(vec))
            similarities.append((idx, sim))
        
        # Sort and get top_k
        similarities.sort(key=lambda x: x[1], reverse=True)
        
        results = []
        for idx, score in similarities[:top_k]:
            result = dict(self.metadata[idx])
            result["score"] = float(score)
            results.append(result)
        
        return results

# Example usage
store = SimpleVectorStore()
store.add([0.5, -0.3, 0.8], {"doc": "report.pdf", "chunk": 0})
store.add([0.4, -0.2, 0.85], {"doc": "report.pdf", "chunk": 1})
store.add([0.1, 0.9, -0.1], {"doc": "other.pdf", "chunk": 0})

# Search
query = [0.48, -0.28, 0.82]
results = store.search(query, top_k=2)
for r in results:
    print(f"{r['doc']} chunk {r['chunk']}: score {r['score']:.2f}")
```

---

### Problem 4: Implement Deduplication with Fingerprinting

```python
import hashlib
from typing import List, Dict, Set

def fingerprint(item: Dict) -> str:
    """Create deterministic hash of item"""
    source = str(item.get("source", ""))
    chunk_id = str(item.get("chunk_id", ""))
    text = str(item.get("text", ""))
    
    combined = f"{source}|{chunk_id}|{text}"
    return hashlib.sha256(combined.encode()).hexdigest()

def deduplicate(items: List[Dict]) -> List[Dict]:
    """Remove duplicates while preserving order"""
    seen: Set[str] = set()
    result: List[Dict] = []
    
    for item in items:
        fp = fingerprint(item)
        if fp not in seen:
            seen.add(fp)
            result.append(item)
    
    return result

# Example
items = [
    {"source": "report.pdf", "chunk_id": 0, "text": "Revenue..."},
    {"source": "report.pdf", "chunk_id": 1, "text": "Profit..."},
    {"source": "report.pdf", "chunk_id": 0, "text": "Revenue..."},  # Duplicate
    {"source": "other.pdf", "chunk_id": 0, "text": "Revenue..."},   # Same text, different source
]

unique = deduplicate(items)
print(f"Removed {len(items) - len(unique)} duplicates")
# Output: Removed 1 duplicates
```

---

### Problem 5: Implement RAG Pipeline End-to-End

```python
from typing import List
import numpy as np

class RAGPipeline:
    """Complete RAG system (simplified)"""
    
    def __init__(self):
        self.documents: List[Dict] = []
        self.embeddings: List[np.ndarray] = []
    
    def ingest(self, docs: List[str]):
        """Step 1: Ingest documents"""
        for i, doc in enumerate(docs):
            # Chunk
            chunks = self._chunk(doc, chunk_size=100)
            
            # Embed (simulate)
            for j, chunk in enumerate(chunks):
                embedding = self._embed(chunk)  # Mock
                self.documents.append({
                    "doc_id": i,
                    "chunk_id": j,
                    "text": chunk
                })
                self.embeddings.append(embedding)
    
    def query(self, question: str, top_k: int = 3) -> str:
        """Step 2-3: Retrieve + Generate"""
        # Embed question
        q_embedding = self._embed(question)
        
        # Retrieve similar chunks
        similarities = []
        for idx, doc_emb in enumerate(self.embeddings):
            sim = np.dot(q_embedding, doc_emb) / (
                np.linalg.norm(q_embedding) * np.linalg.norm(doc_emb)
            )
            similarities.append((idx, sim))
        
        # Get top-k
        top_indices = sorted(similarities, key=lambda x: x[1], reverse=True)[:top_k]
        context_chunks = [self.documents[idx][0]["text"] for idx, _ in top_indices]
        
        # Generate answer (simulate LLM)
        answer = self._generate_answer(question, context_chunks)
        
        return answer
    
    def _chunk(self, text: str, chunk_size: int) -> List[str]:
        """Simple chunking"""
        return [text[i:i+chunk_size] for i in range(0, len(text), chunk_size)]
    
    def _embed(self, text: str) -> np.ndarray:
        """Mock embedding (random for demo)"""
        # In reality: use SentenceTransformer
        np.random.seed(hash(text) % 2**32)
        return np.random.randn(384)
    
    def _generate_answer(self, question: str, context: List[str]) -> str:
        """Mock LLM (concatenate context)"""
        return f"Answer to '{question}':\n" + "\n".join(context[:2])

# Usage
rag = RAGPipeline()
docs = [
    "Apple is a tech company. iPhone is popular.",
    "Microsoft makes Windows. Office is widely used."
]
rag.ingest(docs)

answer = rag.query("What products does Apple make?")
print(answer)
```

---

## 5.2 Optimization Techniques

### Pattern 1: Batch Processing Embeddings

```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")

# ❌ SLOW: Process one by one
texts = ["text1", "text2", ..., "text10000"]
embeddings = []
for text in texts:
    embedding = model.encode([text])
    embeddings.append(embedding)
# Time: 10 seconds per query (1M texts would take hours!)

# ✓ FAST: Batch process
batch_size = 32
embeddings = []
for i in range(0, len(texts), batch_size):
    batch = texts[i:i+batch_size]
    batch_embeddings = model.encode(batch)  # Vectorized
    embeddings.extend(batch_embeddings)
# Time: 2 seconds for all (5x faster!)
```

---

### Pattern 2: Caching with TTL

```python
from functools import lru_cache
import time
from typing import Tuple

class CachedEmbedder:
    def __init__(self):
        self.model = SentenceTransformer("all-MiniLM-L6-v2")
        self.cache = {}
        self.cache_ttl = 3600  # 1 hour
        self.cache_times = {}
    
    def encode(self, text: str):
        # Check cache
        if text in self.cache:
            cached_time = self.cache_times[text]
            if time.time() - cached_time < self.cache_ttl:
                return self.cache[text]  # Cache hit!
            else:
                del self.cache[text]  # Expired
        
        # Cache miss - compute
        embedding = self.model.encode([text])[0]
        self.cache[text] = embedding
        self.cache_times[text] = time.time()
        return embedding

# With 100 queries, 80% repeated:
# Without cache: 100 embeddings = 100 seconds
# With cache: 20 embeddings + 80 lookups = 2 seconds (50x faster!)
```

---

### Pattern 3: Hybrid Search (Semantic + Keyword)

```python
import bm25s
import numpy as np
from sentence_transformers import SentenceTransformer

class HybridSearch:
    def __init__(self):
        self.embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
        self.bm25_model = bm25s.BM25()
        self.documents = []
    
    def index(self, docs: List[str]):
        """Index documents"""
        self.documents = docs
        
        # BM25 indexing
        corpus_tokens = bm25s.tokenize(docs)
        self.bm25_model.index(corpus_tokens)
    
    def search(self, query: str, top_k: int = 5) -> List[Tuple[int, float]]:
        """Hybrid search combining semantic + keyword"""
        # Semantic search
        query_emb = self.embedding_model.encode([query])[0]
        doc_embs = self.embedding_model.encode(self.documents)
        semantic_scores = (doc_embs @ query_emb) / (
            np.linalg.norm(query_emb) * np.linalg.norm(doc_embs, axis=1)
        )
        
        # Keyword search
        query_tokens = bm25s.tokenize([query])
        keyword_scores, _ = self.bm25_model.retrieve(query_tokens, self.documents, k=top_k)
        keyword_scores = keyword_scores[0]
        
        # Combine (70% semantic, 30% keyword)
        combined_scores = 0.7 * semantic_scores + 0.3 * keyword_scores
        
        # Get top_k
        top_indices = np.argsort(-combined_scores)[:top_k]
        return [(idx, float(combined_scores[idx])) for idx in top_indices]

# Example
searcher = HybridSearch()
docs = [
    "Apple iPhone is a smartphone",
    "Orange is a fruit",
    "Apple pie is delicious"
]
searcher.index(docs)

# Query: "fruit"
results = searcher.search("fruit", top_k=2)
# Results: [(1, 0.85), (2, 0.42)]  ← Orange fruit ranks first!
```

---

# PART 6: COMMON PITFALLS & SOLUTIONS

## Pitfall 1: Duplicate Vectors in Vector Store

**Problem**:
```
Re-ingesting same document → Creates duplicate chunks
Query returns same answer 4 times from different vector IDs
```

**Solution**:
Your project uses fingerprinting. Always implement deduplication.

---

## Pitfall 2: Chunk Size Too Large

**Problem**:
```
chunk_size = 5000
- Can exceed LLM context window
- Information too diluted
- Query precision suffers
```

**Solution**:
```
chunk_size = 500-1000
- Fits in context window
- Specific information
- Better retrieval quality
```

---

## Pitfall 3: No Chunk Overlap

**Problem**:
```
Overlap = 0
Chunk 1: "The CEO announced..."
Chunk 2: "...new product launch"
Context loss at boundary!
```

**Solution**:
```
overlap = 150 (your project - good!)
Chunk 1: "The CEO announced..."
Chunk 2: "...announced the new product launch"
Context preserved!
```

---

## Pitfall 4: Ignoring Embedding Quality

**Problem**:
```
Using generic embeddings for specialized domain
- Medical documents need medical embeddings
- Legal documents need legal embeddings
```

**Solution**:
```python
# General domain (your project)
model = "all-MiniLM-L6-v2"  # Works fine

# Specialized domains
model = "medical-e5-large"      # For medical docs
model = "legal-e5-large"        # For legal docs
model = "scientific-e5-large"   # For research
```

---

## Pitfall 5: No Error Handling for LLM Failures

**Problem**:
```python
answer = llm.answer(query, context)  # What if LLM fails?
return ChatResponse(answer=answer)   # Crashes!
```

**Solution** (Your project does this!):
```python
try:
    llm = LLMClient()
    answer = llm.answer(request.query, context)
except Exception as exc:
    # Fallback to retrieval-only
    preview = "\n\n".join(context[:2])
    answer = f"LLM unavailable. Here's the context:\n{preview}"
```

---

## Pitfall 6: Inefficient Vector Search on Large Scale

**Problem**:
```
FAISS IndexFlatIP with 10M vectors
- O(n) search: 10M distances per query
- Slow! 5-10 seconds per query
```

**Solution**:
```python
# Use Approximate Nearest Neighbor (ANN)
index = faiss.IndexIVFFlat(dim=384, nlist=1000)
# 1000x speedup!
# Or use Pinecone with built-in optimization
```

---

## Pitfall 7: Poor Context Utilization

**Problem**:
```
LLM gets context but ignores it
Query: "What's our revenue?"
Answer: "I don't have enough information"
(Even though context contains the answer!)
```

**Solution**:
```python
# Better prompt engineering
SYSTEM_PROMPT = """
IMPORTANT: You MUST answer using ONLY the provided context.
If the answer is not in the context, explicitly say:
"This information is not available in the provided documents"
Do NOT make up information.
"""

# Re-rank results for relevance
# Use query expansion for better retrieval
# Validate answer against source before returning
```

---

# CONCLUSION

## Interview Preparation Checklist

Before your interview, make sure you can explain:

- [ ] What is GenAI and how it works
- [ ] What embeddings are and why they matter
- [ ] RAG pipeline: ingestion → retrieval → generation
- [ ] Your project architecture end-to-end
- [ ] Chunking strategy and why overlap matters
- [ ] Vector similarity search (cosine, inner product)
- [ ] Deduplication approach (fingerprinting)
- [ ] FAISS vs Pinecone trade-offs
- [ ] LLM provider integration
- [ ] Error handling and fallbacks
- [ ] Production optimization strategies
- [ ] Privacy and security considerations
- [ ] Common pitfalls and how to avoid them

## Key Talking Points for Your Project

1. **"Built end-to-end RAG system"** - Can explain full pipeline
2. **"Local inference with Ollama"** - Privacy-focused
3. **"FAISS vector database"** - Scalable to millions
4. **"Deduplication via fingerprinting"** - Prevents data waste
5. **"Multi-provider LLM support"** - OpenAI, Gemini, Ollama
6. **"Document loaders for multiple formats"** - PDF, DOCX, TXT, MD
7. **"FastAPI backend with web UI"** - Production-ready architecture
8. **"Error handling and fallbacks"** - Robust system

---

**Good luck with your interview! You've got this!** 🚀
