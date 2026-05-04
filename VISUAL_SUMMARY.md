# GenAI/RAG - Visual Summary & One-Pagers

## 🎯 RAG Pipeline at a Glance

```
┌─────────────────────────────────────────────────────────────────────┐
│                     RAG SYSTEM OVERVIEW                             │
└─────────────────────────────────────────────────────────────────────┘

PHASE 1: INDEXING (Offline, happens once per document)
┌─────────────┐        ┌──────────┐      ┌────────────┐      ┌──────────────┐
│   Documents │───────▶│ Chunking │─────▶│ Embeddings │─────▶│ Vector Store │
│  (PDF, TXT) │        │ (900ch)  │      │ (384 dims) │      │   (FAISS)    │
└─────────────┘        └──────────┘      └────────────┘      └──────────────┘
 "report.pdf"          Chunk 0, 1, 2...  [0.1, -0.2, ...]    → index.faiss
                       (150ch overlap)    Via SentenceBERT     + metadata.json

PHASE 2: QUERYING (Online, happens per user query)
┌──────────────┐      ┌────────────┐      ┌──────────────┐      ┌─────────────┐
│ User Question│──────▶│ Embeddings │─────▶│Vector Search │─────▶│   LLM       │
│"What is CEO?"│      │ (384 dims) │      │  (Top-4)     │      │  (Answer)   │
└──────────────┘      └────────────┘      └──────────────┘      └─────────────┘
                       [0.05, -0.1, ...]   Cosine Similarity    + Retrieved Docs
                                          Find 4 most similar    → Final Answer
```

---

## 📊 Key Formulas Quick Reference

### 1. Cosine Similarity (THE MOST IMPORTANT)
```
                    A · B
    cos(θ) = ───────────────────
             ||A|| × ||B||

Range: -1 to 1
Example:
  A = [0.5, -0.3, 0.8]  (Query)
  B = [0.4, -0.2, 0.85] (Document)
  
  A·B = 0.5×0.4 + (-0.3)×(-0.2) + 0.8×0.85 = 0.97
  ||A|| = √(0.5² + 0.3² + 0.8²) = 1.0
  ||B|| = √(0.4² + 0.2² + 0.85²) = 1.0
  
  cos(θ) = 0.97 / (1.0 × 1.0) = 0.97 ✓ Very similar
```

### 2. Token Calculation
```
Tokens ≈ Characters / 4
Tokens ≈ Words / 1.3

Example: "Hello world!" = 2 words ≈ 1.5 tokens ≈ 12/4 = 3 tokens
```

### 3. Memory Size for Vectors
```
Memory = Num_Vectors × Dimensions × Bytes_Per_Number

Example: 1 million vectors, 384 dimensions, 32-bit floats
Memory = 1,000,000 × 384 × 4 = 1,536,000,000 bytes ≈ 1.5 GB
```

---

## 🏗️ Your Project Architecture

```
┌──────────────────────────────────────────────────────────────┐
│                   YOUR RAG PROJECT                           │
└──────────────────────────────────────────────────────────────┘

Frontend (UI Layer):
┌─────────────────────────────────────────────────────────────┐
│ ui/
│ ├── index.html (User interface)
│ ├── script.js  (API calls, upload & chat)
│ └── styles.css (Styling)
└─────────────────────────────────────────────────────────────┘
            ↕ HTTP requests/responses

Backend (API Layer):
┌─────────────────────────────────────────────────────────────┐
│ app/main.py (FastAPI)
│ ├── /ingest endpoint  → uploads → chunks → embeddings → store
│ ├── /chat endpoint    → query → search → LLM → answer
│ ├── /health endpoint  → status check
│ └── CORSMiddleware    → allow browser requests
└─────────────────────────────────────────────────────────────┘
            ↕ Uses modules below

Core Modules:
┌─────────────────────────────────────────────────────────────┐
│ Document Processing:
│ ├── loaders.py    → Load PDF/TXT/DOCX from disk
│ └── chunking.py   → Break into 900-char chunks (overlap 150)
│
│ Embeddings:
│ └── embeddings.py → SentenceTransformer.encode()
│
│ Storage:
│ └── vector_store.py → FAISS (or Pinecone)
│
│ LLM:
│ └── llm.py → OpenAI/Gemini/Ollama inference
│
│ Config:
│ ├── config.py  → Settings from .env
│ └── schemas.py → Pydantic models for validation
└─────────────────────────────────────────────────────────────┘
            ↕ Uses external services

Data Storage:
┌─────────────────────────────────────────────────────────────┐
│ data/
│ ├── raw/        ← Uploaded documents
│ └── index/      ← FAISS vectors
│    ├── index.faiss    (binary, vectors)
│    └── metadata.json  (source, chunk_id, text)
└─────────────────────────────────────────────────────────────┘
```

---

## 🔄 Document Ingestion Flow (Step-by-Step)

```
User uploads: report.pdf (50 pages, 50,000 characters)
                     ↓
Step 1: Save to disk
        target = data/raw/report.pdf
                     ↓
Step 2: Load document
        text = load_pdf("report.pdf")
        text = "The company was founded..." (50,000 chars)
                     ↓
Step 3: Chunk text
        chunks = chunk_text(text, chunk_size=900, overlap=150)
        Result:
        - Chunk 0: chars 0-900 (900 chars)
        - Chunk 1: chars 750-1650 (900 chars, 150 overlap)
        - Chunk 2: chars 1500-2400 (900 chars)
        ...
        Total: ~56 chunks
                     ↓
Step 4: Generate embeddings
        embeddings = embedder.encode([chunk.text for chunk in chunks])
        Result: 56 embeddings, each 384 dimensions
        
        chunk_0: [0.1, 0.2, ..., -0.3]  (384 dims)
        chunk_1: [0.15, 0.22, ..., -0.28]
        ...
                     ↓
Step 5: Prepare metadata
        metadata = [
            {"source": "report.pdf", "chunk_id": 0, "text": "The company..."},
            {"source": "report.pdf", "chunk_id": 1, "text": "..."},
            ...
        ]
                     ↓
Step 6: Deduplicate (check for duplicates)
        existing_hashes = set()
        for meta in current_store:
            hash = sha256(f"{source}|{chunk_id}|{text}".encode())
            existing_hashes.add(hash)
        
        for new_meta in metadata:
            hash = sha256(f"{source}|{chunk_id}|{text}".encode())
            if hash NOT in existing_hashes:
                add_to_store(embedding, new_meta)
                     ↓
Step 7: Upsert to FAISS
        vector_store.upsert(embeddings, metadata)
        
        FAISS:
        - Adds 56 vectors to index
        - Updates metadata.json with source, chunk_id, text
        - Saves index.faiss (binary file)
                     ↓
Response to user:
        {
            "files_processed": 1,
            "chunks_indexed": 56,
            "vector_db": "faiss"
        }
```

---

## 💬 Query Processing Flow (Step-by-Step)

```
User asks: "What is the company's revenue?"
                     ↓
Step 1: Embed query
        query_embedding = embedder.encode(["What is company revenue?"])
        Result: 1 embedding (384 dims)
        [0.05, -0.12, ..., 0.3]
                     ↓
Step 2: Vector search
        results = vector_store.search(query_embedding, top_k=4)
        
        FAISS compares query embedding with all 56 stored embeddings:
        ├── Chunk 0: similarity = 0.15
        ├── Chunk 1: similarity = 0.92 ✓ High!
        ├── Chunk 2: similarity = 0.88 ✓ High!
        ├── Chunk 3: similarity = 0.02
        ├── Chunk 4: similarity = 0.91 ✓ High!
        └── Chunk 5: similarity = 0.89 ✓ High!
        
        Top-4 by similarity:
        [
            {"source": "report.pdf", "chunk_id": 1, "score": 0.92, "text": "Revenue Q3..."},
            {"source": "report.pdf", "chunk_id": 4, "score": 0.91, "text": "Profit..."},
            {"source": "report.pdf", "chunk_id": 2, "score": 0.89, "text": "Growth..."},
            {"source": "report.pdf", "chunk_id": 5, "score": 0.88, "text": "Forecast..."},
        ]
                     ↓
Step 3: Deduplicate (remove near-duplicates)
        seen = set()
        for result in search_results:
            key = (source, chunk_id, text)
            if key not in seen:
                unique_results.append(result)
                seen.add(key)
        
        Result: 4 unique results (no duplicates)
                     ↓
Step 4: Extract context
        context = [
            "Revenue Q3 was $50 million",
            "Profit margin improved 10%",
            "Growth rate 25% YoY",
            "Forecast Q4: $52 million"
        ]
                     ↓
Step 5: Augment prompt for LLM
        SYSTEM_PROMPT = "You are helpful. Use context when possible."
        
        USER_PROMPT = "Question: What is company revenue?
        
        Retrieved Context:
        [Chunk 1]
        Revenue Q3 was $50 million
        
        [Chunk 2]
        Profit margin improved 10%
        
        [Chunk 3]
        Growth rate 25% YoY
        
        [Chunk 4]
        Forecast Q4: $52 million
        
        Return a concise answer with key details."
                     ↓
Step 6: Call LLM (Ollama)
        Ollama receives:
        - System message (role: system, content: SYSTEM_PROMPT)
        - User message (role: user, content: USER_PROMPT)
        - Temperature: 0.2 (factual, not creative)
        
        Ollama generates:
        "Based on the provided documents, Q3 revenue was $50 million
         with a 25% year-over-year growth rate. Profit margin improved
         by 10%, and Q4 forecast is $52 million."
                     ↓
Step 7: Package response
        Response = {
            "answer": "Based on the provided documents...",
            "sources": [
                {
                    "source": "report.pdf",
                    "chunk_id": 1,
                    "score": 0.92,
                    "text": "Revenue Q3 was..."
                },
                ...
            ]
        }
                     ↓
Frontend displays:
        - Answer from LLM
        - 4 source chunks with similarity scores
        - User can click on sources to expand
```

---

## 🎓 Embedding Intuition (Visual)

```
Imagine 384-dimensional space (too high to visualize, but imagine 2D):

                      y-axis (semantic dimension 2)
                      ↑
          "Apple"     │     "Macintosh"
           •          │          •
            \         │         /
             \        │        /
              \       │       /
               \      │      / ← All "Apple-related" things cluster
                \     │     /      together (similar vectors)
                 \    │    /
                  \   │   /
                   \  │  /
                    \ │ /
        ────────────•─┼─•─────────────► x-axis
                   O  │  "Orange"
                      │    •
                      │   
                      │ "Pizza"
                      │   • (far from Apple/Orange)
                      
Distance between "Apple" and "Macintosh" = small (similar meaning)
Distance between "Apple" and "Pizza" = large (different meaning)

Your embedding model learns these relationships automatically!
```

---

## 🔧 Chunking Visualization

```
Original Document (5000 characters):
┌─────────────────────────────────────────────────────────────┐
│ The company was founded in 2010 by Steve Jobs...            │
│ ... (thousands of characters) ...                           │
│ ...We forecast 30% growth next year. Contact us for details.│
└─────────────────────────────────────────────────────────────┘
                 5000 characters total

WITHOUT OVERLAP (naive):
┌──────────────────┐ ┌──────────────────┐ ┌──────────────────┐
│ Chunk 0          │ │ Chunk 1          │ │ Chunk 2          │
│ (900 chars)      │ │ (900 chars)      │ │ (remaining)      │
│                  │ │                  │ │                  │
│ ...founded       │ │ ...was huge...   │ │ ...30% growth... │
│ ...Steve Jobs    │ │ ...expansion     │ │ Contact us       │
│ ...2010...       │ │ ...market...     │ │                  │
└──────────────────┘ └──────────────────┘ └──────────────────┘

Problem: Context boundary lost!
Chunk 0 ends mid-sentence, Chunk 1 starts mid-thought

WITH OVERLAP (your project):
┌──────────────────────────────┐
│ Chunk 0 (900 chars)          │
│                              │
│ ...founded...Steve Jobs...   │
└──────────────────┬───────────┘
                   │
        ┌──────────┴────────────┐
        │ 150 char overlap      │
        │                       │
        └──────────┬────────────┐
┌──────────────────▼───────────┐
│ Chunk 1 (900 chars)          │
│                              │
│ ...Steve Jobs...expansion    │
└──────────────────┬───────────┘
                   │
        ┌──────────┴────────────┐
        │ 150 char overlap      │
        │                       │
        └──────────┬────────────┐
┌──────────────────▼───────────┐
│ Chunk 2 (900 chars)          │
│                              │
│ ...expansion...30% growth    │
└──────────────────────────────┘

Benefit: Context preserved across boundaries!
```

---

## 📈 Performance Comparison

```
Architecture Choice Impact:

                     ┌─────────────────────┬──────────────────┐
                     │ Latency             │ Quality          │
┌────────────────────┼─────────────────────┼──────────────────┤
│ FAISS (exact)      │ 1-5 sec (1M docs)   │ 100% accurate    │
│ FAISS (IVF)        │ 100-500ms (1M docs) │ 95% accurate     │
│ Pinecone (cloud)   │ 50-200ms (10M docs) │ 98% accurate     │
│ + caching (80% hit)│ 5-50ms              │ 100% (cached)    │
│ + re-ranking       │ +200ms              │ +5% accuracy     │
└────────────────────┴─────────────────────┴──────────────────┘

Your project (default):
- FAISS Exact + Ollama
- First query: ~1500ms (embedding 50ms + search 100ms + LLM 1000ms)
- Cached query: ~100ms
- Accuracy: 100% (exact match + local LLM)

```

---

## 🎯 Decision Making Matrix

```
┌─────────────────────────────────────────────────────────────┐
│ WHICH VECTOR DB TO USE?                                     │
└─────────────────────────────────────────────────────────────┘

Data Size < 1M vectors?
├─ YES → Use FAISS ✓
│   └─ Local, fast, free (good for projects)
│
└─ NO → Need scalability?
    ├─ YES, money available → Use Pinecone ✓
    │   └─ Cloud, auto-scaling, built-in optimization
    │
    └─ YES, self-hosted → Use Milvus ✓
        └─ Self-hosted, scalable, complex setup

┌─────────────────────────────────────────────────────────────┐
│ WHICH EMBEDDING MODEL TO USE?                               │
└─────────────────────────────────────────────────────────────┘

Speed critical (mobile/edge)?
├─ YES → Use "gte-small" (384 dims) ✓
│   └─ Very fast, decent quality
│
└─ NO → Quality critical?
    ├─ YES → Use "bge-large-en-v1.5" (1024 dims) ✓
    │   └─ Best quality, slower
    │
    └─ General use → Use "all-MiniLM-L6-v2" (384 dims) ✓
        └─ Good balance (your choice!)

┌─────────────────────────────────────────────────────────────┐
│ WHICH LLM TO USE?                                           │
└─────────────────────────────────────────────────────────────┘

Privacy critical?
├─ YES → Use Ollama (local) ✓
│   └─ No data leaves machine, free
│
└─ NO → Quality critical?
    ├─ YES → Use GPT-4 ✓
    │   └─ Best reasoning, fastest
    │
    └─ Cost sensitive → Use Gemini (free tier) ✓
        └─ Good balance of quality and cost
```

---

## 🚀 Scaling Progression

```
Stage 1: Prototype (YOUR PROJECT)
├─ 1K-10K documents
├─ FAISS (local SSD)
├─ Ollama (local GPU)
├─ Single server
└─ Latency: 1-5 seconds

       UPGRADE →

Stage 2: Production
├─ 100K-1M documents
├─ FAISS + Redis cache
├─ GPT-4 API
├─ Docker + Kubernetes (2-5 servers)
└─ Latency: 500ms-1s

       UPGRADE →

Stage 3: Scale
├─ 1M-10M documents
├─ Pinecone (cloud)
├─ GPT-4 + caching
├─ Multi-region deployment
└─ Latency: 100-300ms

       UPGRADE →

Stage 4: Enterprise
├─ 10M-100M documents
├─ Distributed FAISS + Pinecone
├─ Custom fine-tuned models
├─ Multi-tenant isolation
└─ Latency: 50-100ms, 99.99% uptime
```

---

## 💡 Quick Troubleshooting

```
Problem: Search results not relevant
Symptoms: Top-4 chunks don't answer the question

Solution:
1. Check chunk size (900 chars good)
2. Check overlap (150 chars good)
3. Check embedding model (all-MiniLM ok, try bge-large for better)
4. Try query expansion (search multiple variations)
5. Try re-ranking with BM25

─────────────────────────────────────────

Problem: Slow queries (> 2 seconds)
Symptoms: Users waiting, timeouts

Solution:
1. Add caching (Redis) → 80% queries cached
2. Use IVF clustering → 10x faster
3. Reduce top-k from 4 to 2 (less LLM time)
4. Use faster model (Ollama 7B instead of 120B)

─────────────────────────────────────────

Problem: LLM hallucinating (making up answers)
Symptoms: Answers don't match retrieved context

Solution:
1. Lower temperature (0.2 better than 1.0)
2. Better prompt engineering (explicit instructions)
3. Validate answer against sources before returning
4. Use citation (quote from chunk)

─────────────────────────────────────────

Problem: Running out of memory
Symptoms: OOM errors, slowdowns

Solution:
1. Reduce embedding dimensions (384 → 96)
2. Quantize vectors (float32 → int8)
3. Prune old documents (keep recent)
4. Switch to Pinecone (cloud scaling)
```

---

## 📋 Your Project Advantages (For Interview)

```
What makes YOUR RAG PROJECT impressive:

✓ Complete pipeline: Upload → Embed → Store → Retrieve → Generate
✓ Multi-format support: PDF, DOCX, TXT, MD (not just text)
✓ Multi-provider LLM: Ollama, OpenAI, Gemini (flexible)
✓ Deduplication: Fingerprinting prevents waste
✓ Error handling: Fallback to retrieval-only if LLM fails
✓ Production-ready: FastAPI, Docker-friendly, .env config
✓ Modern stack: Pydantic, CORS, async/await
✓ Clean code: Modular design (separate concerns)

Key differentiator: Most RAG projects don't handle:
1. Deduplication properly
2. Multiple document formats
3. Multiple LLM providers
4. Graceful degradation
```

---

**Print this page and keep nearby during interview!** 📌
