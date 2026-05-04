# GenAI/RAG Interview - Study Roadmap & Checklist

## 📚 STUDY MATERIALS CREATED

You now have 4 comprehensive guides:

1. **[INTERVIEW_PREP.md](./INTERVIEW_PREP.md)** - Main guide (50KB)
   - Part 1: Core GenAI concepts (embeddings, tokens, temperature)
   - Part 2: RAG architecture (ingestion, retrieval, generation)
   - Part 3: Your project walkthrough
   - Part 4: 15 common interview questions with answers
   - Part 5: Coding patterns & examples
   - Part 6: Common pitfalls

2. **[QUICK_REFERENCE.md](./QUICK_REFERENCE.md)** - Quick lookup (20KB)
   - Key formulas (cosine similarity, token calc)
   - Vector DB comparison table
   - Embedding models comparison
   - Decision trees for architecture
   - Advanced topics (query expansion, re-ranking, etc.)

3. **[CODING_INTERVIEW_PRACTICE.md](./CODING_INTERVIEW_PRACTICE.md)** - Coding problems (40KB)
   - Warm-up: Implement cosine similarity, top-k search
   - Core algorithms: Deduplication, vector store
   - System design: Scale RAG to 100M docs
   - Mock interview with real scenario

---

## 🎯 WEEK-BY-WEEK STUDY PLAN

### Week 1: Foundations (10 hours)

**Day 1-2: Core Concepts** (3 hours)
- [ ] Read INTERVIEW_PREP Part 1 (Embeddings, Tokens)
- [ ] Understand: What is an embedding? Why cosine similarity?
- [ ] Practice: Write cosine similarity function (CODING_INTERVIEW_PRACTICE P1.1)
- [ ] Quiz yourself: Explain embeddings to someone without ML background

**Day 3-4: RAG Pipeline** (2 hours)
- [ ] Read INTERVIEW_PREP Part 2 (RAG Architecture)
- [ ] Visualize: Draw the pipeline on paper (ingest → retrieval → generation)
- [ ] Practice: Implement text chunking with overlap (CODING_INTERVIEW_PRACTICE P1.4)
- [ ] Understand: Why chunking? Why overlap?

**Day 5-7: Your Project** (5 hours)
- [ ] Read INTERVIEW_PREP Part 3 (Your Project Architecture)
- [ ] Read through your actual project code:
  - [ ] `app/main.py` - FastAPI endpoints
  - [ ] `app/vector_store.py` - FAISS implementation
  - [ ] `app/embeddings.py` - Embedding generation
  - [ ] `app/llm.py` - LLM integration
- [ ] Trace: How does a document flow from upload to indexed?
- [ ] Trace: How does a query flow from user input to answer?

---

### Week 2: Deep Dives (10 hours)

**Day 1-2: Interview Questions** (3 hours)
- [ ] Read INTERVIEW_PREP Part 4 (Q&A section)
- [ ] For each question (15 total):
  - [ ] Read the answer
  - [ ] Explain it to yourself out loud
  - [ ] Write a 2-minute version
  - [ ] Identify the key insight
- [ ] Practice: Answer Q1-Q5 without looking

**Day 3-4: Coding Patterns** (3 hours)
- [ ] Read INTERVIEW_PREP Part 5 (Coding Patterns)
- [ ] Implement each pattern:
  - [ ] Batch processing embeddings
  - [ ] Caching with TTL
  - [ ] Hybrid search
- [ ] Test each on sample data
- [ ] Understand the performance improvements

**Day 5-7: System Design** (4 hours)
- [ ] Read QUICK_REFERENCE (Comparison tables, decision trees)
- [ ] Study: CODING_INTERVIEW_PRACTICE P3.1 (Scalable system)
- [ ] Practice: Design for your own use case
- [ ] Understand: FAISS vs Pinecone vs Milvus trade-offs

---

### Week 3: Practice & Polish (10 hours)

**Day 1-3: Coding Problems** (5 hours)
- [ ] Complete CODING_INTERVIEW_PRACTICE problems in order:
  - [ ] P1.1: Cosine similarity (warm-up)
  - [ ] P1.4: Chunking with overlap (warm-up)
  - [ ] P2.1: Deduplication (core)
  - [ ] P2.2: Vector store (core)
  - [ ] P2.3: Hybrid search (advanced)
  - [ ] P2.4: Full RAG pipeline (advanced)
- [ ] Time yourself: Should take 20-60 min each
- [ ] Explain your code after writing

**Day 4-5: Mock Interview** (2 hours)
- [ ] Read CODING_INTERVIEW_PRACTICE P5 (Mock Interview)
- [ ] Simulate real interview:
  - [ ] Set 60-minute timer
  - [ ] Start with problem description
  - [ ] Think out loud (pretend someone is listening)
  - [ ] Write code
  - [ ] Explain trade-offs
  - [ ] Discuss optimizations
- [ ] Record yourself or write down your approach

**Day 6-7: Review & Gaps** (3 hours)
- [ ] Look at QUICK_REFERENCE - are there formulas you don't know?
- [ ] Re-read INTERVIEW_PREP Part 6 (Pitfalls) - could this happen in your project?
- [ ] Create a one-page cheat sheet with:
  - [ ] Key terms (embedding, token, cosine similarity, etc.)
  - [ ] Important numbers (your project's chunk size, overlap, model dims)
  - [ ] Common patterns (fingerprinting, deduplication, caching)

---

## 🎤 INTERVIEW CHEAT SHEET (Memorize This!)

### Key Concepts (30 seconds each)

**Q: What's an embedding?**
A: "A vector of numbers representing semantic meaning. Similar texts have similar embeddings."

**Q: Why RAG?**
A: "LLMs can't see your data or recent info. RAG retrieves relevant documents, augments the prompt, and feeds to LLM for grounded answers."

**Q: How does your project work?**
A: "Upload documents → chunk into 900-char pieces → embed with SentenceTransformer → store in FAISS → user asks query → retrieve top-4 chunks → pass to LLM (Ollama) → return answer with sources."

**Q: Why chunking?**
A: "Documents are large. Need to break into pieces that fit LLM context window (~8K tokens). Also improves retrieval precision."

**Q: Why overlap?**
A: "Prevents context loss at chunk boundaries. If boundary cuts sentence mid-way, information is lost."

**Q: Deduplication?**
A: "Create fingerprint (hash of source+chunk_id+text). If seen before, skip. Prevents storing same chunk multiple times."

**Q: FAISS vs Pinecone?**
A: "FAISS: local, fast, free (trade-off: limited scale). Pinecone: cloud, scalable, paid (trade-off: latency, data privacy)."

### Numbers to Remember

```
Your project:
- Chunk size: 900 characters
- Overlap: 150 characters
- Embedding dims: 384 (all-MiniLM-L6-v2)
- Default top-k: 4 chunks
- LLM temperature: 0.2 (factual)

General:
- 1 token ≈ 4 characters
- Context window (GPT-4o-mini): 128K tokens
- Cosine similarity range: -1 to 1 (1 = identical)
- Time breakdown: retrieval 10ms, LLM 1000ms, total 1+ sec
```

### Your Project Differentiators

In the interview, mention:
1. "Supports 3 LLM providers (Ollama, OpenAI, Gemini)"
2. "Implements deduplication via fingerprinting"
3. "Handles multiple document formats (PDF, DOCX, TXT, MD)"
4. "Graceful error handling with retrieval-only fallback"
5. "Built with FastAPI + FAISS (local, production-ready)"

---

## ❓ FAQ DURING INTERVIEW

### "Can you explain RAG in 2 minutes?"

```
"RAG stands for Retrieval Augmented Generation. Here's the flow:

1. Offline (Ingestion): Take documents, split into chunks,
   convert each to a vector using embeddings, store in vector DB.

2. Online (Query):
   a) User asks a question
   b) Convert question to vector
   c) Search vector DB for similar chunks
   d) Take top-k chunks as context
   e) Feed question + context to LLM
   f) LLM generates answer grounded in retrieved context

This solves the problem that LLMs hallucinate or don't know
proprietary data. RAG ensures answers come from your documents."
```

### "How would you optimize this?"

```
"Depends on the bottleneck:

If speed is the issue (> 2 seconds):
- Use approximate search (IVF clustering) instead of exact
- Implement caching (80% queries are duplicates)
- Batch embeddings

If accuracy is low:
- Use re-ranking (cross-encoder refinement)
- Query expansion (search 3 variations)
- Better chunk boundaries (semantic, not fixed size)

If scale is an issue (millions of docs):
- Switch from FAISS to Pinecone
- Use quantization (reduce vector size)
- Implement hierarchical clustering
"
```

### "What are trade-offs in your design?"

```
"My current design (FAISS + Ollama):

Pros:
✓ Local inference (privacy, no API calls)
✓ Free (no Pinecone costs)
✓ Simple to understand and modify
✓ Good for small-medium datasets

Cons:
✗ Limited to single machine (no horizontal scaling)
✗ Ollama (120B model) is slower than GPT-4
✗ FAISS doesn't scale past ~10M vectors easily
✗ No distributed caching

For production, I'd add:
- Pinecone for scalability
- GPT-4 for quality
- Redis for caching
- Kubernetes for scaling
"
```

### "What's a challenge you faced?"

```
"During development, I found documents weren't deduplicating properly.
Same document uploaded twice created identical chunks in the vector store.

The issue: Embeddings are identical, but vector IDs are different.
Query returned the same answer 4 times from different sources.

Solution: Implement fingerprinting - hash the (source, chunk_id, text)
tuple. Before adding vectors, check if fingerprint exists. Skip if yes.

Result: Eliminated ~15% redundant storage without extra compute.
It taught me that in production, data quality is critical."
```

---

## 🔧 BEFORE THE INTERVIEW

### Day Before

- [ ] Sleep well (at least 7 hours)
- [ ] Re-read your project's main.py and vector_store.py
- [ ] Practice your 2-minute RAG explanation
- [ ] Review QUICK_REFERENCE cheat sheet
- [ ] Prepare 1 question to ask interviewer

### Day Of

- [ ] Eat breakfast / stay hydrated
- [ ] Test your setup (camera, mic, internet)
- [ ] Have INTERVIEW_PREP open on second monitor (if allowed)
- [ ] Start 5 minutes early
- [ ] Take deep breath - you've prepared!

### During Interview

1. **Listen carefully** - Let them finish before answering
2. **Ask clarifying questions** - "How many documents? What latency?"
3. **Think out loud** - Show your reasoning
4. **Draw diagrams** - Visualize architecture
5. **Use examples** - Concrete examples > abstract concepts
6. **Discuss trade-offs** - Show you understand complexity
7. **Admit unknowns** - "I haven't used Milvus, but here's my understanding..."

---

## 📊 CONFIDENCE CHECK

Before interview, rate yourself 1-10 on each:

- [ ] Embeddings & similarity: ___ / 10
- [ ] RAG architecture: ___ / 10
- [ ] Your project code: ___ / 10
- [ ] Chunking & overlap: ___ / 10
- [ ] Vector DB choices: ___ / 10
- [ ] LLM integration: ___ / 10
- [ ] Deduplication: ___ / 10
- [ ] Scaling strategies: ___ / 10
- [ ] Coding patterns: ___ / 10
- [ ] System design: ___ / 10

**Target**: 8+ on all

If any are < 8:
- [ ] Re-read that section in INTERVIEW_PREP
- [ ] Code a simple example
- [ ] Explain it to yourself

---

## 💡 INSIDER TIPS

### What Interviewers Look For

1. **Fundamentals**: Do you understand WHY, not just HOW?
2. **Communication**: Can you explain complex ideas simply?
3. **Trade-offs**: Do you know when each solution is best?
4. **Depth**: Can you go deep into one area?
5. **Growth**: Are you curious and willing to learn?
6. **Humility**: Do you admit what you don't know?

### What Kills Candidates

❌ Not asking clarifying questions  
❌ Jumping to complex solutions  
❌ Not explaining reasoning  
❌ Claiming to know everything  
❌ Talking too much without listening  
❌ Making up metrics/numbers

### What Gets Strong Offers

✅ Clear communication  
✅ Sound reasoning  
✅ Honest about limitations  
✅ Thoughtful trade-off analysis  
✅ Specific project examples  
✅ Passion for the domain  

---

## 🎓 AFTER THE INTERVIEW

### Within 24 Hours

1. Send thank you email
2. Mention specific things you discussed (shows you listened)
3. Reference your project and enthusiasm
4. Ask about next steps

### Example Email:

```
Subject: Thank you for the GenAI/RAG discussion

Hi [Interviewer Name],

Thank you for the thoughtful conversation about RAG systems. 
I particularly enjoyed discussing the deduplication approach 
and how it could scale to 100M documents with Pinecone.

The system design questions really made me think about 
trade-offs between accuracy and latency - something I'll 
explore further in my project.

I'm excited about the possibility of joining the team and 
contributing to [Company]'s GenAI initiatives.

Best regards,
[Your Name]
```

---

## 📖 RECOMMENDED READING

**If You Have Time**:

1. Papers:
   - "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks"
   - "FAISS: A Library for Efficient Similarity Search"
   - "Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks"

2. Blogs:
   - LlamaIndex documentation (RAG framework)
   - Pinecone.io blog (vector DB concepts)
   - OpenAI docs (LLM capabilities)

3. Code:
   - LlamaIndex repository (production RAG patterns)
   - FAISS examples (vector search optimization)
   - Your own project (understand every line!)

---

## 🚀 FINAL CHECKLIST

### Before Interview Submission

- [ ] Read all 4 guide files completely
- [ ] Code each example in CODING_INTERVIEW_PRACTICE
- [ ] Do mock interview (60 min)
- [ ] Create 1-page cheat sheet
- [ ] Understand your project's every line
- [ ] Know 3 ways to optimize your system
- [ ] Prepare 1 personal project story
- [ ] Practice 2-minute RAG explanation
- [ ] Know your FAISS vs Pinecone trade-offs
- [ ] Review common pitfalls (Part 6)

### Interview Day

- [ ] 8+ hours sleep
- [ ] Breakfast + hydration
- [ ] Test tech setup
- [ ] Calm down - you're ready!
- [ ] Listen carefully
- [ ] Think out loud
- [ ] Ask questions
- [ ] Explain trade-offs
- [ ] Show your reasoning

---

## 🎉 YOU GOT THIS!

You've built a real RAG system, understand the concepts deeply, 
and have comprehensive study materials. 

**Most important during interview**: 
Be yourself, show your thinking process, and demonstrate genuine 
understanding. Interviewers value *how* you think over getting 
every answer right.

Good luck! 🚀

---

**Questions?** Review INTERVIEW_PREP Part 4 for Q&As, or practice 
CODING_INTERVIEW_PRACTICE problems until concepts click.
