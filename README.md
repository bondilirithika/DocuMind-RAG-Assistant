---
title: DocuMind RAG Assistant
emoji: 💻
colorFrom: pink
colorTo: red
sdk: docker
pinned: false
---

# DocuMind RAG Assistant

DocuMind RAG Assistant is an end-to-end AI knowledge assistant that ingests documents, creates embeddings, performs vector retrieval, and generates context-aware answers from your content.

## Why this project

- Built a RAG-based knowledge assistant using embeddings and vector search
- Designed retrieval pipeline for context-aware LLM responses
- Implemented chunking, indexing, and semantic search
- Exposed APIs via FastAPI
- Optimized latency and token usage

## Core features

- Document ingestion for PDF, DOCX, TXT, and MD
- Semantic chunking with overlap
- Embeddings using sentence-transformers
- Vector database support:
  - FAISS for local fast development
  - Pinecone for managed production retrieval
- Config-driven LLM provider switch:
  - OpenAI
  - Gemini
  - Ollama local or Ollama cloud API
- FastAPI backend plus browser UI

## Deployment (Hugging Face Spaces)

1. Push repository to Space remote.
2. Set Space secrets: `LLM_PROVIDER`, `OLLAMA_BASE_URL`, `OLLAMA_MODEL`, `OLLAMA_API_KEY`, `VECTOR_DB`.
3. Open `/health` after build completes.
