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

## High-level architecture

1. Upload files to /ingest
2. Extract text and split into chunks
3. Embed each chunk
4. Store vectors and metadata in FAISS or Pinecone
5. Receive a question on /chat
6. Retrieve top-k relevant chunks
7. Generate grounded answer using configured LLM provider

## Tech stack

- Backend: FastAPI, Uvicorn
- NLP and retrieval: sentence-transformers, FAISS, Pinecone
- LLM providers: OpenAI, Gemini, Ollama
- Document parsing: pypdf, python-docx
- Frontend: HTML, CSS, JavaScript

## Local setup

1. Create virtual environment
   python -m venv .venv

2. Activate environment on Windows
   .venv\Scripts\activate

3. Install dependencies
   pip install -r requirements.txt

4. Create environment file
   copy .env.example .env

5. Run app
   python run.py

6. Open
   http://localhost:8000

## Environment configuration

Common settings:

- LLM_PROVIDER=openai or gemini or ollama
- VECTOR_DB=faiss or pinecone

OpenAI:

- OPENAI_API_KEY
- OPENAI_MODEL
- OPENAI_BASE_URL

Gemini:

- GEMINI_API_KEY
- GEMINI_MODEL
- GEMINI_BASE_URL

Ollama local:

- OLLAMA_BASE_URL=http://localhost:11434
- OLLAMA_MODEL=llama3.1:8b

Ollama cloud API:

- OLLAMA_BASE_URL=https://ollama.com
- OLLAMA_MODEL=gpt-oss:120b
- OLLAMA_API_KEY

Pinecone:

- PINECONE_API_KEY
- PINECONE_INDEX
- PINECONE_CLOUD
- PINECONE_REGION

## API endpoints

GET /health

- Returns service status and active vector database

POST /ingest

- Multipart form key: files
- Indexes uploaded documents

POST /chat

- Body example:
  {
    "query": "What skills are present?",
    "top_k": 4
  }
- Returns answer and cited source chunks

## Deployment

### Docker

Build image:

docker build -t documind-rag:latest .

Run container:

docker run --env-file .env -p 8000:8000 documind-rag:latest

### Render or Railway

1. Push repository to GitHub
2. Create new service from repository
3. Use Docker runtime
4. Add environment variables from .env
5. Deploy and verify /health

### Production recommendation

- Prefer Pinecone over FAISS to avoid ephemeral container disk loss
- Store provider keys in platform secret manager
- Set conservative top_k and chunk sizes to control latency and token cost

## Project structure

- app/main.py: API routes and orchestration
- app/loaders.py: PDF and document ingestion
- app/chunking.py: chunk strategy
- app/embeddings.py: embedding model wrapper
- app/vector_store.py: FAISS and Pinecone adapters
- app/llm.py: dynamic provider router for OpenAI, Gemini, Ollama
- ui/index.html: web interface

## Resume-friendly summary

- Built an AI Knowledge Assistant using a full RAG pipeline with document ingestion, embedding generation, vector indexing, and context-grounded response generation.
- Implemented a provider-agnostic LLM layer that switches between OpenAI, Gemini, and Ollama via configuration only.
- Designed retrieval quality controls with chunk deduplication and source-aware response citations.
