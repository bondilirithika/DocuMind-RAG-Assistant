# AI Knowledge Assistant with RAG Pipeline

An end-to-end retrieval-augmented generation project that ingests documents, builds embeddings, indexes vectors, retrieves relevant chunks, and generates grounded responses through an LLM.

## Highlights

- Built a RAG-based knowledge assistant using embeddings and vector search
- Designed retrieval pipeline for context-aware LLM responses
- Implemented chunking, indexing, and semantic search
- Exposed APIs via FastAPI / Spring Boot
- Optimized latency and token usage

## Features

- PDF/Docs ingestion (`.pdf`, `.docx`, `.txt`, `.md`)
- Embeddings with `sentence-transformers`
- Vector DB support:
  - `FAISS` for local and fast retrieval
  - `Pinecone` for managed vector search
- Retrieval + LLM response with configurable provider (`OpenAI`, `Gemini`, or `Ollama`)
- FastAPI backend and lightweight browser UI

## Architecture

1. Upload documents through `/ingest`
2. Extract text and chunk with overlap
3. Generate embeddings for each chunk
4. Store embeddings and metadata in FAISS or Pinecone
5. On `/chat`, embed query, retrieve top-k chunks
6. Provide retrieved context to LLM and return grounded response

## Quick Start

### 1) Install dependencies

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### 2) Configure environment

```bash
copy .env.example .env
```

Set at least:

- `LLM_PROVIDER` (`openai`, `gemini`, or `ollama`)
- `VECTOR_DB=faiss` (default) or `VECTOR_DB=pinecone`

Provider-specific setup:

- `openai`: set `OPENAI_API_KEY` and optional `OPENAI_MODEL`
- `gemini`: set `GEMINI_API_KEY` and optional `GEMINI_MODEL`
- `ollama`: set `OLLAMA_BASE_URL` and `OLLAMA_MODEL` (optional `OLLAMA_API_KEY`)

If using Pinecone, also set:

- `PINECONE_API_KEY`
- `PINECONE_INDEX`

### 3) Run server

```bash
python run.py
```

Open `http://localhost:8000`.

## API

### `POST /ingest`

- Form-data key: `files` (multiple)
- Response: files processed, chunks indexed, selected vector DB

### `POST /chat`

Request body:

```json
{
  "query": "What does the policy say about refunds?",
  "top_k": 4
}
```

Response body:

- `answer`: LLM-generated response grounded in retrieved chunks
- `sources`: source chunks with score and provenance

## Notes on Latency and Token Usage

- Compact chunk size and overlap reduce redundant context
- `top_k` controls retrieval budget and token footprint
- Local FAISS path minimizes network calls for fast iteration
- Prompt keeps context focused to avoid token waste

## Spring Boot Option

This repo ships with FastAPI APIs now. You can mirror the same contract in Spring Boot if your stack requires Java services.

## Deployment

### Recommended production setup

- Use `VECTOR_DB=pinecone` in production (FAISS files on container disk are ephemeral).
- Set provider env vars based on your choice: `openai`, `gemini`, or `ollama`.
- For Ollama Cloud API, use `OLLAMA_BASE_URL=https://ollama.com` and set `OLLAMA_API_KEY`.

### Docker (works for Render, Railway, Fly.io, Azure Web App)

Build image:

```bash
docker build -t rag-assistant:latest .
```

Run locally with env file:

```bash
docker run --env-file .env -p 8000:8000 rag-assistant:latest
```

### Render example

1. Push this repo to GitHub.
2. Create a new Web Service in Render from that repo.
3. Set runtime to Docker.
4. Add environment variables from `.env`.
5. Deploy.

### Railway example

1. Create a new project and connect GitHub repo.
2. Railway auto-detects Dockerfile.
3. Add environment variables from `.env`.
4. Deploy and open generated URL.

### Health check

- Path: `/health`
- Expected response: `{ "status": "ok", "vector_db": "..." }`
