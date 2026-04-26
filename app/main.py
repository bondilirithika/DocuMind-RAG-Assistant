from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.chunking import chunk_text
from app.config import settings
from app.embeddings import Embedder
from app.llm import LLMClient
from app.loaders import SUPPORTED_EXTENSIONS, load_document
from app.schemas import ChatRequest, ChatResponse, IngestResponse, SourceChunk
from app.vector_store import get_vector_store

app = FastAPI(title="AI Knowledge Assistant", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

static_dir = Path("ui")
static_dir.mkdir(parents=True, exist_ok=True)
app.mount("/ui", StaticFiles(directory=static_dir), name="ui")

raw_dir = Path(settings.raw_docs_dir)
raw_dir.mkdir(parents=True, exist_ok=True)

embedder = Embedder()
vector_store = get_vector_store()


def _dedupe_results(results: list[dict], limit: int) -> list[dict]:
    seen: set[tuple[str, int, str]] = set()
    unique: list[dict] = []

    for item in results:
        key = (
            str(item.get("source", "")),
            int(item.get("chunk_id", -1)),
            str(item.get("text", "")),
        )
        if key in seen:
            continue
        seen.add(key)
        unique.append(item)
        if len(unique) >= limit:
            break

    return unique


@app.get("/")
def home() -> FileResponse:
    index_file = static_dir / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="UI not found.")
    return FileResponse(index_file)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "vector_db": settings.vector_db}


@app.post("/ingest", response_model=IngestResponse)
async def ingest(files: Annotated[list[UploadFile], File(...)]) -> IngestResponse:
    metadata_batch: list[dict] = []
    text_batch: list[str] = []
    files_processed = 0

    for upload in files:
        if not upload.filename:
            continue

        suffix = Path(upload.filename).suffix.lower()
        if suffix not in SUPPORTED_EXTENSIONS:
            continue

        target = raw_dir / upload.filename
        content = await upload.read()
        target.write_bytes(content)

        full_text = load_document(target)
        chunks = chunk_text(full_text)
        if not chunks:
            continue

        files_processed += 1
        for chunk in chunks:
            text_batch.append(chunk.text)
            metadata_batch.append(
                {
                    "source": upload.filename,
                    "chunk_id": chunk.chunk_id,
                    "text": chunk.text,
                }
            )

    if not text_batch:
        return IngestResponse(files_processed=0, chunks_indexed=0, vector_db=settings.vector_db)

    embeddings = embedder.encode(text_batch)
    vector_store.upsert(embeddings, metadata_batch)

    return IngestResponse(
        files_processed=files_processed,
        chunks_indexed=len(text_batch),
        vector_db=settings.vector_db,
    )


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    query_vec = embedder.encode([request.query])[0]
    results = vector_store.search(query_vec, top_k=max(request.top_k * 4, request.top_k))
    results = _dedupe_results(results, request.top_k)

    if not results:
        return ChatResponse(answer="No indexed context found. Ingest documents first.", sources=[])

    context = [item.get("text", "") for item in results]
    try:
        llm = LLMClient()
        answer = llm.answer(request.query, context)
    except Exception as exc:
        # Fall back to retrieval-only output when the LLM call is unavailable.
        preview = "\n\n".join(context[:2])
        err_text = str(exc)
        if "insufficient_quota" in err_text or "Error code: 429" in err_text:
            reason = "OpenAI quota exceeded. Check billing/usage limits and retry."
        else:
            reason = err_text
        answer = (
            "LLM response is unavailable right now, so this is retrieval-only output. "
            f"Reason: {reason}.\n\n"
            f"Top retrieved context:\n{preview}"
        )

    sources = [
        SourceChunk(
            source=item.get("source", "unknown"),
            chunk_id=int(item.get("chunk_id", -1)),
            score=float(item.get("score", 0.0)),
            text=item.get("text", ""),
        )
        for item in results
    ]

    return ChatResponse(answer=answer, sources=sources)
