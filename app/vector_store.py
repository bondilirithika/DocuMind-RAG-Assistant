from __future__ import annotations

import hashlib
import json
from pathlib import Path

import faiss
import numpy as np
from pinecone import Pinecone, ServerlessSpec

from app.config import settings


class VectorStore:
    def upsert(self, embeddings: list[list[float]], metadata: list[dict]) -> None:
        raise NotImplementedError

    def search(self, query_vector: list[float], top_k: int = 4) -> list[dict]:
        raise NotImplementedError


def _fingerprint(meta: dict) -> str:
    source = str(meta.get("source", ""))
    chunk_id = str(meta.get("chunk_id", ""))
    text = str(meta.get("text", ""))
    raw = f"{source}|{chunk_id}|{text}".encode("utf-8")
    return hashlib.sha1(raw).hexdigest()


class FaissStore(VectorStore):
    def __init__(self, index_dir: str) -> None:
        self.index_path = Path(index_dir)
        self.index_path.mkdir(parents=True, exist_ok=True)
        self.faiss_file = self.index_path / "index.faiss"
        self.meta_file = self.index_path / "metadata.json"

        self.metadata: list[dict] = []
        self.index: faiss.IndexFlatIP | None = None

        self._load()

    def _load(self) -> None:
        if self.faiss_file.exists() and self.meta_file.exists():
            self.index = faiss.read_index(str(self.faiss_file))
            self.metadata = json.loads(self.meta_file.read_text(encoding="utf-8"))

    def _save(self) -> None:
        if self.index is not None:
            faiss.write_index(self.index, str(self.faiss_file))
        self.meta_file.write_text(json.dumps(self.metadata, ensure_ascii=True, indent=2), encoding="utf-8")

    def upsert(self, embeddings: list[list[float]], metadata: list[dict]) -> None:
        if not embeddings:
            return

        existing = {_fingerprint(item) for item in self.metadata}
        filtered_vectors: list[list[float]] = []
        filtered_meta: list[dict] = []

        for vec, meta in zip(embeddings, metadata):
            fp = _fingerprint(meta)
            if fp in existing:
                continue
            existing.add(fp)
            filtered_vectors.append(vec)
            filtered_meta.append(meta)

        if not filtered_vectors:
            return

        vectors = np.array(filtered_vectors, dtype="float32")
        if self.index is None:
            self.index = faiss.IndexFlatIP(vectors.shape[1])

        self.index.add(vectors)
        self.metadata.extend(filtered_meta)
        self._save()

    def search(self, query_vector: list[float], top_k: int = 4) -> list[dict]:
        if self.index is None or self.index.ntotal == 0:
            return []

        q = np.array([query_vector], dtype="float32")
        scores, indices = self.index.search(q, top_k)

        results: list[dict] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.metadata):
                continue
            item = dict(self.metadata[idx])
            item["score"] = float(score)
            results.append(item)
        return results


class PineconeStore(VectorStore):
    def __init__(self) -> None:
        if not settings.pinecone_api_key or not settings.pinecone_index:
            raise ValueError("Pinecone configuration is missing. Set PINECONE_API_KEY and PINECONE_INDEX.")

        self.pc = Pinecone(api_key=settings.pinecone_api_key)
        self.index_name = settings.pinecone_index

        index_names = list(self.pc.list_indexes().names())
        if self.index_name not in index_names:
            self.pc.create_index(
                name=self.index_name,
                dimension=384,
                metric="cosine",
                spec=ServerlessSpec(cloud=settings.pinecone_cloud, region=settings.pinecone_region),
            )

        self.index = self.pc.Index(self.index_name)

    def upsert(self, embeddings: list[list[float]], metadata: list[dict]) -> None:
        if not embeddings:
            return

        vectors = []
        for vec, meta in zip(embeddings, metadata):
            vectors.append({"id": f"doc-{_fingerprint(meta)}", "values": vec, "metadata": meta})

        self.index.upsert(vectors=vectors)

    def search(self, query_vector: list[float], top_k: int = 4) -> list[dict]:
        result = self.index.query(vector=query_vector, top_k=top_k, include_metadata=True)
        output: list[dict] = []
        for match in result.get("matches", []):
            data = dict(match.get("metadata", {}))
            data["score"] = float(match.get("score", 0.0))
            output.append(data)
        return output


def get_vector_store() -> VectorStore:
    if settings.vector_db.lower() == "pinecone":
        return PineconeStore()
    return FaissStore(settings.faiss_index_dir)
