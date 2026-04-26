from dataclasses import dataclass


@dataclass
class TextChunk:
    chunk_id: int
    text: str


def chunk_text(text: str, chunk_size: int = 900, overlap: int = 150) -> list[TextChunk]:
    cleaned = " ".join(text.split())
    if not cleaned:
        return []

    chunks: list[TextChunk] = []
    start = 0
    chunk_id = 0

    while start < len(cleaned):
        end = min(start + chunk_size, len(cleaned))
        segment = cleaned[start:end].strip()
        if segment:
            chunks.append(TextChunk(chunk_id=chunk_id, text=segment))
            chunk_id += 1
        if end == len(cleaned):
            break
        start = max(0, end - overlap)

    return chunks
