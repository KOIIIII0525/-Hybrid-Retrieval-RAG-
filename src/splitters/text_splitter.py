from __future__ import annotations

from src.models import Chunk, Document


def split_documents(
    documents: list[Document],
    chunk_size_chars: int = 800,
    overlap_chars: int = 120,
) -> list[Chunk]:
    if chunk_size_chars <= 0:
        raise ValueError("chunk_size_chars must be positive")
    if overlap_chars < 0:
        raise ValueError("overlap_chars cannot be negative")
    if overlap_chars >= chunk_size_chars:
        raise ValueError("overlap_chars must be smaller than chunk_size_chars")

    chunks: list[Chunk] = []
    for document in documents:
        chunks.extend(_split_one(document, chunk_size_chars, overlap_chars))
    return chunks


def _split_one(document: Document, chunk_size_chars: int, overlap_chars: int) -> list[Chunk]:
    text = document.text
    if len(text) <= chunk_size_chars:
        return [_make_chunk(document, text, 0, 0)]

    chunks: list[Chunk] = []
    start = 0
    index = 0
    while start < len(text):
        end = min(start + chunk_size_chars, len(text))
        chunk_text = text[start:end]
        chunks.append(_make_chunk(document, chunk_text, index, start))
        if end == len(text):
            break
        start = end - overlap_chars
        index += 1
    return chunks


def _make_chunk(document: Document, text: str, chunk_index: int, char_start: int) -> Chunk:
    metadata = dict(document.metadata)
    source_path = metadata["source_path"]
    metadata["chunk_index"] = chunk_index
    metadata["chunk_id"] = f"{source_path}::chunk_{chunk_index:04d}"
    start_line, end_line = _line_span(document.text, char_start, char_start + len(text))
    metadata["start_line"] = start_line
    metadata["end_line"] = end_line
    return Chunk(text=text.strip(), metadata=metadata)


def _line_span(full_text: str, char_start: int, char_end: int) -> tuple[int, int]:
    prefix = full_text[:char_start]
    body = full_text[char_start:char_end]
    start_line = prefix.count("\n") + 1
    end_line = start_line + max(body.count("\n"), 0)
    return start_line, max(start_line, end_line)

