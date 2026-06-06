from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.models import Chunk, SearchResult


class DenseRetriever:
    def __init__(self, chunks: list[Chunk], vectors: np.ndarray, embedding_model) -> None:
        self.chunks = chunks
        self.vectors = vectors.astype(np.float32)
        self.embedding_model = embedding_model

    @classmethod
    def from_chunks(cls, chunks: list[Chunk], embedding_model) -> "DenseRetriever":
        vectors = np.array(embedding_model.encode_texts([chunk.text for chunk in chunks]), dtype=np.float32)
        return cls(chunks=chunks, vectors=vectors, embedding_model=embedding_model)

    def search(self, query: str, top_k: int = 5) -> list[SearchResult]:
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        if len(self.chunks) == 0:
            return []

        query_vector = np.array(self.embedding_model.encode_text(query), dtype=np.float32)
        scores = self.vectors @ query_vector
        ranked = np.argsort(scores)[::-1][:top_k]
        return [SearchResult(chunk=self.chunks[int(index)], score=float(scores[int(index)])) for index in ranked]

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "embedding": {
                "type": getattr(self.embedding_model, "type", self.embedding_model.__class__.__name__),
                "dim": getattr(self.embedding_model, "dim", None),
            },
            "chunks": [{"text": chunk.text, "metadata": chunk.metadata} for chunk in self.chunks],
            "vectors": self.vectors.tolist(),
        }
        target.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path, embedding_model) -> "DenseRetriever":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        chunks = [Chunk(text=item["text"], metadata=item["metadata"]) for item in payload["chunks"]]
        vectors = np.array(payload["vectors"], dtype=np.float32)
        return cls(chunks=chunks, vectors=vectors, embedding_model=embedding_model)

