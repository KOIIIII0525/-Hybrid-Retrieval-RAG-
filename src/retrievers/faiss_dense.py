from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.models import Chunk, SearchResult


class FaissDenseRetriever:
    def __init__(self, chunks: list[Chunk], index, embedding_model) -> None:
        self.chunks = chunks
        self.index = index
        self.embedding_model = embedding_model

    @classmethod
    def from_chunks(cls, chunks: list[Chunk], embedding_model) -> "FaissDenseRetriever":
        faiss = _require_faiss()
        vectors = np.array(embedding_model.encode_texts([chunk.text for chunk in chunks]), dtype=np.float32)
        if len(vectors.shape) != 2:
            raise ValueError("Embedding model must return a 2D vector array")
        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)
        return cls(chunks=chunks, index=index, embedding_model=embedding_model)

    def search(self, query: str, top_k: int = 5) -> list[SearchResult]:
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        if not self.chunks:
            return []

        query_vector = np.array([self.embedding_model.encode_text(query)], dtype=np.float32)
        scores, indices = self.index.search(query_vector, min(top_k, len(self.chunks)))
        results: list[SearchResult] = []
        for score, index in zip(scores[0], indices[0]):
            if index < 0:
                continue
            results.append(SearchResult(chunk=self.chunks[int(index)], score=float(score)))
        return results

    def save(self, path: str | Path) -> None:
        faiss = _require_faiss()
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(target))
        _chunks_path(target).write_text(
            json.dumps(
                {
                    "embedding": {
                        "type": getattr(self.embedding_model, "type", self.embedding_model.__class__.__name__),
                        "model_name": getattr(self.embedding_model, "model_name", None),
                        "dim": getattr(self.embedding_model, "dim", None),
                    },
                    "chunks": [{"text": chunk.text, "metadata": chunk.metadata} for chunk in self.chunks],
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path, embedding_model) -> "FaissDenseRetriever":
        faiss = _require_faiss()
        target = Path(path)
        payload = json.loads(_chunks_path(target).read_text(encoding="utf-8"))
        chunks = [Chunk(text=item["text"], metadata=item["metadata"]) for item in payload["chunks"]]
        index = faiss.read_index(str(target))
        return cls(chunks=chunks, index=index, embedding_model=embedding_model)


def _chunks_path(index_path: Path) -> Path:
    return index_path.with_suffix(index_path.suffix + ".chunks.json")


def _load_faiss():
    try:
        import faiss
    except ImportError:
        return None
    return faiss


def _require_faiss():
    faiss = _load_faiss()
    if faiss is None:
        raise RuntimeError("FAISS backend requires faiss-cpu. Install it with: python -m pip install faiss-cpu")
    return faiss

