from __future__ import annotations

from src.models import Chunk, SearchResult


class HybridRetriever:
    def __init__(self, dense_retriever, bm25_retriever, *, rrf_k: int = 60, candidate_k: int = 20) -> None:
        self.dense_retriever = dense_retriever
        self.bm25_retriever = bm25_retriever
        self.rrf_k = rrf_k
        self.candidate_k = candidate_k

    def search(self, query: str, top_k: int = 5) -> list[SearchResult]:
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        candidate_k = max(top_k, self.candidate_k)
        dense_results = self.dense_retriever.search(query, top_k=candidate_k)
        bm25_results = self.bm25_retriever.search(query, top_k=candidate_k)
        fused_chunks = reciprocal_rank_fusion(
            [[result.chunk for result in dense_results], [result.chunk for result in bm25_results]],
            k=self.rrf_k,
        )
        scores = rrf_scores(
            [[result.chunk for result in dense_results], [result.chunk for result in bm25_results]],
            k=self.rrf_k,
        )
        return [
            SearchResult(chunk=chunk, score=scores[chunk.metadata["chunk_id"]])
            for chunk in fused_chunks[:top_k]
        ]


def reciprocal_rank_fusion(rankings: list[list[Chunk]], *, k: int = 60) -> list[Chunk]:
    scores = rrf_scores(rankings, k=k)
    chunks_by_id: dict[str, Chunk] = {}
    for ranking in rankings:
        for chunk in ranking:
            chunks_by_id.setdefault(chunk.metadata["chunk_id"], chunk)
    return sorted(chunks_by_id.values(), key=lambda chunk: scores[chunk.metadata["chunk_id"]], reverse=True)


def rrf_scores(rankings: list[list[Chunk]], *, k: int = 60) -> dict[str, float]:
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, chunk in enumerate(ranking, start=1):
            chunk_id = chunk.metadata["chunk_id"]
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank)
    return scores
