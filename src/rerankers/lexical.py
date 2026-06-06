from __future__ import annotations

from dataclasses import dataclass
import time

from src.models import SearchResult
from src.retrievers.bm25 import tokenize_technical_text


@dataclass(frozen=True)
class RerankTiming:
    retrieval_seconds: float
    rerank_seconds: float


class LexicalReranker:
    type = "lexical"

    def rerank(self, query: str, candidates: list[SearchResult], top_k: int = 5) -> list[SearchResult]:
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        query_tokens = set(tokenize_technical_text(query))
        scored: list[tuple[float, int, SearchResult]] = []
        for index, result in enumerate(candidates):
            rerank_score = self.score(query_tokens, result)
            scored.append((rerank_score, -index, result))
        ranked = sorted(scored, key=lambda item: (item[0], item[1]), reverse=True)
        return [
            SearchResult(chunk=result.chunk, score=result.score + rerank_score)
            for rerank_score, _, result in ranked[:top_k]
        ]

    def score(self, query_tokens: set[str], result: SearchResult) -> float:
        if not query_tokens:
            return 0.0
        document_tokens = set(tokenize_technical_text(result.chunk.text))
        overlap = query_tokens.intersection(document_tokens)
        coverage = len(overlap) / len(query_tokens)
        exact_bonus = sum(1.0 for token in overlap if any(char.isascii() and char.isalnum() for char in token))
        return coverage + exact_bonus


class RerankedRetriever:
    def __init__(self, base_retriever, reranker: LexicalReranker, *, candidate_k: int = 20) -> None:
        if candidate_k <= 0:
            raise ValueError("candidate_k must be positive")
        self.base_retriever = base_retriever
        self.reranker = reranker
        self.candidate_k = candidate_k

    def search(self, query: str, top_k: int = 5) -> list[SearchResult]:
        results, _ = self.search_with_timing(query, top_k=top_k)
        return results

    def search_with_timing(self, query: str, top_k: int = 5) -> tuple[list[SearchResult], RerankTiming]:
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        retrieval_started = time.perf_counter()
        candidates = self.base_retriever.search(query, top_k=max(top_k, self.candidate_k))
        retrieval_seconds = time.perf_counter() - retrieval_started

        rerank_started = time.perf_counter()
        results = self.reranker.rerank(query, candidates, top_k=top_k)
        rerank_seconds = time.perf_counter() - rerank_started
        return results, RerankTiming(retrieval_seconds=retrieval_seconds, rerank_seconds=rerank_seconds)
