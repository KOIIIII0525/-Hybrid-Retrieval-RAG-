from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.config import load_config
from src.embeddings.factory import build_embedding
from src.generators.context_answerer import build_grounded_answer
from src.loaders.file_loader import load_documents
from src.models import Chunk
from src.rerankers.factory import build_reranker
from src.rerankers.lexical import RerankedRetriever
from src.retrievers.bm25 import BM25Retriever
from src.retrievers.factory import build_retriever_from_chunks
from src.retrievers.hybrid import HybridRetriever
from src.splitters.text_splitter import split_documents


@dataclass(frozen=True)
class DemoContext:
    config: dict[str, Any]
    chunks: list[Chunk]
    retrievers: dict[str, Any]


@dataclass(frozen=True)
class DemoQueryResponse:
    question: str
    retriever: str
    answer: str
    refused: bool
    citations: list[str]
    evidence_count: int
    results: list[dict[str, Any]]


def load_demo_context(config_path: str | Path = "configs/default.yaml") -> DemoContext:
    config = load_config(config_path)
    documents = load_documents(config["knowledge_base_dir"])
    chunks = split_documents(
        documents,
        chunk_size_chars=int(config.get("chunk_size_chars", 800)),
        overlap_chars=int(config.get("chunk_overlap_chars", 120)),
    )
    embedding = build_embedding(config)
    dense = build_retriever_from_chunks(chunks, embedding, config)
    bm25 = BM25Retriever.from_chunks(chunks)
    hybrid_config = config.get("hybrid", {})
    hybrid = HybridRetriever(
        dense_retriever=dense,
        bm25_retriever=bm25,
        rrf_k=int(hybrid_config.get("rrf_k", 60)),
        candidate_k=int(hybrid_config.get("candidate_k", max(20, int(config.get("top_k", 5))))),
    )
    reranker_config = config.get("reranker", {})
    hybrid_rerank = RerankedRetriever(
        base_retriever=hybrid,
        reranker=build_reranker(config),
        candidate_k=int(reranker_config.get("candidate_k", max(20, int(config.get("top_k", 5))))),
    )
    return DemoContext(
        config=config,
        chunks=chunks,
        retrievers={
            "bm25": bm25,
            "dense": dense,
            "hybrid": hybrid,
            "hybrid_rerank": hybrid_rerank,
        },
    )


def available_retrievers(context: DemoContext) -> list[str]:
    return list(context.retrievers.keys())


def run_demo_query(
    context: DemoContext,
    question: str,
    *,
    retriever_name: str = "hybrid",
    top_k: int | None = None,
) -> DemoQueryResponse:
    normalized_question = question.strip()
    if not normalized_question:
        raise ValueError("Question must not be empty")
    if retriever_name not in context.retrievers:
        raise ValueError(f"Unsupported demo retriever: {retriever_name}")

    effective_top_k = top_k or int(context.config.get("top_k", 5))
    retriever = context.retrievers[retriever_name]
    results = retriever.search(normalized_question, top_k=effective_top_k)
    answerer_config = context.config.get("answerer", {})
    grounded_answer = build_grounded_answer(
        normalized_question,
        results,
        max_evidence_chunks=int(answerer_config.get("max_evidence_chunks", 3)),
        min_overlap=int(answerer_config.get("min_overlap", 2)),
    )
    return DemoQueryResponse(
        question=normalized_question,
        retriever=retriever_name,
        answer=grounded_answer.answer,
        refused=grounded_answer.refused,
        citations=grounded_answer.citations,
        evidence_count=grounded_answer.evidence_count,
        results=[_result_to_dict(index, result) for index, result in enumerate(results, start=1)],
    )


def _result_to_dict(index: int, result) -> dict[str, Any]:
    metadata = result.chunk.metadata
    return {
        "rank": index,
        "score": float(result.score),
        "text": result.chunk.text,
        "chunk_id": metadata.get("chunk_id", ""),
        "source_path": metadata.get("source_path", ""),
        "source_origin": metadata.get("source_origin", ""),
        "start_line": metadata.get("start_line"),
        "end_line": metadata.get("end_line"),
    }
