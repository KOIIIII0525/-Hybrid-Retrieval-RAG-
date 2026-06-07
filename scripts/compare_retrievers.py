from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
import time
from typing import Iterable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.embeddings.factory import build_embedding
from src.loaders.file_loader import load_documents
from src.models import SearchResult
from src.retrievers.bm25 import BM25Retriever
from src.retrievers.factory import build_retriever_from_chunks
from src.retrievers.hybrid import HybridRetriever
from src.rerankers.factory import build_reranker
from src.rerankers.lexical import RerankedRetriever
from src.splitters.text_splitter import split_documents


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare BM25-only, Dense and RRF Hybrid retrieval.")
    parser.add_argument("--config", default="configs/default.yaml", help="Path to config YAML.")
    parser.add_argument("--eval", default="data/eval_questions.jsonl", help="Path to eval JSONL.")
    parser.add_argument("--output", default="results/retrieval_compare.csv", help="Output CSV path.")
    parser.add_argument("--top_k", type=int, default=None, help="Override top-k result count.")
    args = parser.parse_args()

    config = load_config(args.config)
    top_k = args.top_k or int(config.get("top_k", 5))
    questions = load_eval_questions(args.eval)
    retrievers = build_retrievers(config, top_k=top_k)

    rows = [
        evaluate_retriever("bm25", retrievers["bm25"], questions, top_k),
        evaluate_retriever("dense", retrievers["dense"], questions, top_k),
        evaluate_retriever("hybrid", retrievers["hybrid"], questions, top_k),
        evaluate_retriever("hybrid_rerank", retrievers["hybrid_rerank"], questions, top_k),
    ]
    write_metrics_csv(args.output, rows)

    print(json.dumps({"output": args.output, "question_count": len(questions), "top_k": top_k}, ensure_ascii=False))


def build_retrievers(config: dict, *, top_k: int = 5) -> dict[str, object]:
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
        candidate_k=int(hybrid_config.get("candidate_k", max(20, top_k))),
    )
    reranker_config = config.get("reranker", {})
    hybrid_rerank = RerankedRetriever(
        base_retriever=hybrid,
        reranker=build_reranker(config),
        candidate_k=int(reranker_config.get("candidate_k", max(20, top_k))),
    )
    return {
        "bm25": bm25,
        "dense": dense,
        "hybrid": hybrid,
        "hybrid_rerank": hybrid_rerank,
    }


def load_eval_questions(path: str | Path) -> list[dict]:
    questions: list[dict] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            questions.append(json.loads(line))
    return questions


def evaluate_retriever(name: str, retriever, questions: list[dict], top_k: int) -> dict[str, str]:
    evaluated = [question for question in questions if question.get("gold_sources")]
    if not evaluated:
        return _metrics_row(name, len(questions), top_k, 0.0, 0.0, 0.0, 0.0)

    top_k_hits = 0
    total_gold_sources = 0
    total_hit_sources = 0
    total_retrieved = 0
    total_relevant_retrieved = 0
    total_end_to_end_seconds = 0.0
    total_retrieval_seconds = 0.0
    total_rerank_seconds = 0.0

    for question in evaluated:
        gold_sources = {_normalize_source(source) for source in question.get("gold_sources", [])}
        results, retrieval_seconds, rerank_seconds, end_to_end_seconds = _timed_search(
            retriever, question["question"], top_k
        )
        retrieved_sources = [_normalize_source(result.chunk.metadata.get("source_path", "")) for result in results]
        hit_sources = {source for source in retrieved_sources if source in gold_sources}
        relevant_count = sum(1 for source in retrieved_sources if source in gold_sources)

        top_k_hits += 1 if hit_sources else 0
        total_gold_sources += len(gold_sources)
        total_hit_sources += len(hit_sources)
        total_retrieved += len(results)
        total_relevant_retrieved += relevant_count
        total_end_to_end_seconds += end_to_end_seconds
        total_retrieval_seconds += retrieval_seconds
        total_rerank_seconds += rerank_seconds

    question_count = len(evaluated)
    return _metrics_row(
        name,
        question_count,
        top_k,
        top_k_hits / question_count,
        total_hit_sources / total_gold_sources if total_gold_sources else 0.0,
        total_relevant_retrieved / total_retrieved if total_retrieved else 0.0,
        total_hit_sources / total_gold_sources if total_gold_sources else 0.0,
        total_end_to_end_seconds / question_count,
        total_retrieval_seconds / question_count,
        total_rerank_seconds / question_count,
        question_count / total_end_to_end_seconds if total_end_to_end_seconds > 0 else 0.0,
    )


def write_metrics_csv(path: str | Path, rows: Iterable[dict[str, str]]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "retriever",
        "question_count",
        "top_k",
        "top_k_hit_rate",
        "source_hit_rate",
        "context_precision",
        "context_recall",
        "end_to_end_ms_per_query",
        "retrieval_ms_per_query",
        "rerank_ms_per_query",
        "throughput_qps",
    ]
    with target.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _metrics_row(
    retriever: str,
    question_count: int,
    top_k: int,
    top_k_hit_rate: float,
    source_hit_rate: float,
    context_precision: float,
    context_recall: float,
    end_to_end_seconds_per_query: float = 0.0,
    retrieval_seconds_per_query: float = 0.0,
    rerank_seconds_per_query: float = 0.0,
    throughput_qps: float = 0.0,
) -> dict[str, str]:
    return {
        "retriever": retriever,
        "question_count": str(question_count),
        "top_k": str(top_k),
        "top_k_hit_rate": _format_metric(top_k_hit_rate),
        "source_hit_rate": _format_metric(source_hit_rate),
        "context_precision": _format_metric(context_precision),
        "context_recall": _format_metric(context_recall),
        "end_to_end_ms_per_query": _format_metric(end_to_end_seconds_per_query * 1000),
        "retrieval_ms_per_query": _format_metric(retrieval_seconds_per_query * 1000),
        "rerank_ms_per_query": _format_metric(rerank_seconds_per_query * 1000),
        "throughput_qps": _format_metric(throughput_qps),
    }


def _format_metric(value: float) -> str:
    return f"{value:.4f}"


def _normalize_source(source: str) -> str:
    return source.replace("\\", "/")


def _timed_search(retriever, question: str, top_k: int) -> tuple[list[SearchResult], float, float, float]:
    started = time.perf_counter()
    if hasattr(retriever, "search_with_timing"):
        results, timing = retriever.search_with_timing(question, top_k=top_k)
        end_to_end_seconds = time.perf_counter() - started
        return results, timing.retrieval_seconds, timing.rerank_seconds, end_to_end_seconds

    results = retriever.search(question, top_k=top_k)
    end_to_end_seconds = time.perf_counter() - started
    return results, end_to_end_seconds, 0.0, end_to_end_seconds


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, ValueError, FileNotFoundError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2)
