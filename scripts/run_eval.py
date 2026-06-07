from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.embeddings.factory import build_embedding
from src.evaluation.rag_eval import (
    DEFAULT_EVAL_GROUPS,
    evaluate_answer_records,
    load_eval_questions,
    write_failure_report,
    write_jsonl,
)
from src.loaders.file_loader import load_documents
from src.retrievers.bm25 import BM25Retriever
from src.retrievers.factory import build_retriever_from_chunks
from src.retrievers.hybrid import HybridRetriever
from src.rerankers.factory import build_reranker
from src.rerankers.lexical import RerankedRetriever
from src.splitters.text_splitter import split_documents


def main() -> None:
    parser = argparse.ArgumentParser(description="Run answer-level RAG evaluation and failure analysis.")
    parser.add_argument("--config", default="configs/default.yaml", help="Path to config YAML.")
    parser.add_argument("--eval", default="data/eval_questions.jsonl", help="Path to eval JSONL.")
    parser.add_argument("--output", default="results/rag_answer_compare.jsonl", help="Output JSONL path.")
    parser.add_argument(
        "--failure_report",
        default="docs/failure_analysis.md",
        help="Output Markdown failure analysis path.",
    )
    parser.add_argument("--top_k", type=int, default=None, help="Override top-k result count.")
    parser.add_argument(
        "--groups",
        default=",".join(DEFAULT_EVAL_GROUPS),
        help="Comma-separated eval groups. Default: llm_only,bm25,dense,hybrid,hybrid_rerank.",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    top_k = args.top_k or int(config.get("top_k", 5))
    groups = [group.strip() for group in args.groups.split(",") if group.strip()]
    questions = load_eval_questions(args.eval)
    retrievers = build_retrievers(config, top_k=top_k)
    answerer_config = config.get("answerer", {})
    records = evaluate_answer_records(
        questions,
        retrievers,
        groups=groups,
        top_k=top_k,
        knowledge_base_dir=config.get("knowledge_base_dir", "knowledge_base"),
        max_evidence_chunks=int(answerer_config.get("max_evidence_chunks", 3)),
        min_overlap=int(answerer_config.get("min_overlap", 2)),
    )

    write_jsonl(args.output, records)
    write_failure_report(args.failure_report, records)
    print(
        json.dumps(
            {
                "output": args.output,
                "failure_report": args.failure_report,
                "question_count": len(questions),
                "record_count": len(records),
                "top_k": top_k,
                "groups": groups,
            },
            ensure_ascii=False,
        )
    )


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


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, ValueError, FileNotFoundError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2)
