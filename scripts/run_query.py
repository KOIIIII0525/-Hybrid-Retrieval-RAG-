from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
import sys
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.embeddings.factory import build_embedding
from src.config import load_config
from src.generators.context_answerer import build_grounded_answer
from src.retrievers.factory import load_retriever, retriever_backend


def main() -> None:
    parser = argparse.ArgumentParser(description="Query a local dense retrieval index.")
    parser.add_argument("--config", default="configs/default.yaml", help="Path to config YAML.")
    parser.add_argument("--question", required=True, help="Question to search for.")
    parser.add_argument("--top_k", type=int, default=None, help="Override top-k result count.")
    args = parser.parse_args()

    config = load_config(args.config)
    embedding = build_embedding(config)
    retriever = load_retriever(config, embedding)
    results = retriever.search(args.question, top_k=args.top_k or int(config.get("top_k", 5)))
    answerer_config = config.get("answerer", {})
    grounded_answer = build_grounded_answer(
        args.question,
        results,
        max_evidence_chunks=int(answerer_config.get("max_evidence_chunks", 3)),
        min_overlap=int(answerer_config.get("min_overlap", 2)),
    )

    print(
        json.dumps(
            {
                "question": args.question,
                "embedding_provider": config.get("embedding", {}).get("provider", "hash"),
                "retriever_backend": retriever_backend(config),
                "answer": grounded_answer.answer,
                "refused": grounded_answer.refused,
                "citations": grounded_answer.citations,
                "evidence_count": grounded_answer.evidence_count,
                "results": [
                    {
                        "rank": index + 1,
                        "score": result.score,
                        "text": result.chunk.text,
                        "chunk_id": result.chunk.metadata["chunk_id"],
                        "source_path": result.chunk.metadata["source_path"],
                        "source_origin": result.chunk.metadata["source_origin"],
                        "start_line": result.chunk.metadata.get("start_line"),
                        "end_line": result.chunk.metadata.get("end_line"),
                    }
                    for index, result in enumerate(results)
                ],
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, ValueError, FileNotFoundError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2)
