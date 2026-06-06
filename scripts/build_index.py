from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
import sys
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.embeddings.factory import build_embedding
from src.config import load_config
from src.loaders.file_loader import load_documents
from src.retrievers.factory import build_retriever_from_chunks, retriever_backend
from src.splitters.text_splitter import split_documents


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a local dense retrieval index.")
    parser.add_argument("--config", default="configs/default.yaml", help="Path to config YAML.")
    args = parser.parse_args()

    config = load_config(args.config)
    embedding = build_embedding(config)
    documents = load_documents(config["knowledge_base_dir"])
    chunks = split_documents(
        documents,
        chunk_size_chars=int(config.get("chunk_size_chars", 800)),
        overlap_chars=int(config.get("chunk_overlap_chars", 120)),
    )
    retriever = build_retriever_from_chunks(chunks, embedding, config)
    retriever.save(config["index_path"])

    print(
        json.dumps(
            {
                "document_count": len(documents),
                "chunk_count": len(chunks),
                "index_path": config["index_path"],
                "embedding_provider": config.get("embedding", {}).get("provider", "hash"),
                "retriever_backend": retriever_backend(config),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2)
