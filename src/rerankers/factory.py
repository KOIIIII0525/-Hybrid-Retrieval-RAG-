from __future__ import annotations

from src.rerankers.lexical import LexicalReranker


def build_reranker(config: dict):
    provider = config.get("reranker", {}).get("provider", "lexical")
    if provider == "lexical":
        return LexicalReranker()
    raise ValueError(f"Unsupported reranker provider: {provider}")
