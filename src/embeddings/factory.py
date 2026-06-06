from __future__ import annotations

from src.embeddings.bge_embedding import BgeEmbedding
from src.embeddings.hash_embedding import HashEmbedding


def build_embedding(config: dict):
    embedding_config = config.get("embedding", {})
    provider = embedding_config.get("provider", "hash")

    if provider == "hash":
        return HashEmbedding(dim=int(embedding_config.get("dim", 384)))
    if provider == "bge":
        return BgeEmbedding(
            model_name=embedding_config.get("model_name", "BAAI/bge-small-zh-v1.5"),
            device=embedding_config.get("device"),
            normalize_embeddings=bool(embedding_config.get("normalize_embeddings", True)),
        )
    raise ValueError(f"Unsupported embedding provider: {provider}")

