from __future__ import annotations

from src.models import Chunk
from src.retrievers.dense import DenseRetriever
from src.retrievers.faiss_dense import FaissDenseRetriever


def retriever_backend(config: dict) -> str:
    return config.get("retriever", {}).get("backend", "numpy")


def build_retriever_from_chunks(chunks: list[Chunk], embedding_model, config: dict):
    backend = retriever_backend(config)
    if backend == "numpy":
        return DenseRetriever.from_chunks(chunks, embedding_model)
    if backend == "faiss":
        return FaissDenseRetriever.from_chunks(chunks, embedding_model)
    raise ValueError(f"Unsupported retriever backend: {backend}")


def load_retriever(config: dict, embedding_model):
    backend = retriever_backend(config)
    index_path = config["index_path"]
    if backend == "numpy":
        return DenseRetriever.load(index_path, embedding_model)
    if backend == "faiss":
        return FaissDenseRetriever.load(index_path, embedding_model)
    raise ValueError(f"Unsupported retriever backend: {backend}")

