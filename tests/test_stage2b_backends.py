from pathlib import Path

import pytest

from src.embeddings.factory import build_embedding
from src.embeddings.hash_embedding import HashEmbedding
from src.models import Chunk
from src.retrievers.factory import build_retriever_from_chunks


def test_embedding_factory_builds_hash_embedding():
    embedding = build_embedding({"embedding": {"provider": "hash", "dim": 64}})

    assert isinstance(embedding, HashEmbedding)
    assert embedding.dim == 64


def test_embedding_factory_reports_missing_sentence_transformers(monkeypatch):
    from src.embeddings import bge_embedding

    monkeypatch.setattr(bge_embedding, "_load_sentence_transformer_class", lambda: None)

    with pytest.raises(RuntimeError, match="sentence-transformers"):
        build_embedding({"embedding": {"provider": "bge", "model_name": "BAAI/bge-small-zh-v1.5"}})


def test_retriever_factory_builds_numpy_backend():
    chunks = [
        Chunk(text="QLoRA 降低显存", metadata={"chunk_id": "a", "source_path": "a.md", "source_origin": "self_notes"})
    ]
    retriever = build_retriever_from_chunks(
        chunks,
        HashEmbedding(dim=32),
        {"retriever": {"backend": "numpy"}},
    )

    assert retriever.search("QLoRA", top_k=1)[0].chunk.text == "QLoRA 降低显存"


def test_retriever_factory_reports_missing_faiss(monkeypatch):
    from src.retrievers import faiss_dense

    monkeypatch.setattr(faiss_dense, "_load_faiss", lambda: None)
    chunks = [
        Chunk(text="QLoRA 降低显存", metadata={"chunk_id": "a", "source_path": "a.md", "source_origin": "self_notes"})
    ]

    with pytest.raises(RuntimeError, match="faiss-cpu"):
        build_retriever_from_chunks(
            chunks,
            HashEmbedding(dim=32),
            {"retriever": {"backend": "faiss", "index_path": str(Path("unused.faiss"))}},
        )
