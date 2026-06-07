from pathlib import Path
import uuid

import pytest

from src.embeddings.factory import build_embedding
from src.embeddings.hash_embedding import HashEmbedding
from src.models import Chunk
from src.retrievers.faiss_dense import FaissDenseRetriever
from src.retrievers.factory import build_retriever_from_chunks


def sandbox(name: str) -> Path:
    path = Path("tests_sandbox") / f"{name}_{uuid.uuid4().hex}"
    path.mkdir(parents=True)
    return path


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


def test_evaluation_scripts_use_configured_faiss_backend():
    pytest.importorskip("faiss")

    root = sandbox("faiss_eval_backend")
    kb_file = root / "knowledge_base" / "project_docs" / "qlora.md"
    kb_file.parent.mkdir(parents=True)
    kb_file.write_text("QLoRA 使用 4bit 量化和 LoRA 进行低资源训练。\n", encoding="utf-8")
    config = {
        "knowledge_base_dir": str(root / "knowledge_base"),
        "chunk_size_chars": 300,
        "chunk_overlap_chars": 40,
        "top_k": 1,
        "embedding": {"provider": "hash", "dim": 32},
        "retriever": {"backend": "faiss"},
        "hybrid": {"rrf_k": 60, "candidate_k": 5},
        "reranker": {"provider": "lexical", "candidate_k": 5},
    }

    from scripts.compare_retrievers import build_retrievers as build_compare_retrievers
    from scripts.run_eval import build_retrievers as build_eval_retrievers

    compare_retrievers = build_compare_retrievers(config, top_k=1)
    eval_retrievers = build_eval_retrievers(config, top_k=1)

    assert isinstance(compare_retrievers["dense"], FaissDenseRetriever)
    assert isinstance(eval_retrievers["dense"], FaissDenseRetriever)
