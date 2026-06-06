from __future__ import annotations

from pathlib import Path
from uuid import uuid4

import pytest

from app.query_service import available_retrievers, load_demo_context, run_demo_query


def make_workspace() -> Path:
    workspace = Path("tests_sandbox") / f"stage7_demo_service_{uuid4().hex}"
    workspace.mkdir(parents=True, exist_ok=True)
    return workspace


def write_demo_config(workspace: Path) -> Path:
    kb = workspace / "knowledge_base" / "project_docs"
    kb.mkdir(parents=True)
    (kb / "dpo.md").write_text(
        "DPO 偏好数据包含 prompt、chosen、rejected 三个核心字段。\n"
        "QLoRA 通过 4-bit 量化加载 base model，并只训练 LoRA adapter。\n",
        encoding="utf-8",
    )
    config_path = workspace / "config.yaml"
    config_path.write_text(
        "\n".join(
            [
                f"knowledge_base_dir: {workspace / 'knowledge_base'}",
                f"index_path: {workspace / 'storage' / 'dense_index.json'}",
                "chunk_size_chars: 120",
                "chunk_overlap_chars: 20",
                "top_k: 3",
                "answerer:",
                "  max_evidence_chunks: 2",
                "  min_overlap: 2",
                "hybrid:",
                "  rrf_k: 60",
                "  candidate_k: 10",
                "reranker:",
                "  provider: lexical",
                "  candidate_k: 10",
                "embedding:",
                "  provider: hash",
                "  dim: 64",
            ]
        ),
        encoding="utf-8",
    )
    return config_path


def test_demo_query_service_returns_answer_citations_and_results():
    context = load_demo_context(write_demo_config(make_workspace()))

    response = run_demo_query(context, "DPO 偏好数据包含哪些字段？", retriever_name="hybrid", top_k=2)

    assert response.retriever == "hybrid"
    assert response.refused is False
    assert "DPO" in response.answer
    assert response.citations
    assert 1 <= len(response.results) <= 2
    assert response.results[0]["source_path"].endswith("dpo.md")
    assert response.results[0]["chunk_id"]


def test_demo_query_service_lists_supported_retrievers():
    context = load_demo_context(write_demo_config(make_workspace()))

    assert available_retrievers(context) == ["bm25", "dense", "hybrid", "hybrid_rerank"]


def test_demo_query_service_rejects_unknown_retriever():
    context = load_demo_context(write_demo_config(make_workspace()))

    with pytest.raises(ValueError, match="Unsupported demo retriever"):
        run_demo_query(context, "DPO 偏好数据包含哪些字段？", retriever_name="unknown", top_k=2)
