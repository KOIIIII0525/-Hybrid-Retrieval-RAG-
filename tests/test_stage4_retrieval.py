import csv
import subprocess
import uuid
from pathlib import Path

from src.embeddings.hash_embedding import HashEmbedding
from src.models import Chunk
from src.retrievers.bm25 import BM25Retriever, tokenize_technical_text
from src.retrievers.dense import DenseRetriever
from src.retrievers.hybrid import HybridRetriever, reciprocal_rank_fusion


def sandbox(name: str) -> Path:
    path = Path("tests_sandbox") / f"{name}_{uuid.uuid4().hex}"
    path.mkdir(parents=True)
    return path


def make_chunk(text: str, source_path: str, index: int) -> Chunk:
    return Chunk(
        text=text,
        metadata={
            "chunk_id": f"{source_path}::chunk_{index:04d}",
            "source_path": source_path,
            "source_origin": "self_project",
            "start_line": 1,
            "end_line": 1,
        },
    )


def test_tokenize_technical_text_keeps_identifiers_and_chinese_terms():
    tokens = tokenize_technical_text("prepare_sft_data.py 读取 max_seq_len，并使用 QLoRA 训练。")

    assert "prepare_sft_data.py" in tokens
    assert "max_seq_len" in tokens
    assert "qlora" in tokens
    assert "训练" in tokens


def test_bm25_retriever_prefers_exact_technical_identifier_match():
    chunks = [
        make_chunk("prepare_sft_data.py 将原始数据转换为 SFT JSONL。", "knowledge_base/code_repo/scripts/prepare_sft_data.py", 0),
        make_chunk("ROUGE-L 用于观察文本重合度。", "knowledge_base/project_docs/evaluation.md", 0),
    ]
    retriever = BM25Retriever.from_chunks(chunks)

    results = retriever.search("prepare_sft_data.py 的作用", top_k=1)

    assert results[0].chunk.metadata["source_path"].endswith("prepare_sft_data.py")
    assert results[0].score > 0


def test_reciprocal_rank_fusion_combines_dense_and_bm25_rankings():
    dense_results = [
        make_chunk("Dense 第一", "dense.md", 0),
        make_chunk("共同结果", "shared.md", 0),
    ]
    bm25_results = [
        make_chunk("共同结果", "shared.md", 0),
        make_chunk("BM25 第二", "bm25.md", 0),
    ]

    fused = reciprocal_rank_fusion([dense_results, bm25_results], k=60)

    assert fused[0].metadata["source_path"] == "shared.md"
    assert {chunk.metadata["source_path"] for chunk in fused} == {"dense.md", "shared.md", "bm25.md"}


def test_hybrid_retriever_uses_rrf_over_dense_and_bm25_results():
    chunks = [
        make_chunk("QLoRA 降低显存占用。", "knowledge_base/project_docs/qlora.md", 0),
        make_chunk("prepare_sft_data.py 负责处理 SFT 数据。", "knowledge_base/code_repo/scripts/prepare_sft_data.py", 0),
    ]
    dense = DenseRetriever.from_chunks(chunks, HashEmbedding(dim=128))
    bm25 = BM25Retriever.from_chunks(chunks)
    hybrid = HybridRetriever(dense_retriever=dense, bm25_retriever=bm25)

    results = hybrid.search("prepare_sft_data.py", top_k=1)

    assert results[0].chunk.metadata["source_path"].endswith("prepare_sft_data.py")


def test_compare_retrievers_script_writes_metrics_csv():
    root = sandbox("compare_retrievers")
    kb = root / "knowledge_base"
    output_path = root / "retrieval_compare.csv"
    eval_path = root / "eval.jsonl"
    config_path = root / "config.yaml"
    (kb / "project_docs").mkdir(parents=True)
    (kb / "project_docs" / "qlora.md").write_text("QLoRA 通过 4bit 量化降低显存占用。", encoding="utf-8")
    (kb / "project_docs" / "rouge.md").write_text("ROUGE-L 用于观察最长公共子序列重合度。", encoding="utf-8")
    eval_path.write_text(
        "\n".join(
            [
                '{"id":"q1","question":"QLoRA 如何降低显存？","gold_sources":["'
                + (kb / "project_docs" / "qlora.md").as_posix()
                + '"],"should_refuse":false}',
                '{"id":"q2","question":"ROUGE-L 观察什么？","gold_sources":["'
                + (kb / "project_docs" / "rouge.md").as_posix()
                + '"],"should_refuse":false}',
            ]
        ),
        encoding="utf-8",
    )
    config_path.write_text(
        "\n".join(
            [
                f"knowledge_base_dir: {kb.as_posix()}",
                f"index_path: {(root / 'dense.json').as_posix()}",
                "chunk_size_chars: 120",
                "chunk_overlap_chars: 0",
                "embedding:",
                "  provider: hash",
                "  dim: 128",
            ]
        ),
        encoding="utf-8",
    )

    result = subprocess.run(
        [
            "python",
            "scripts/compare_retrievers.py",
            "--config",
            str(config_path),
            "--eval",
            str(eval_path),
            "--output",
            str(output_path),
            "--top_k",
            "1",
        ],
        cwd=Path.cwd(),
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    rows = list(csv.DictReader(output_path.open(encoding="utf-8")))
    assert [row["retriever"] for row in rows] == ["bm25", "dense", "hybrid", "hybrid_rerank"]
    assert all(row["question_count"] == "2" for row in rows)
    assert all(float(row["top_k_hit_rate"]) >= 0.5 for row in rows)
