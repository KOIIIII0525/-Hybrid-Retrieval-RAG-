import csv
import subprocess
import uuid
from pathlib import Path

from src.models import Chunk, SearchResult
from src.rerankers.lexical import LexicalReranker, RerankedRetriever


def sandbox(name: str) -> Path:
    path = Path("tests_sandbox") / f"{name}_{uuid.uuid4().hex}"
    path.mkdir(parents=True)
    return path


def make_result(text: str, source_path: str, score: float) -> SearchResult:
    return SearchResult(
        chunk=Chunk(
            text=text,
            metadata={
                "chunk_id": f"{source_path}::chunk_0000",
                "source_path": source_path,
                "source_origin": "self_project",
                "start_line": 1,
                "end_line": 1,
            },
        ),
        score=score,
    )


def test_lexical_reranker_promotes_query_specific_candidate():
    reranker = LexicalReranker()
    candidates = [
        make_result("ROUGE-L 用于观察最长公共子序列。", "knowledge_base/project_docs/rouge.md", 0.9),
        make_result("prepare_sft_data.py 负责构造 SFT JSONL 数据。", "knowledge_base/code_repo/scripts/prepare_sft_data.py", 0.1),
    ]

    results = reranker.rerank("prepare_sft_data.py 的作用是什么？", candidates, top_k=1)

    assert results[0].chunk.metadata["source_path"].endswith("prepare_sft_data.py")
    assert results[0].score > candidates[1].score


def test_reranked_retriever_records_retrieval_and_rerank_latency():
    class StaticRetriever:
        def search(self, query: str, top_k: int = 5):
            return [
                make_result("ROUGE-L 用于观察最长公共子序列。", "knowledge_base/project_docs/rouge.md", 0.9),
                make_result("DPO 使用 prompt chosen rejected 偏好数据。", "knowledge_base/project_docs/dpo.md", 0.1),
            ][:top_k]

    retriever = RerankedRetriever(base_retriever=StaticRetriever(), reranker=LexicalReranker(), candidate_k=2)

    results, timing = retriever.search_with_timing("DPO 偏好数据包含哪些字段？", top_k=1)

    assert results[0].chunk.metadata["source_path"].endswith("dpo.md")
    assert timing.retrieval_seconds >= 0
    assert timing.rerank_seconds >= 0


def test_compare_retrievers_script_includes_hybrid_rerank_and_latency_columns():
    root = sandbox("compare_rerank")
    kb = root / "knowledge_base"
    output_path = root / "retrieval_compare.csv"
    eval_path = root / "eval.jsonl"
    config_path = root / "config.yaml"
    (kb / "project_docs").mkdir(parents=True)
    (kb / "project_docs" / "dpo.md").write_text("DPO 偏好数据包含 prompt、chosen、rejected。", encoding="utf-8")
    (kb / "project_docs" / "rouge.md").write_text("ROUGE-L 用于观察最长公共子序列重合度。", encoding="utf-8")
    eval_path.write_text(
        '{"id":"q1","question":"DPO 偏好数据包含哪些字段？","gold_sources":["'
        + (kb / "project_docs" / "dpo.md").as_posix()
        + '"],"should_refuse":false}',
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
                "hybrid:",
                "  candidate_k: 2",
                "reranker:",
                "  provider: lexical",
                "  candidate_k: 2",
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
    assert all("end_to_end_ms_per_query" in row for row in rows)
    assert all("retrieval_ms_per_query" in row for row in rows)
    assert all("rerank_ms_per_query" in row for row in rows)
    assert all("throughput_qps" in row for row in rows)
    hybrid_rerank = rows[-1]
    assert float(hybrid_rerank["rerank_ms_per_query"]) >= 0
    assert float(hybrid_rerank["throughput_qps"]) > 0
