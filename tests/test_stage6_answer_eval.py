import json
import subprocess
import uuid
from pathlib import Path

from src.evaluation.rag_eval import classify_failure, classify_gold_source_scope


def sandbox(name: str) -> Path:
    path = Path("tests_sandbox") / f"{name}_{uuid.uuid4().hex}"
    path.mkdir(parents=True)
    return path


def test_classify_failure_labels_refusal_and_retrieval_cases():
    assert classify_failure(should_refuse=True, refused=True, hit=False) == "correct_refusal"
    assert classify_failure(should_refuse=True, refused=False, hit=True) == "missed_refusal"
    assert classify_failure(should_refuse=False, refused=False, hit=False) == "retrieval_miss"
    assert classify_failure(should_refuse=False, refused=True, hit=True) == "over_refusal"
    assert classify_failure(should_refuse=False, refused=False, hit=True) == "supported_answer_candidate"


def test_classify_gold_source_scope_separates_default_kb_from_project_docs():
    assert (
        classify_gold_source_scope(["knowledge_base/project_docs/README.md"], "knowledge_base")
        == "knowledge_base"
    )
    assert classify_gold_source_scope(["docs/decisions.md"], "knowledge_base") == "project_governance"
    assert classify_gold_source_scope([], "knowledge_base") == "no_gold_source"


def test_run_eval_script_writes_answer_records_and_failure_report():
    root = sandbox("answer_eval")
    kb_file = root / "knowledge_base" / "project_docs" / "qlora.md"
    kb_file.parent.mkdir(parents=True)
    kb_file.write_text(
        "# QLoRA\n\nQLoRA 使用 4bit 量化和 LoRA rank 进行低资源指令微调。\n",
        encoding="utf-8",
    )
    config_path = root / "config.yaml"
    output_path = root / "rag_answer_compare.jsonl"
    report_path = root / "failure_analysis.md"
    eval_path = root / "eval.jsonl"
    config_path.write_text(
        "\n".join(
            [
                f"knowledge_base_dir: {root.as_posix()}/knowledge_base",
                "chunk_size_chars: 300",
                "chunk_overlap_chars: 40",
                "top_k: 2",
                "answerer:",
                "  max_evidence_chunks: 2",
                "  min_overlap: 1",
                "hybrid:",
                "  rrf_k: 60",
                "  candidate_k: 5",
                "reranker:",
                "  provider: lexical",
                "  candidate_k: 5",
                "embedding:",
                "  provider: hash",
                "  dim: 64",
            ]
        ),
        encoding="utf-8",
    )
    eval_path.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "id": "q1",
                        "question": "QLoRA 使用什么低资源训练方式？",
                        "question_type": "concept",
                        "difficulty": "literal",
                        "gold_answer": "QLoRA 使用 4bit 量化和 LoRA rank。",
                        "gold_sources": [kb_file.as_posix()],
                        "requires_retrieval": True,
                        "should_refuse": False,
                    },
                    ensure_ascii=False,
                ),
                json.dumps(
                    {
                        "id": "q2",
                        "question": "项目是否支持 PPO 训练？",
                        "question_type": "refusal",
                        "difficulty": "literal",
                        "gold_answer": "知识库没有依据。",
                        "gold_sources": [],
                        "requires_retrieval": True,
                        "should_refuse": True,
                    },
                    ensure_ascii=False,
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    result = subprocess.run(
        [
            "python",
            "scripts/run_eval.py",
            "--config",
            str(config_path),
            "--eval",
            str(eval_path),
            "--output",
            str(output_path),
            "--failure_report",
            str(report_path),
            "--top_k",
            "2",
            "--groups",
            "llm_only,bm25",
        ],
        cwd=Path.cwd(),
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    records = [json.loads(line) for line in output_path.read_text(encoding="utf-8").splitlines()]
    assert {(record["question_id"], record["retriever"]) for record in records} == {
        ("q1", "llm_only"),
        ("q1", "bm25"),
        ("q2", "llm_only"),
        ("q2", "bm25"),
    }
    bm25_q1 = next(record for record in records if record["question_id"] == "q1" and record["retriever"] == "bm25")
    assert bm25_q1["hit"] is True
    assert bm25_q1["failure_type"] == "supported_answer_candidate"
    assert "## 按实验组汇总" in report_path.read_text(encoding="utf-8")
