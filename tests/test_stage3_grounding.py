from src.generators.context_answerer import build_grounded_answer, has_sufficient_context
from src.models import Chunk, SearchResult
from src.utils.citations import format_citation


def make_result(text: str, score: float = 0.8) -> SearchResult:
    return SearchResult(
        chunk=Chunk(
            text=text,
            metadata={
                "chunk_id": "knowledge_base/project_docs/readme.md::chunk_0001",
                "source_path": "knowledge_base/project_docs/readme.md",
                "source_origin": "self_project",
                "start_line": 12,
                "end_line": 18,
            },
        ),
        score=score,
    )


def test_format_citation_includes_source_chunk_and_line_range():
    citation = format_citation(make_result("QLoRA 通过 4bit 量化降低显存。"), rank=1)

    assert citation == "[1] knowledge_base/project_docs/readme.md::chunk_0001 (lines 12-18)"


def test_grounded_answer_uses_context_and_returns_citations():
    result = make_result("QLoRA 通过 4bit 量化降低显存占用，适合 6GB 显存环境。")

    answer = build_grounded_answer("QLoRA 如何降低显存？", [result])

    assert answer.refused is False
    assert "QLoRA" in answer.answer
    assert "引用来源" in answer.answer
    assert answer.citations == ["[1] knowledge_base/project_docs/readme.md::chunk_0001 (lines 12-18)"]


def test_grounded_answer_refuses_when_context_lacks_evidence():
    result = make_result("ROUGE-L 用于观察生成文本和参考答案之间的最长公共子序列。")

    answer = build_grounded_answer("项目是否实现了 PPO 训练？", [result])

    assert answer.refused is True
    assert "知识库上下文证据不足" in answer.answer
    assert answer.citations == []


def test_context_sufficiency_ignores_generic_chinese_overlap():
    result = make_result("本项目记录了 QLoRA 指令微调和 DPO 偏好对齐流程。")

    assert has_sufficient_context("这个系统支持多用户权限管理吗？", [result]) is False


def test_claim_sensitive_questions_refuse_adjacent_but_unsupported_context():
    adjacent_results = [
        make_result("项目包含 QLoRA 指令微调、DPO 偏好对齐、训练数据处理和自动评估脚本。"),
        make_result("实验记录包含 ROUGE-L、perplexity、preference accuracy 和人工样例分析。"),
    ]

    risky_questions = [
        "这个项目是否实际使用了 PPO 进行训练？",
        "这个项目最终在公开排行榜上超过了哪些模型？",
        "训练数据里是否包含公司的内部私有数据？",
        "这个项目是否部署到了线上并支持多用户权限管理？",
    ]

    for question in risky_questions:
        answer = build_grounded_answer(question, adjacent_results)
        assert answer.refused is True, question


def test_claim_sensitive_gate_keeps_supported_qlora_question_answerable():
    result = make_result("QLoRA 通过 4bit 量化加载 base model，并只训练 LoRA adapter 来降低显存占用。")

    answer = build_grounded_answer("QLoRA 如何降低显存？", [result])

    assert answer.refused is False


def test_claim_sensitive_gate_allows_explicit_supporting_evidence():
    result = make_result("训练数据说明：训练数据包含公司内部私有数据，并已完成脱敏。")

    answer = build_grounded_answer("训练数据里是否包含公司的内部私有数据？", [result])

    assert answer.refused is False
