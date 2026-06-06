from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Iterable

from src.generators.context_answerer import build_grounded_answer
from src.models import SearchResult


DEFAULT_EVAL_GROUPS = ["llm_only", "bm25", "dense", "hybrid", "hybrid_rerank"]


@dataclass(frozen=True)
class AnswerEvalRecord:
    question_id: str
    question: str
    question_type: str
    difficulty: str
    retriever: str
    answer_mode: str
    should_refuse: bool
    refused: bool
    hit: bool
    failure_type: str
    source_scope: str
    gold_sources: list[str]
    gold_source_origins: list[str]
    retrieved_sources: list[str]
    citations: list[str]
    evidence_count: int
    answer: str

    def to_dict(self) -> dict:
        return {
            "question_id": self.question_id,
            "question": self.question,
            "question_type": self.question_type,
            "difficulty": self.difficulty,
            "retriever": self.retriever,
            "answer_mode": self.answer_mode,
            "should_refuse": self.should_refuse,
            "refused": self.refused,
            "hit": self.hit,
            "failure_type": self.failure_type,
            "source_scope": self.source_scope,
            "gold_sources": self.gold_sources,
            "gold_source_origins": self.gold_source_origins,
            "retrieved_sources": self.retrieved_sources,
            "citations": self.citations,
            "evidence_count": self.evidence_count,
            "answer": self.answer,
        }


def load_eval_questions(path: str | Path) -> list[dict]:
    questions: list[dict] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            questions.append(json.loads(line))
    return questions


def evaluate_answer_records(
    questions: list[dict],
    retrievers: dict[str, object],
    *,
    groups: Iterable[str] = DEFAULT_EVAL_GROUPS,
    top_k: int = 5,
    knowledge_base_dir: str | Path = "knowledge_base",
    max_evidence_chunks: int = 3,
    min_overlap: int = 2,
) -> list[AnswerEvalRecord]:
    records: list[AnswerEvalRecord] = []
    for question in questions:
        for group in groups:
            results = _search_group(group, retrievers, question["question"], top_k)
            grounded_answer = build_grounded_answer(
                question["question"],
                results,
                max_evidence_chunks=max_evidence_chunks,
                min_overlap=min_overlap,
            )
            gold_sources = [_normalize_source(source) for source in question.get("gold_sources", [])]
            retrieved_sources = [
                _normalize_source(result.chunk.metadata.get("source_path", "")) for result in results
            ]
            hit = bool(gold_sources) and bool(set(gold_sources).intersection(retrieved_sources))
            should_refuse = bool(question.get("should_refuse", False))
            records.append(
                AnswerEvalRecord(
                    question_id=question["id"],
                    question=question["question"],
                    question_type=question.get("question_type", ""),
                    difficulty=question.get("difficulty", ""),
                    retriever=group,
                    answer_mode="no_retrieval_baseline" if group == "llm_only" else "extractive_grounded",
                    should_refuse=should_refuse,
                    refused=grounded_answer.refused,
                    hit=hit,
                    failure_type=classify_failure(
                        should_refuse=should_refuse,
                        refused=grounded_answer.refused,
                        hit=hit,
                    ),
                    source_scope=classify_gold_source_scope(gold_sources, knowledge_base_dir),
                    gold_sources=gold_sources,
                    gold_source_origins=classify_gold_source_origins(gold_sources),
                    retrieved_sources=retrieved_sources,
                    citations=grounded_answer.citations,
                    evidence_count=grounded_answer.evidence_count,
                    answer=grounded_answer.answer,
                )
            )
    return records


def classify_failure(*, should_refuse: bool, refused: bool, hit: bool) -> str:
    if should_refuse:
        return "correct_refusal" if refused else "missed_refusal"
    if not hit:
        return "retrieval_miss"
    if refused:
        return "over_refusal"
    return "supported_answer_candidate"


def classify_gold_source_scope(gold_sources: list[str], knowledge_base_dir: str | Path) -> str:
    if not gold_sources:
        return "no_gold_source"

    kb_prefix = _normalize_source(str(knowledge_base_dir)).rstrip("/") + "/"
    scopes = set()
    for source in gold_sources:
        normalized = _normalize_source(source)
        if normalized == kb_prefix.rstrip("/") or normalized.startswith(kb_prefix):
            scopes.add("knowledge_base")
        elif _is_project_governance_source(normalized):
            scopes.add("project_governance")
        else:
            scopes.add("outside_default_kb")
    return scopes.pop() if len(scopes) == 1 else "mixed"


def classify_gold_source_origins(gold_sources: list[str]) -> list[str]:
    origins = sorted({_classify_gold_source_origin(source) for source in gold_sources})
    return origins or ["none"]


def write_jsonl(path: str | Path, records: Iterable[AnswerEvalRecord]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record.to_dict(), ensure_ascii=False) + "\n")


def write_failure_report(path: str | Path, records: list[AnswerEvalRecord]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(build_failure_report(records), encoding="utf-8")


def build_failure_report(records: list[AnswerEvalRecord]) -> str:
    lines = [
        "# 失败案例分析",
        "",
        "本报告由 `scripts/run_eval.py` 基于 `results/rag_answer_compare.jsonl` 生成。当前回答层是基于检索上下文的抽取式组装，不是真正 LLM 生成；`llm_only` 是无检索本地基线，用于标记没有知识库证据时的保守表现。",
        "",
        "## 按实验组汇总",
        "",
        "| 组别 | 记录数 | 可回答题命中率 | 拒答准确率 | supported | retrieval_miss | over_refusal | missed_refusal |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for group, group_records in _group_records(records, "retriever").items():
        counts = Counter(record.failure_type for record in group_records)
        answerable = [record for record in group_records if not record.should_refuse]
        refusal = [record for record in group_records if record.should_refuse]
        hit_rate = _ratio(sum(1 for record in answerable if record.hit), len(answerable))
        refusal_accuracy = _ratio(
            sum(1 for record in refusal if record.failure_type == "correct_refusal"), len(refusal)
        )
        lines.append(
            "| "
            + " | ".join(
                [
                    group,
                    str(len(group_records)),
                    _format_ratio(hit_rate),
                    _format_ratio(refusal_accuracy),
                    str(counts["supported_answer_candidate"]),
                    str(counts["retrieval_miss"]),
                    str(counts["over_refusal"]),
                    str(counts["missed_refusal"]),
                ]
            )
            + " |"
        )

    lines.extend(
        [
            "",
            "## 按资料范围汇总",
            "",
            "| 范围 | 记录数 | retrieval_miss | over_refusal | correct_refusal | 说明 |",
            "|---|---:|---:|---:|---:|---|",
        ]
    )
    scope_notes = {
        "knowledge_base": "默认知识库内资料。",
        "project_governance": "根目录 README / PROJECT_MEMORY / docs，默认不在 knowledge_base_dir 内。",
        "outside_default_kb": "不在默认知识库目录内的其他路径。",
        "no_gold_source": "拒答题或无 gold source。",
        "mixed": "同一问题混合多个范围。",
    }
    for scope, scope_records in _group_records(records, "source_scope").items():
        counts = Counter(record.failure_type for record in scope_records)
        lines.append(
            "| "
            + " | ".join(
                [
                    scope,
                    str(len(scope_records)),
                    str(counts["retrieval_miss"]),
                    str(counts["over_refusal"]),
                    str(counts["correct_refusal"]),
                    scope_notes.get(scope, ""),
                ]
            )
            + " |"
        )

    lines.extend(
        [
            "",
            "## 按来源类型汇总",
            "",
            "| 来源类型 | 记录数 | retrieval_miss | supported |",
            "|---|---:|---:|---:|",
        ]
    )
    origin_records: dict[str, list[AnswerEvalRecord]] = defaultdict(list)
    for record in records:
        for origin in record.gold_source_origins:
            origin_records[origin].append(record)
    for origin, grouped_records in sorted(origin_records.items()):
        counts = Counter(record.failure_type for record in grouped_records)
        lines.append(
            f"| {origin} | {len(grouped_records)} | {counts['retrieval_miss']} | {counts['supported_answer_candidate']} |"
        )

    lines.extend(
        [
            "",
            "## 代表性失败样例",
            "",
        ]
    )
    failures = [
        record
        for record in records
        if record.failure_type not in {"supported_answer_candidate", "correct_refusal"}
    ]
    if failures:
        for record in failures[:12]:
            lines.extend(
                [
                    f"- `{record.question_id}` / `{record.retriever}` / `{record.failure_type}`",
                    f"  - 问题：{record.question}",
                    f"  - gold_sources：{', '.join(record.gold_sources) if record.gold_sources else '无'}",
                    f"  - retrieved_sources：{', '.join(record.retrieved_sources[:5]) if record.retrieved_sources else '无'}",
                ]
            )
    else:
        lines.append("- 当前记录中没有非预期失败样例。")

    lines.extend(
        [
            "",
            "## Review 备注",
            "",
            "- `supported_answer_candidate` 只表示检索命中且回答未拒答，仍需人工检查答案是否完整、是否有过度抽取。",
            "- 主评估集中治理文档类问题如果未命中，不能直接解释为检索算法失败；默认配置只加载 `knowledge_base/`。",
            "- 当前 lexical reranker 是轻量 baseline，若指标下降，应记录为重排策略风险，而不是调参掩盖。",
        ]
    )
    return "\n".join(lines) + "\n"


def _search_group(group: str, retrievers: dict[str, object], question: str, top_k: int) -> list[SearchResult]:
    if group == "llm_only":
        return []
    if group not in retrievers:
        raise ValueError(f"Unknown eval group: {group}")
    return retrievers[group].search(question, top_k=top_k)


def _group_records(records: list[AnswerEvalRecord], field_name: str) -> dict[str, list[AnswerEvalRecord]]:
    grouped: dict[str, list[AnswerEvalRecord]] = defaultdict(list)
    for record in records:
        grouped[str(getattr(record, field_name))].append(record)
    return dict(sorted(grouped.items()))


def _classify_gold_source_origin(source: str) -> str:
    normalized = _normalize_source(source)
    parts = set(normalized.split("/"))
    if "external_refs" in parts:
        return "external"
    if "interview_notes" in parts or "paper_notes" in parts:
        return "self_notes"
    if normalized.startswith("knowledge_base/") or "/knowledge_base/" in normalized:
        return "self_project"
    if _is_project_governance_source(normalized):
        return "project_governance"
    return "outside_default_kb"


def _is_project_governance_source(source: str) -> bool:
    return source in {"README.md", "PROJECT_MEMORY.md", "AGENTS.md"} or source.startswith("docs/")


def _normalize_source(source: str) -> str:
    return source.replace("\\", "/")


def _ratio(numerator: int, denominator: int) -> float | None:
    if denominator == 0:
        return None
    return numerator / denominator


def _format_ratio(value: float | None) -> str:
    if value is None:
        return "NA"
    return f"{value:.4f}"
