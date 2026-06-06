from __future__ import annotations

from dataclasses import dataclass
import re

from src.models import SearchResult
from src.utils.citations import format_citations


TOKEN_RE = re.compile(r"[A-Za-z0-9_.+-]+|[\u4e00-\u9fff]+")
GENERIC_TOKENS = {
    "这个",
    "系统",
    "项目",
    "是否",
    "支持",
    "实现",
    "使用",
    "哪些",
    "如何",
    "什么",
    "可以",
    "有没有",
    "为什么",
}

CLAIM_SUPPORT_RULES = [
    {
        "question_terms": ("ppo", "训练"),
        "support_phrases": ("使用ppo", "ppo训练", "ppo 训练", "实际使用了ppo"),
    },
    {
        "question_terms": ("排行榜",),
        "support_phrases": ("排行榜", "超过"),
    },
    {
        "question_terms": ("内部", "私有", "数据"),
        "support_phrases": ("内部私有数据", "公司内部数据", "私有数据"),
    },
    {
        "question_terms": ("线上", "多用户", "权限"),
        "support_phrases": ("线上部署", "多用户权限", "权限管理"),
    },
]


@dataclass(frozen=True)
class GroundedAnswer:
    answer: str
    refused: bool
    citations: list[str]
    evidence_count: int


def build_grounded_answer(
    question: str,
    results: list[SearchResult],
    *,
    max_evidence_chunks: int = 3,
    min_overlap: int = 2,
) -> GroundedAnswer:
    if not has_sufficient_context(question, results, min_overlap=min_overlap):
        return GroundedAnswer(
            answer="知识库上下文证据不足，无法基于当前资料回答该问题。",
            refused=True,
            citations=[],
            evidence_count=0,
        )

    evidence = results[:max_evidence_chunks]
    citations = format_citations(evidence)
    evidence_text = "\n\n".join(
        f"[{index + 1}] {_compact_text(result.chunk.text)}" for index, result in enumerate(evidence)
    )
    citation_text = "\n".join(citations)
    return GroundedAnswer(
        answer=f"基于检索到的上下文：\n{evidence_text}\n\n引用来源：\n{citation_text}",
        refused=False,
        citations=citations,
        evidence_count=len(evidence),
    )


def has_sufficient_context(question: str, results: list[SearchResult], *, min_overlap: int = 2) -> bool:
    if not results:
        return False

    question_tokens = _tokens(question)
    if not question_tokens:
        return False

    context_tokens = set()
    context_text_parts = []
    for result in results:
        context_tokens.update(_tokens(result.chunk.text))
        context_text_parts.append(result.chunk.text)

    context_text = _normalize_for_phrase_match(" ".join(context_text_parts))
    if _is_claim_sensitive_without_support(question, context_text):
        return False

    latin_question_tokens = {token for token in question_tokens if _is_latin_token(token)}
    if latin_question_tokens and not latin_question_tokens.intersection(context_tokens):
        return False

    overlap = question_tokens.intersection(context_tokens)
    return len(overlap) >= min_overlap


def _compact_text(text: str, max_chars: int = 360) -> str:
    normalized = " ".join(text.split())
    if len(normalized) <= max_chars:
        return normalized
    return normalized[: max_chars - 1].rstrip() + "..."


def _tokens(text: str) -> set[str]:
    tokens: set[str] = set()
    for match in TOKEN_RE.finditer(text.lower()):
        value = match.group(0)
        if _is_latin_token(value):
            if value not in GENERIC_TOKENS:
                tokens.add(value)
            continue
        tokens.update(_chinese_terms(value))
    return tokens - GENERIC_TOKENS


def _chinese_terms(text: str) -> set[str]:
    if len(text) <= 2:
        return {text}
    terms = {text}
    terms.update(text[index : index + 2] for index in range(len(text) - 1))
    return terms


def _is_latin_token(token: str) -> bool:
    return bool(re.search(r"[a-z0-9]", token))


def _is_claim_sensitive_without_support(question: str, normalized_context: str) -> bool:
    normalized_question = _normalize_for_phrase_match(question)
    for rule in CLAIM_SUPPORT_RULES:
        if not all(term in normalized_question for term in rule["question_terms"]):
            continue
        if not any(phrase in normalized_context for phrase in rule["support_phrases"]):
            return True
    return False


def _normalize_for_phrase_match(text: str) -> str:
    return re.sub(r"\s+", "", text.lower())
