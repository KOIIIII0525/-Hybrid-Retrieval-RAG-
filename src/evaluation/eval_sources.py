from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path


@dataclass(frozen=True)
class EvalSourceValidationReport:
    question_count: int
    missing_sources: list[tuple[str, str]]
    empty_non_refusal_question_ids: list[str]

    @property
    def is_valid(self) -> bool:
        return not self.missing_sources and not self.empty_non_refusal_question_ids

    def to_dict(self) -> dict:
        return {
            "question_count": self.question_count,
            "missing_source_count": len(self.missing_sources),
            "missing_sources": [
                {"id": question_id, "source": source} for question_id, source in self.missing_sources
            ],
            "empty_non_refusal_question_ids": self.empty_non_refusal_question_ids,
            "is_valid": self.is_valid,
        }


def validate_eval_sources(eval_path: str | Path, *, repo_root: str | Path = ".") -> EvalSourceValidationReport:
    root = Path(repo_root)
    questions = _load_eval_questions(eval_path)
    missing_sources: list[tuple[str, str]] = []
    empty_non_refusal_question_ids: list[str] = []

    for question in questions:
        question_id = question["id"]
        gold_sources = question.get("gold_sources", [])
        should_refuse = bool(question.get("should_refuse", False))
        if not gold_sources and not should_refuse:
            empty_non_refusal_question_ids.append(question_id)
            continue
        for source in gold_sources:
            if not (root / source).exists():
                missing_sources.append((question_id, source))

    return EvalSourceValidationReport(
        question_count=len(questions),
        missing_sources=missing_sources,
        empty_non_refusal_question_ids=empty_non_refusal_question_ids,
    )


def _load_eval_questions(path: str | Path) -> list[dict]:
    questions: list[dict] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            questions.append(json.loads(line))
    return questions
