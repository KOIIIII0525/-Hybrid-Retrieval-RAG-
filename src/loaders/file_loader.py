from __future__ import annotations

from pathlib import Path

from src.models import Document


SUPPORTED_SUFFIXES = {
    ".md": "markdown",
    ".py": "python",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".json": "json",
    ".jsonl": "jsonl",
    ".txt": "text",
}


def load_documents(root: str | Path) -> list[Document]:
    base = Path(root)
    documents: list[Document] = []

    for path in sorted(base.rglob("*")):
        if not path.is_file() or path.name == ".gitkeep":
            continue
        doc_type = SUPPORTED_SUFFIXES.get(path.suffix.lower())
        if doc_type is None:
            continue

        text = path.read_text(encoding="utf-8", errors="ignore")
        if not text.strip():
            continue

        lines = text.splitlines()
        relative_path = path.relative_to(Path.cwd()) if path.is_relative_to(Path.cwd()) else path
        documents.append(
            Document(
                text=text,
                metadata={
                    "source_path": _normalize_path(relative_path),
                    "source_name": path.name,
                    "source_origin": infer_source_origin(path),
                    "doc_type": doc_type,
                    "section_title": None,
                    "start_line": 1,
                    "end_line": max(len(lines), 1),
                    "language": "mixed" if doc_type == "python" else "zh",
                    "tags": [],
                    "created_stage": "stage2",
                },
            )
        )

    return documents


def infer_source_origin(path: Path) -> str:
    parts = {part.lower() for part in path.parts}
    if "external_refs" in parts:
        return "external"
    if "interview_notes" in parts or "paper_notes" in parts:
        return "self_notes"
    return "self_project"


def _normalize_path(path: Path) -> str:
    return path.as_posix()

