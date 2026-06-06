from __future__ import annotations

from src.models import SearchResult


def format_citations(results: list[SearchResult]) -> list[str]:
    return [format_citation(result, rank=index + 1) for index, result in enumerate(results)]


def format_citation(result: SearchResult, *, rank: int) -> str:
    metadata = result.chunk.metadata
    chunk_id = metadata.get("chunk_id", "unknown_chunk")
    line_range = _format_line_range(metadata.get("start_line"), metadata.get("end_line"))
    return f"[{rank}] {chunk_id}{line_range}"


def _format_line_range(start_line, end_line) -> str:
    if start_line is None or end_line is None:
        return ""
    if start_line == end_line:
        return f" (line {start_line})"
    return f" (lines {start_line}-{end_line})"
