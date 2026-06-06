import subprocess
import uuid
from pathlib import Path

from src.evaluation.eval_sources import validate_eval_sources


def sandbox(name: str) -> Path:
    path = Path("tests_sandbox") / f"{name}_{uuid.uuid4().hex}"
    path.mkdir(parents=True)
    return path


def test_validate_eval_sources_allows_empty_sources_for_refusal_questions():
    eval_path = sandbox("eval_sources") / "eval.jsonl"
    eval_path.write_text(
        '{"id":"q1","question":"无依据问题","gold_sources":[],"should_refuse":true}\n',
        encoding="utf-8",
    )

    report = validate_eval_sources(eval_path)

    assert report.question_count == 1
    assert report.missing_sources == []
    assert report.empty_non_refusal_question_ids == []


def test_validate_eval_sources_flags_missing_non_refusal_sources():
    eval_path = sandbox("eval_sources") / "eval.jsonl"
    eval_path.write_text(
        '{"id":"q1","question":"有依据问题","gold_sources":["missing.md"],"should_refuse":false}\n',
        encoding="utf-8",
    )

    report = validate_eval_sources(eval_path)

    assert report.missing_sources == [("q1", "missing.md")]


def test_main_eval_questions_have_existing_gold_sources_after_calibration():
    report = validate_eval_sources("data/eval_questions.jsonl")

    assert report.missing_sources == []
    assert report.empty_non_refusal_question_ids == []


def test_validate_eval_sources_script_outputs_summary():
    result = subprocess.run(
        ["python", "scripts/validate_eval_sources.py", "--eval", "data/eval_questions.jsonl"],
        cwd=Path.cwd(),
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert '"missing_source_count": 0' in result.stdout
