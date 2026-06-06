import json
import subprocess
import uuid
from pathlib import Path


def sandbox(name: str) -> Path:
    path = Path("tests_sandbox") / f"{name}_{uuid.uuid4().hex}"
    path.mkdir(parents=True)
    return path


def test_build_index_and_run_query_scripts_work_together():
    root = sandbox("scripts")
    kb = root / "knowledge_base"
    index_path = root / "storage" / "dense_index.json"
    config_path = root / "config.yaml"
    (kb / "project_docs").mkdir(parents=True)
    (kb / "project_docs" / "readme.md").write_text("QLoRA 通过量化降低显存占用。", encoding="utf-8")
    config_path.write_text(
        "\n".join(
            [
                f"knowledge_base_dir: {kb.as_posix()}",
                f"index_path: {index_path.as_posix()}",
                "chunk_size_chars: 120",
                "chunk_overlap_chars: 0",
                "embedding:",
                "  provider: hash",
                "  dim: 128",
            ]
        ),
        encoding="utf-8",
    )

    build = subprocess.run(
        ["python", "scripts/build_index.py", "--config", str(config_path)],
        cwd=Path.cwd(),
        text=True,
        capture_output=True,
        check=False,
    )

    assert build.returncode == 0, build.stderr
    assert index_path.exists()
    build_payload = json.loads(build.stdout)
    assert build_payload["document_count"] == 1
    assert build_payload["chunk_count"] == 1

    query = subprocess.run(
        ["python", "scripts/run_query.py", "--config", str(config_path), "--question", "QLoRA 显存"],
        cwd=Path.cwd(),
        text=True,
        capture_output=True,
        check=False,
    )

    assert query.returncode == 0, query.stderr
    query_payload = json.loads(query.stdout)
    assert query_payload["question"] == "QLoRA 显存"
    assert query_payload["refused"] is False
    assert query_payload["citations"][0].endswith("knowledge_base/project_docs/readme.md::chunk_0000 (line 1)")
    assert query_payload["results"][0]["source_path"].endswith("knowledge_base/project_docs/readme.md")
    assert "QLoRA" in query_payload["answer"]


def test_build_index_reports_config_errors_without_traceback():
    root = sandbox("bad_config")
    kb = root / "knowledge_base"
    config_path = root / "config.yaml"
    (kb / "project_docs").mkdir(parents=True)
    (kb / "project_docs" / "readme.md").write_text("QLoRA 通过量化降低显存占用。", encoding="utf-8")
    config_path.write_text(
        "\n".join(
            [
                f"knowledge_base_dir: {kb.as_posix()}",
                f"index_path: {(root / 'storage' / 'faiss.index').as_posix()}",
                "embedding:",
                "  provider: unknown",
                "retriever:",
                "  backend: faiss",
            ]
        ),
        encoding="utf-8",
    )

    result = subprocess.run(
        ["python", "scripts/build_index.py", "--config", str(config_path)],
        cwd=Path.cwd(),
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 2
    assert "Unsupported embedding provider" in result.stderr
    assert "Traceback" not in result.stderr


def test_run_query_refuses_when_retrieved_context_is_not_enough():
    root = sandbox("scripts_refusal")
    kb = root / "knowledge_base"
    index_path = root / "storage" / "dense_index.json"
    config_path = root / "config.yaml"
    (kb / "project_docs").mkdir(parents=True)
    (kb / "project_docs" / "readme.md").write_text("QLoRA 通过量化降低显存占用。", encoding="utf-8")
    config_path.write_text(
        "\n".join(
            [
                f"knowledge_base_dir: {kb.as_posix()}",
                f"index_path: {index_path.as_posix()}",
                "chunk_size_chars: 120",
                "chunk_overlap_chars: 0",
                "embedding:",
                "  provider: hash",
                "  dim: 128",
            ]
        ),
        encoding="utf-8",
    )
    subprocess.run(
        ["python", "scripts/build_index.py", "--config", str(config_path)],
        cwd=Path.cwd(),
        text=True,
        capture_output=True,
        check=True,
    )

    query = subprocess.run(
        ["python", "scripts/run_query.py", "--config", str(config_path), "--question", "项目是否支持 PPO 训练？"],
        cwd=Path.cwd(),
        text=True,
        capture_output=True,
        check=False,
    )

    assert query.returncode == 0, query.stderr
    query_payload = json.loads(query.stdout)
    assert query_payload["refused"] is True
    assert query_payload["citations"] == []
    assert "知识库上下文证据不足" in query_payload["answer"]
