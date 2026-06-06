import json
import uuid
from pathlib import Path

from src.embeddings.hash_embedding import HashEmbedding
from src.loaders.file_loader import load_documents
from src.retrievers.dense import DenseRetriever
from src.splitters.text_splitter import split_documents


def sandbox(name: str) -> Path:
    path = Path("tests_sandbox") / f"{name}_{uuid.uuid4().hex}"
    path.mkdir(parents=True)
    return path


def test_load_documents_preserves_type_origin_and_line_metadata():
    kb = sandbox("loader") / "knowledge_base"
    (kb / "project_docs").mkdir(parents=True)
    (kb / "configs").mkdir()
    (kb / "external_refs").mkdir()

    (kb / "project_docs" / "README.md").write_text("# 项目\n使用 QLoRA 训练。", encoding="utf-8")
    (kb / "configs" / "sft.yaml").write_text("max_seq_len: 512\n", encoding="utf-8")
    (kb / "external_refs" / "hybrid.md").write_text("BM25 适合精确匹配。", encoding="utf-8")
    (kb / "project_docs" / ".gitkeep").write_text("ignore", encoding="utf-8")

    docs = load_documents(kb)

    assert len(docs) == 3
    by_name = {doc.metadata["source_name"]: doc for doc in docs}
    assert by_name["README.md"].metadata["doc_type"] == "markdown"
    assert by_name["sft.yaml"].metadata["source_origin"] == "self_project"
    assert by_name["hybrid.md"].metadata["source_origin"] == "external"
    assert by_name["README.md"].metadata["start_line"] == 1
    assert by_name["README.md"].metadata["end_line"] == 2


def test_split_documents_keeps_metadata_and_generates_chunk_ids():
    kb = sandbox("splitter") / "knowledge_base"
    (kb / "project_docs").mkdir(parents=True)
    content = "\n".join([f"第 {i} 行：QLoRA 训练记录" for i in range(1, 9)])
    (kb / "project_docs" / "notes.md").write_text(content, encoding="utf-8")

    docs = load_documents(kb)
    chunks = split_documents(docs, chunk_size_chars=45, overlap_chars=10)

    assert len(chunks) > 1
    assert chunks[0].metadata["chunk_id"].endswith("::chunk_0000")
    assert chunks[0].metadata["source_path"].endswith("knowledge_base/project_docs/notes.md")
    assert chunks[0].metadata["start_line"] >= 1
    assert chunks[0].metadata["end_line"] >= chunks[0].metadata["start_line"]
    assert "QLoRA" in chunks[0].text


def test_dense_retriever_returns_relevant_chunks_from_hash_embedding():
    kb = sandbox("dense_search") / "knowledge_base"
    (kb / "project_docs").mkdir(parents=True)
    (kb / "project_docs" / "sft.md").write_text("QLoRA 使用 4bit 量化降低显存占用。", encoding="utf-8")
    (kb / "project_docs" / "eval.md").write_text("ROUGE-L 用于观察文本重合度。", encoding="utf-8")

    chunks = split_documents(load_documents(kb), chunk_size_chars=120, overlap_chars=0)
    retriever = DenseRetriever.from_chunks(chunks, HashEmbedding(dim=128))

    results = retriever.search("QLoRA 显存", top_k=1)

    assert len(results) == 1
    assert "QLoRA" in results[0].chunk.text
    assert results[0].score > 0


def test_dense_retriever_index_round_trip():
    root = sandbox("round_trip")
    kb = root / "knowledge_base"
    index_path = root / "index.json"
    (kb / "project_docs").mkdir(parents=True)
    (kb / "project_docs" / "dpo.md").write_text("DPO 使用 chosen 和 rejected 偏好对。", encoding="utf-8")

    chunks = split_documents(load_documents(kb), chunk_size_chars=120, overlap_chars=0)
    retriever = DenseRetriever.from_chunks(chunks, HashEmbedding(dim=64))
    retriever.save(index_path)

    payload = json.loads(index_path.read_text(encoding="utf-8"))
    assert payload["embedding"]["type"] == "hash"

    loaded = DenseRetriever.load(index_path, HashEmbedding(dim=64))
    results = loaded.search("chosen rejected", top_k=1)

    assert "DPO" in results[0].chunk.text
