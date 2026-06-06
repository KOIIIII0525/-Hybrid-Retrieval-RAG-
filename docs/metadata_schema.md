# Metadata Schema

本文件定义 Stage 1 之后所有 loader、splitter、retriever 和 evaluator 需要遵循的 metadata 结构。目标是让每个 chunk 都能被定位、引用、过滤和评估。

## 设计目标

- 支持引用溯源：回答中能显示来源文件、chunk id 和行号。
- 支持检索分析：能区分文档类型、来源类型和问题命中情况。
- 支持 failure analysis：后续能分析自有项目资料与 external 内容的表现差异。
- 支持多检索器对比：Dense、BM25、Hybrid、Rerank 使用同一套 chunk metadata。

## 知识库目录与来源类型

```text
knowledge_base/
  project_docs/      # source_origin=self_project
  code_repo/         # source_origin=self_project
  configs/           # source_origin=self_project
  results/           # source_origin=self_project
  interview_notes/   # source_origin=self_notes
  paper_notes/       # source_origin=self_notes 或 external
  external_refs/     # source_origin=external
```

### source_origin

| 值 | 含义 |
|---|---|
| `self_project` | 用户前置 QLoRA/DPO 项目的 README、代码、配置、实验结果等。 |
| `self_notes` | 用户整理的学习笔记、面试笔记、方法总结。 |
| `external` | 少量外部论文笔记、开源 README、技术文章摘要，用于评估对照。 |

## 文档类型 doc_type

| 值 | 典型文件 |
|---|---|
| `markdown` | `.md` |
| `python` | `.py` |
| `yaml` | `.yaml`, `.yml` |
| `json` | `.json` |
| `jsonl` | `.jsonl` |
| `text` | `.txt` |

PDF 不属于 MVP 第一阶段，后续如需支持再扩展。

## Chunk Metadata 字段

每个 chunk 至少包含以下字段：

```json
{
  "chunk_id": "code_repo/scripts/train_sft.py::chunk_0001",
  "source_path": "knowledge_base/code_repo/scripts/train_sft.py",
  "source_name": "train_sft.py",
  "source_origin": "self_project",
  "doc_type": "python",
  "section_title": "optional section or function name",
  "start_line": 1,
  "end_line": 80,
  "chunk_index": 1,
  "language": "zh",
  "tags": ["sft", "training", "qwen2.5"],
  "created_stage": "stage1"
}
```

### 字段说明

| 字段 | 必填 | 说明 |
|---|---|---|
| `chunk_id` | 是 | 全局唯一 chunk id，建议由相对路径和序号组成。 |
| `source_path` | 是 | 来源文件路径，使用仓库相对路径。 |
| `source_name` | 是 | 文件名或文档名。 |
| `source_origin` | 是 | `self_project`、`self_notes`、`external` 之一。 |
| `doc_type` | 是 | 文档类型。 |
| `section_title` | 否 | Markdown 标题、Python 函数名、配置块名等。 |
| `start_line` | 否 | chunk 起始行。无法定位时为 `null`。 |
| `end_line` | 否 | chunk 结束行。无法定位时为 `null`。 |
| `chunk_index` | 是 | 当前文件内的 chunk 序号，从 0 或 1 开始均可，但项目内要统一。 |
| `language` | 否 | 默认 `zh`，代码文件可保留 `mixed`。 |
| `tags` | 否 | 用于后续过滤和分析。 |
| `created_stage` | 否 | 首次引入该 chunk 的阶段。 |

## eval_questions.jsonl Schema

每行是一道评估问题，必须是合法 JSON。

```json
{
  "id": "q001",
  "question": "QLoRA 和 LoRA 的核心区别是什么？",
  "question_type": "concept",
  "difficulty": "literal",
  "gold_answer": "简短参考答案",
  "gold_sources": ["knowledge_base/interview_notes/lora_qlora_notes.md"],
  "requires_retrieval": true,
  "should_refuse": false
}
```

### question_type

| 值 | 含义 |
|---|---|
| `concept` | 概念解释。 |
| `reproduction` | 项目复现、运行命令、流程说明。 |
| `code_understanding` | 代码脚本职责、函数逻辑。 |
| `config_explanation` | 配置字段含义和取舍。 |
| `experiment_analysis` | 指标、结果、失败分析。 |
| `method_comparison` | 方法对比，例如 RAG vs fine-tuning、Dense vs BM25。 |
| `refusal` | 无依据问题，测试拒答。 |
| `locating` | 定位类问题，例如路径、保存目录、入口脚本。 |

### difficulty

| 值 | 含义 | 建议占比 |
|---|---|---|
| `literal` | 原文匹配，问题关键词与来源文本高度重叠。 | 约 40% |
| `paraphrase` | 改写型，同一语义但表述不同。 | 约 40% |
| `multi_hop` | 多跳推理，需要结合多个 chunk 或多个文件。 | 约 20% |

## 评估注意事项

- `gold_sources` 可以在真实资料导入后进一步精确到文件或 chunk。
- `should_refuse=true` 的问题允许 `gold_sources=[]`，用于测试系统是否拒绝编造。
- 如果某道题来自 external 内容，后续应在对应 source metadata 中标记 `source_origin=external`。
- 后续检索评估优先计算 source hit rate，再逐步扩展到 context precision / recall。

