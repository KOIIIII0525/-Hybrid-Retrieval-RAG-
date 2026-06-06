# 阶段规划

## 总览

项目按阶段推进。每个阶段只解决一个清晰目标，并产出可检查文件。不要提前加入后续阶段功能，避免项目变成大而空的 RAG 平台。

## Stage 0：项目启动与治理文件

**目标：** 明确项目范围、外部记忆、阶段规划和 GitHub README 骨架。

**实现内容：**

- 根目录 `AGENTS.md`。
- 根目录 `PROJECT_MEMORY.md`。
- 根目录 `README.md`。
- `docs/stage_plan.md`。
- `docs/decisions.md`。
- `docs/progress_log.md`。

**产出文件：**

- 项目治理文件。
- 新对话接管用的外部记忆文件。
- README 初始骨架。

**验收标准：**

- 新 agent 阅读文档后能理解项目目标、当前阶段和下一步。
- README 说明该项目不是普通 PDF ChatBot。
- MVP 不做事项被明确记录。

**简历价值：** 间接价值，主要为后续执行和 GitHub 展示打基础。

## Stage 1：知识库与评估问题集

**目标：** 准备知识库目录、metadata schema 和固定评估问题集。

**实现内容：**

- 创建知识库目录。
- 必要时加入 `.gitkeep`。
- 定义文档类型、来源类型和 metadata schema。
- 创建 `data/eval_questions.jsonl`，规模 20-30 条。
- 问题类型覆盖概念、复现、代码理解、配置解释、实验分析、方法对比、拒答、定位类问题。
- 每道题增加 `difficulty` 字段。

**评估问题难度分层：**

| 难度 | 定义 | 占比建议 |
|---|---|---|
| `literal` | 原文匹配，问题关键词与原文高度重叠 | 约 40% |
| `paraphrase` | 改写型，同一语义但不同表述方式 | 约 40% |
| `multi_hop` | 多跳推理，需要结合多个 chunk 才能回答 | 约 20% |

**产出文件：**

- `knowledge_base/` 目录结构。
- `data/eval_questions.jsonl`。
- `docs/metadata_schema.md`。

**验收标准：**

- 评估问题包含 `id`、`question`、`question_type`、`difficulty`、`gold_answer`、`gold_sources`、`requires_retrieval`、`should_refuse`。
- 至少包含 3 条拒答问题。
- 知识库来源按 `self_project`、`self_notes`、`external` 标记。
- 至少准备少量 external 内容，用于后续对照分析。

**简历价值：** 中等。体现数据构造和评估意识。

## Stage 2：Naive Dense RAG

**目标：** 跑通第一条端到端 Dense RAG 链路。

**实现内容：**

- Markdown、Python、YAML、JSON、JSONL loader。
- 带 metadata 的 chunk splitter。
- BGE embedding 封装。
- FAISS index 构建和加载。
- Dense top-k 检索。
- 基础 query 脚本。
- LLM-only 与 Dense RAG 初步对比。
- `configs/default.yaml` 中预留模型可切换配置。

**推荐模型默认值：**

- Embedding：优先 `BAAI/bge-small-zh-v1.5`，资源允许时可切换到 `BAAI/bge-base-zh-v1.5`。
- 生成模型：优先 `Qwen2.5-0.5B-Instruct` 4bit，本地显存不足或效果不稳定时允许 API 模式。

**产出文件：**

- `src/loaders/`
- `src/splitters/`
- `src/embeddings/`
- `src/retrievers/dense.py`
- `scripts/build_index.py`
- `scripts/run_query.py`
- `configs/default.yaml`

**验收标准：**

- `build_index.py` 可以从知识库构建 dense index。
- `run_query.py` 可以返回 top-k chunks 和答案。
- Dense RAG 结果包含 source metadata。
- 配置文件能切换 embedding / generation 模型。

**简历价值：** 高。形成第一个可运行 RAG 系统。

## Stage 3：引用溯源与拒答机制

**目标：** 让回答有依据，降低幻觉。

**实现内容：**

- 基于上下文回答的 prompt 模板。
- 引用格式化。
- 上下文充分性启发式判断。
- 证据不足时拒答。

**产出文件：**

- `src/generators/`
- `src/utils/citations.py`
- prompt 模板。

**验收标准：**

- 回答包含源文件、chunk id 和必要的行号信息。
- `eval_questions.jsonl` 中的拒答问题在上下文不足时能拒答。
- 不编造不存在的实验结果。

**简历价值：** 高。体现 RAG 可靠性设计。

## Stage 4：BM25-only、Dense 与 Hybrid Retrieval

**目标：** 比较 sparse retrieval、dense retrieval 和 hybrid retrieval。

**实现内容：**

- BM25 retriever。
- 面向中文和技术标识符的 tokenization。
- BM25-only baseline。
- Dense retrieval baseline。
- RRF fusion。
- 检索对比脚本。

**产出文件：**

- `src/retrievers/bm25.py`
- `src/retrievers/hybrid.py`
- `scripts/compare_retrievers.py`
- `results/retrieval_compare.csv`

**验收标准：**

- BM25-only、Dense、Hybrid 可以在同一评估问题集上对比。
- Hybrid 第一版使用 RRF。
- 对比输出包含 top-k hit rate、source hit rate、context precision / recall。
- 报告能解释 Hybrid 提升是否来自 BM25 单独优势，还是融合策略本身。

**简历价值：** 很高。是本项目最核心的算法向亮点。

## Stage 5：Reranker 重排序

**目标：** 在候选召回后提升最终上下文质量，并量化代价。

**实现内容：**

- 轻量 reranker wrapper。
- 对 Hybrid top-n 候选进行 query-passage 重排序。
- 保留最终 top-k 作为生成上下文。
- 记录质量和性能指标。

**产出文件：**

- `src/rerankers/`
- 更新后的对比脚本。
- 实验报告中的 reranker 小节。

**验收标准：**

- Hybrid 与 Hybrid + Rerank 可以对比。
- 记录端到端延迟，单位 ms/query。
- 分开记录检索阶段延迟与重排阶段延迟。
- 记录 rerank 前后的 top-k hit rate / source hit rate 变化。
- 记录吞吐量，单位 queries/sec。

**简历价值：** 高。体现排序阶段理解和工程取舍。

## Stage 6：评估闭环与失败案例分析

**目标：** 产出可信实验结果和失败分析。

**实现内容：**

- 固定问题集评估脚本。
- 检索指标。
- 答案级人工 review 模板。
- 失败案例收集。
- 区分自有内容与 external 内容上的检索表现。

**产出文件：**

- `scripts/run_eval.py`
- `results/rag_answer_compare.jsonl`
- `results/retrieval_compare.csv`
- `docs/experiment_report.md`
- `docs/failure_analysis.md`

**验收标准：**

- 5 组实验完整对比：LLM-only、BM25-only、Dense RAG、Hybrid RAG、Hybrid + Rerank。
- 报告包含成功案例和失败案例。
- failure analysis 单独分析 self_project / self_notes / external 内容差异。
- 指标来自真实运行结果，不写占位数字。

**已追加增强：**

- Stage 6D：用户审核后优先补强拒答可靠性。新增 claim-sensitive refusal gate，校准 q027 为方法边界题，并重新生成答案级评估与失败分析。该增强仍保持本地轻量规则，不引入 LLM judge 或复杂外部依赖。

**简历价值：** 很高。让项目从 demo 变成实验项目。

## Stage 7：Streamlit Demo 与 GitHub 展示

**目标：** 让项目易于运行、展示和面试讲解。

**当前状态：** 已完成最小完整交付版。后续只做明确批准的功能增强。

**实现内容：**

- Streamlit 查询 demo。
- 检索结果可视化。
- README 完整化。
- Quickstart 命令。
- 简历 bullet 和面试讲解点。

**产出文件：**

- `app/streamlit_app.py`
- 更新后的 `README.md`
- 可选 `docs/interview_notes.md`

**验收标准：**

- 一条命令能启动 demo。
- README 包含项目背景、架构、实验表、成功案例、失败案例和简历表达。
- 项目达到可以推送 GitHub 的状态。

**简历价值：** 高。增强可展示性和可复现性。
