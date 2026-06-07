# 基于 Hybrid Retrieval 的大模型后训练知识库 RAG 评测系统

> Hybrid RAG Evaluation System for a Post-Training Knowledge Base

本项目围绕一个已完成的 Qwen2.5 QLoRA/DPO 后训练项目构建 RAG 检索评测系统。它不是普通的 PDF ChatBot，而是重点比较不同检索策略对回答质量、引用准确性和拒答能力的影响。

## 项目背景

前置项目已经完成：

- 基于 Qwen2.5-0.5B-Instruct 的低资源后训练实验。
- QLoRA 指令微调。
- 小规模 DPO 偏好对齐。
- 推理对比、自动评估和人工样例分析。

本项目进一步回答一个更偏应用和检索的问题：

> 当知识库由训练脚本、配置文件、实验结果、项目文档和面试笔记组成时，不同 RAG 检索策略会怎样影响最终回答质量？

## 项目目标

- 构建围绕后训练项目资料的可复现技术知识库。
- 对比 BM25-only、Dense RAG、Hybrid RAG 和 Hybrid + Rerank，并保留无检索本地基线。
- 输出带引用来源的回答。
- 当知识库证据不足时拒答，降低幻觉。
- 形成适合 README、GitHub 和简历展示的实验报告。

## 为什么不是普通 PDF ChatBot

普通 PDF ChatBot 只证明“能问答”。本项目更关注：

- Dense retrieval 与 BM25 在技术文档、代码、配置字段上的互补性。
- Hybrid retrieval 是否真正优于单一检索策略。
- Reranker 是否带来更好的上下文质量，以及代价是多少。
- 回答是否能被检索上下文支持。
- 拒答是否能处理知识库没有依据的问题。

## 快速开始

安装依赖：

```powershell
pip install -r requirements.txt
```

构建默认本地索引：

```powershell
python scripts/build_index.py --config configs/default.yaml
```

命令行查询：

```powershell
python scripts/run_query.py --config configs/default.yaml --question "DPO 训练阶段主要使用哪类数据？" --top_k 5
```

启动 Streamlit Demo：

```powershell
python -m streamlit run app/streamlit_app.py
```

默认配置使用 hash embedding + numpy dense retriever，适合快速演示。正式 Dense retrieval 可切换到 `configs/bge_faiss.yaml`，需要本地具备 `sentence-transformers`、`faiss-cpu` 以及已缓存或可下载的 BGE 模型。

## 实验组

当前实现聚焦检索策略、引用和拒答闭环。下表中的 LLM-only 在本版本中不是实际调用大模型生成，而是无检索本地基线；真实 LLM-only 生成质量需要后续接入 Qwen 或 API 后重新评估。

| 组别 | 名称 | 说明 |
|---|---|---|
| Group 1 | LLM-only 本地基线 | 当前不调用真实 LLM；无检索上下文时按证据不足保守拒答。 |
| Group 2 | BM25-only | 只使用关键词 / 稀疏检索，适合函数名、路径、配置字段等精确匹配。 |
| Group 3 | Dense RAG | 使用 embedding 做语义检索；正式配置使用 BGE + FAISS。 |
| Group 4 | Hybrid RAG | 使用 BM25 + Dense 召回，并用 RRF 融合排序。 |
| Group 5 | Hybrid + Rerank | Hybrid 先召回候选，再用本地 lexical reranker 重排序。 |

加入 BM25-only 基线是为了判断 Hybrid 的提升来源：到底是 BM25 本身有效，还是融合机制带来额外收益。

## 指标

检索指标：

- Top-k hit rate。
- Source hit rate。
- Context precision。
- Context recall。

答案级记录：

- Refusal accuracy。
- supported / retrieval_miss / over_refusal / missed_refusal 等失败类型。
- 引用来源和检索到的 top-k source。

后续人工或真实 LLM 评估计划：

- Answer relevance。
- Faithfulness / groundedness。
- Refusal accuracy。
- Manual correctness score。

Reranker 额外记录：

- 端到端延迟，单位 ms/query。
- 检索阶段延迟与重排阶段延迟。
- rerank 前后的 top-k 召回率变化。
- 吞吐量，单位 queries/sec。

RAGAS 可作为后续增强项；MVP 先实现轻量自定义指标，避免评估工具本身阻塞项目。

## 知识库设计

知识库主体来自用户之前的 QLoRA/DPO 后训练项目，同时混入少量 external 内容用于对照分析。metadata 中需要标记 `source_origin`：

- `self_project`：用户自己的项目文档、代码、配置、实验结果。
- `self_notes`：用户整理的面试笔记、学习笔记。
- `external`：少量外部论文笔记、开源项目 README 或技术文章摘要。

计划目录：

```text
knowledge_base/
  project_docs/      # self_project
  code_repo/         # self_project
  configs/           # self_project
  results/           # self_project
  interview_notes/   # self_notes
  paper_notes/       # self_notes / external
  external_refs/     # external
```

这样设计的目的不是模拟完全未知的真实业务知识库，而是做 eval-first 的检索策略对比。后续 failure analysis 会单独比较自有内容和 external 内容上的检索差异。

## 架构

```text
知识库文件
  -> loaders
  -> splitters
  -> chunks + metadata
  -> FAISS dense index
  -> BM25 sparse index
  -> BM25 / Dense / Hybrid 检索对比
  -> 可选 reranker
  -> 基于上下文的回答组装、引用与拒答
  -> 评估报告与失败案例分析
```

## 目录结构

```text
advanced-rag-lab/
  AGENTS.md
  PROJECT_MEMORY.md
  README.md
  configs/
    default.yaml
    eval.yaml
  data/
    eval_questions.jsonl
  docs/
    decisions.md
    experiment_report.md
    failure_analysis.md
    metadata_schema.md
    progress_log.md
    review_feedback.md
    stage_plan.md
  knowledge_base/
    project_docs/
    code_repo/
    configs/
    results/
    interview_notes/
    paper_notes/
    external_refs/
  src/
    loaders/
    splitters/
    embeddings/
    retrievers/
    rerankers/
    generators/
    evaluation/
    utils/
  scripts/
    build_index.py
    run_query.py
    run_eval.py
    compare_retrievers.py
  app/
    query_service.py
    streamlit_app.py
  results/
```

## 开发阶段

- Stage 0：项目启动、治理文件和外部记忆。
- Stage 1：知识库目录和评估问题集。
- Stage 2：Naive Dense RAG。
- Stage 3：引用溯源与拒答机制。
- Stage 4：BM25-only、Dense 与 Hybrid 检索对比。
- Stage 5：Reranker 重排序。
- Stage 6：评估闭环与失败案例分析。
- Stage 7：Streamlit Demo 与 GitHub 展示完善。

详细阶段计划见 `docs/stage_plan.md`。

## 简历表达草稿

**项目名称：** 基于 Hybrid Retrieval 的大模型后训练知识库 RAG 评测系统

**项目简介：** 基于 QLoRA/DPO 后训练项目资料构建本地 RAG 知识库，对比 LLM-only、BM25-only、Dense、Hybrid 与 Hybrid+Rerank 多组策略；实现引用溯源、无依据拒答、固定问题集评估和 Streamlit 查询 Demo，分析不同检索策略对技术问答质量的影响。

**简历 bullet：**

- 构建面向 Qwen2.5 QLoRA/DPO 后训练项目的本地 RAG 知识库，支持 Markdown、Python、YAML、JSON、JSONL 加载和带 metadata 的 chunk 切分。
- 实现 BM25、Dense、RRF Hybrid 与 Hybrid+Rerank 检索对比，输出 top-k hit、source hit、context precision、延迟和吞吐指标。
- 设计基于证据的抽取式回答、chunk 级引用和 claim-sensitive 拒答规则，使用 30 条固定问题集生成答案级评估与失败案例分析。

**技术栈关键词：** RAG、Hybrid Retrieval、BM25、FAISS、BGE Embedding、Reranker、Qwen2.5、RRF、Source Citation、Refusal、Evaluation、Python、Streamlit。

## 当前状态

Stage 7 已完成：已导入前置项目轻量资料，跑通 hash+numpy fallback 与 BGE+FAISS 两套 Dense 检索配置，完成引用溯源、拒答增强、BM25-only、Dense、RRF Hybrid 与 Hybrid+Rerank 对比，生成答案级评估 JSONL、失败案例分析和实验报告，并提供最小 Streamlit 查询 Demo。

当前知识库包含 55 个非占位文档，已切分为 363 个 chunk。

可用配置：

- `configs/default.yaml`：hash embedding + numpy dense retriever，用于本地 smoke test。
- `configs/bge_faiss.yaml`：`BAAI/bge-small-zh-v1.5` + FAISS `IndexFlatIP`，用于正式 Dense retrieval。
- `data/retrieval_smoke_eval.jsonl`：已校准到当前真实知识库路径的 10 条检索 smoke eval。
- `results/retrieval_compare.csv`：hash+numpy smoke 对比结果，包含 rerank 延迟和吞吐。
- `results/retrieval_compare_bge.csv`：BGE embedding smoke 对比结果，包含 rerank 延迟和吞吐。
- `results/retrieval_compare_eval.csv`：30 条主评估集的初步检索对比结果。
- `results/rag_answer_compare.jsonl`：30 条主评估集 × 5 组的答案级记录。
- `docs/failure_analysis.md`：基于答案级记录生成的失败案例分析。
- `docs/experiment_report.md`：Stage 6 实验报告，包含指标口径、实验结果、成功/失败案例和 review。

当前 `run_query.py` 输出：

- `answer`：基于检索上下文的抽取式组装答案。
- `refused`：上下文证据不足时为 `true`。
- `citations`：引用的 chunk id 与行号。
- `evidence_count`：用于回答的 evidence chunk 数量。
- `results`：原始 top-k 检索结果。

Streamlit Demo 提供：

- 问题输入和示例问题。
- BM25、Dense、Hybrid、Hybrid+Rerank 检索策略切换。
- 回答状态、抽取式回答、引用来源和 top-k chunk 展示。
- 默认本地 hash 配置，避免 Demo 依赖大模型或外部服务。

检索对比命令：

```powershell
python scripts/validate_eval_sources.py --eval data/eval_questions.jsonl
python scripts/compare_retrievers.py --config configs/default.yaml --eval data/retrieval_smoke_eval.jsonl --output results/retrieval_compare.csv --top_k 5
python scripts/compare_retrievers.py --config configs/bge_faiss.yaml --eval data/retrieval_smoke_eval.jsonl --output results/retrieval_compare_bge.csv --top_k 5
python scripts/compare_retrievers.py --config configs/default.yaml --eval data/eval_questions.jsonl --output results/retrieval_compare_eval.csv --top_k 5
python scripts/run_eval.py --config configs/default.yaml --eval data/eval_questions.jsonl --output results/rag_answer_compare.jsonl --failure_report docs/failure_analysis.md --top_k 5
```

当前 smoke 观察：

| 配置 | BM25 top-k/source hit | Dense top-k/source hit | Hybrid top-k/source hit | Hybrid+Rerank top-k/source hit | 备注 |
|---|---:|---:|---:|---:|---|
| hash+numpy | 0.6000 | 0.4000 | 0.4000 | 0.4000 | lexical rerank 增加约 6.2 ms/query，未提升命中率。 |
| BGE | 0.6000 | 0.6000 | 0.6000 | 0.5000 | lexical rerank 降低命中率，说明轻量词面重排不能替代 cross-encoder。 |

30 条主评估集已通过 source 校验：`missing_source_count=0`。使用默认 hash+numpy 配置的初步检索结果：

| retriever | top-k hit | source hit | context precision |
|---|---:|---:|---:|
| BM25 | 0.4815 | 0.2545 | 0.2000 |
| Dense | 0.4074 | 0.2000 | 0.1630 |
| Hybrid | 0.4815 | 0.2545 | 0.1926 |
| Hybrid+Rerank | 0.4444 | 0.2364 | 0.2148 |

答案级评估已生成 150 条记录。使用默认 hash+numpy 配置的答案级观察：

| 组别 | 可回答题命中率 | 拒答准确率 | supported | retrieval_miss | over_refusal | missed_refusal |
|---|---:|---:|---:|---:|---:|---:|
| LLM-only 本地基线 | 0.0000 | 1.0000 | 0 | 27 | 0 | 0 |
| BM25 | 0.4815 | 1.0000 | 12 | 14 | 1 | 0 |
| Dense | 0.4074 | 1.0000 | 10 | 16 | 1 | 0 |
| Hybrid | 0.4815 | 1.0000 | 13 | 14 | 0 | 0 |
| Hybrid+Rerank | 0.4444 | 1.0000 | 12 | 15 | 0 | 0 |

注意：当前 answer 还不是真正 LLM 生成；`llm_only` 也不是实际调用大模型，而是无检索本地基线，用于表示没有知识库证据时的保守拒答。当前 reranker 是本地 lexical baseline，只用于验证重排接口、延迟和吞吐记录，不代表真正 cross-encoder reranker 效果。主评估集中有少量问题引用根目录 README / docs / PROJECT_MEMORY，而默认知识库只加载 `knowledge_base/`，这些问题已在 `docs/failure_analysis.md` 中单独归类为 `project_governance`。

Stage 6 总结论见 `docs/experiment_report.md`。最重要的保守结论是：

- BM25-only 基线必要，当前主评估集中 BM25 与 Hybrid 的 top-k hit 相同。
- RRF Hybrid 和 Hybrid+Rerank 链路已跑通，但不能声称稳定优于 BM25。
- lexical reranker 当前没有质量收益，只能说明重排接口和成本记录已完成。
- Stage 6D 后检索组对 3 条真正无依据拒答题的 `missed_refusal=0`；BM25/Dense 仍各有 1 条 `over_refusal`，后续需要 chunk/evidence 级标注继续改进。

更多面试讲解点见 `docs/interview_notes.md`。
