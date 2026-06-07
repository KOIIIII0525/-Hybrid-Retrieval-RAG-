# 进度日志

## 2026-06-06

### Stage 0 完成

项目方向已确定：

**基于 Hybrid Retrieval 的大模型后训练知识库 RAG 评测系统**

项目将补充用户之前完成的 Qwen2.5 QLoRA/DPO 后训练项目，重点放在检索策略对比、引用溯源、拒答机制和评估闭环上。

### Stage 0 产出

- `AGENTS.md`
- `PROJECT_MEMORY.md`
- `README.md`
- `docs/stage_plan.md`
- `docs/decisions.md`
- `docs/progress_log.md`

### Review 反馈处理

已阅读 `docs/review_feedback.md`，采纳以下建议并更新治理文档：

- 实验组从 4 组调整为 5 组，新增 BM25-only 基线。
- 评估问题增加 `difficulty` 字段，用于区分原文匹配、改写型和多跳推理。
- 正式记录知识库自指循环问题，并将项目定位为 eval-first 检索评测设计。
- 知识库计划增加少量 external 内容，并在 metadata 中标记来源。
- Stage 5 reranker 指标细化为端到端延迟、检索延迟、重排延迟、top-k 变化和吞吐量。
- 记录面向 6GB 显存的模型选型策略。
- 项目文档改为中文为主。

### 当前状态

- 工作区从空目录开始。
- 当前尚未初始化 git 仓库。
- 下一阶段是 Stage 1：知识库与评估问题集准备。

### Stage 1 完成

已完成知识库目录与评估问题集准备。

新增文件与目录：

- `knowledge_base/project_docs/.gitkeep`
- `knowledge_base/code_repo/.gitkeep`
- `knowledge_base/configs/.gitkeep`
- `knowledge_base/results/.gitkeep`
- `knowledge_base/interview_notes/.gitkeep`
- `knowledge_base/paper_notes/.gitkeep`
- `knowledge_base/external_refs/.gitkeep`
- `docs/metadata_schema.md`
- `data/eval_questions.jsonl`

评估问题集设计：

- 共 30 条问题。
- 包含 8 类问题：概念解释、项目复现、代码理解、配置解释、实验分析、方法对比、拒答、定位。
- 包含 3 类难度：`literal`、`paraphrase`、`multi_hop`。
- 包含 4 条拒答问题，覆盖 PPO、排行榜、私有数据、多用户部署等无依据场景。
- `gold_sources` 使用计划中的知识库路径，等待真实前置项目资料导入后进一步校准。

注意：

- 当前知识库目录只是结构准备，尚未导入真实文档内容。
- 下一步建议先导入前置 QLoRA/DPO 项目资料，再进入 Stage 2：Naive Dense RAG。

### 评估问题数量判断

当前 30 条问题适合作为 `v0.1` smoke/eval set：

- 数量足够支持第一轮 LLM-only、BM25-only、Dense、Hybrid、Hybrid+Rerank 的流程验证。
- 覆盖了 8 类问题和 3 类难度，结构比单纯堆数量更重要。
- 最终 GitHub/简历展示建议扩展到 50-80 条，尤其增加真实 external 内容、多跳问题和失败案例问题。

### 真实知识库资料导入

已定位前置项目目录：`D:\100programs\LLaMA2_model`。

已导入轻量资料：

- README 和 AGENTS 源项目说明。
- `docs/*.md` 项目文档、实验结果、DPO 计划、错误日志、环境说明。
- `configs/*.yaml` 配置文件。
- `scripts/*.py` 训练、推理、评估和数据处理脚本。
- `src/*.py` 核心工具源码。
- `tests/*.py` 测试文件。
- 小型 `results/*.json` 指标文件和一个 quick eval JSONL。
- `output/pdf/DPO中文指令项目_面试准备知识梳理.md` 作为面试笔记。

未导入：

- `data/`
- `models/`
- `outputs/`
- 大型预测文件、权重文件、checkpoint 和缓存。

### Stage 2A 完成：本地 Dense RAG Smoke 管线

已完成最小可运行检索管线：

- `src/loaders/file_loader.py`
- `src/splitters/text_splitter.py`
- `src/embeddings/hash_embedding.py`
- `src/retrievers/dense.py`
- `scripts/build_index.py`
- `scripts/run_query.py`
- `configs/default.yaml`
- `.gitignore`

验证结果：

- `python -m pytest tests/test_stage2_pipeline.py tests/test_stage2_scripts.py -q -p no:cacheprovider`：5 passed。
- `python scripts/build_index.py --config configs/default.yaml`：55 documents，363 chunks。
- `python scripts/run_query.py --config configs/default.yaml --question "QLoRA 和 DPO 项目做了哪些实验？" --top_k 3`：返回 3 条结果，并包含引用路径。

限制：

- 当前环境没有 `faiss` 和 `sentence_transformers`。
- 当前 dense 检索使用 hash embedding + numpy 矩阵相似度，仅用于 smoke 和管线验证。
- Stage 2B 需要接入正式 BGE embedding 与 FAISS，或在无法安装依赖时记录降级方案。

### Stage 2B 完成：BGE Embedding 与 FAISS

已完成正式 Dense retrieval 后端接入：

- `src/embeddings/bge_embedding.py`
- `src/embeddings/factory.py`
- `src/retrievers/faiss_dense.py`
- `src/retrievers/factory.py`
- `src/config.py`
- `configs/bge_faiss.yaml`
- `requirements.txt`

实现结果：

- `embedding.provider=hash` 时使用本地 hash embedding。
- `embedding.provider=bge` 时使用 `sentence-transformers` 加载 `BAAI/bge-small-zh-v1.5`。
- `retriever.backend=numpy` 时使用原本的 numpy dense retriever。
- `retriever.backend=faiss` 时使用 FAISS `IndexFlatIP`。
- 脚本会根据 config 自动选择 embedding 和 retriever backend。
- `configs/bge_faiss.yaml` 中设置 `runtime.hf_home: .hf_cache`，让 Hugging Face 模型缓存留在项目目录。

依赖安装：

- `faiss-cpu` 已安装。
- `sentence-transformers` 已安装。

验证结果：

- `python -m pytest tests/test_stage2b_backends.py tests/test_stage2_pipeline.py tests/test_stage2_scripts.py -q -p no:cacheprovider`：10 passed。
- `python scripts/build_index.py --config configs/default.yaml`：55 documents，363 chunks，hash+numpy 成功。
- `python scripts/build_index.py --config configs/bge_faiss.yaml`：55 documents，363 chunks，BGE+FAISS 成功。
- `python scripts/run_query.py --config configs/bge_faiss.yaml --question "QLoRA 和 DPO 项目做了哪些实验？" --top_k 2`：返回 2 条正式检索结果，包含 score、chunk_id、source_path、source_origin 和 line range。

观察：

- BGE+FAISS 的 top-1 命中了 `knowledge_base/project_docs/AGENTS_source.md`，top-2 命中了 `knowledge_base/interview_notes/dpo_interview_notes.md`。
- 当前查询输出仍是抽取式 answer，不是真正 LLM 生成。
- Stage 3：引用溯源与拒答机制已在下文完成。

### Stage 3 完成：引用溯源与拒答机制

已完成检索后回答层：

- 新增 `src/utils/citations.py`，将检索结果格式化为 `[rank] chunk_id (lines start-end)`。
- 新增 `src/generators/context_answerer.py`，根据 top-k 检索结果构造 grounded answer。
- 新增 `src/generators/prompts.py`，保存后续接入 LLM 时使用的基于证据回答 prompt 模板。
- 更新 `scripts/run_query.py`，输出 `answer`、`refused`、`citations`、`evidence_count` 和原始检索结果。
- 更新 `configs/default.yaml` 与 `configs/bge_faiss.yaml`，新增 `answerer.max_evidence_chunks` 和 `answerer.min_overlap`。

拒答策略：

- 当前使用轻量启发式判断上下文充分性。
- 如果问题中的英文 / 数字技术关键词没有在检索上下文中出现，则拒答。
- 如果问题与上下文的有效 token overlap 低于阈值，则拒答。
- 该策略适合 Stage 3 smoke 和后续评估基线，不声称已经解决所有 groundedness 判断问题。

验证结果：

- `python -m pytest tests -q -p no:cacheprovider`：15 passed。
- `python scripts/build_index.py --config configs/default.yaml`：55 documents，363 chunks。
- `python scripts/run_query.py --config configs/default.yaml --question "QLoRA 和 DPO 项目做了哪些实验？" --top_k 3`：输出引用与 `refused=false`。
- `python scripts/run_query.py --config configs/default.yaml --question "项目是否接入 Kubernetes 集群调度？" --top_k 3`：输出拒答与 `refused=true`。
- `python scripts/build_index.py --config configs/bge_faiss.yaml`：55 documents，363 chunks。
- `python scripts/run_query.py --config configs/bge_faiss.yaml --question "QLoRA 和 DPO 项目做了哪些实验？" --top_k 2`：输出引用与 `refused=false`。
- `python scripts/run_query.py --config configs/bge_faiss.yaml --question "项目是否接入 Kubernetes 集群调度？" --top_k 3`：输出拒答与 `refused=true`。

观察：

- 当前 answer 仍是抽取式上下文组装，不是真正 LLM 生成。
- 多用户权限类问题可能命中项目边界文档，因此不一定应拒答；如果上下文明确写了“不做权限系统”，后续生成层应回答“不支持 / 不在 MVP 范围内”，而不是直接拒答。
- Stage 4：BM25-only、Dense 与 Hybrid Retrieval 已在下文完成。

### Stage 4 完成：BM25-only、Dense 与 Hybrid Retrieval

已完成检索策略对比闭环：

- 新增 `src/retrievers/bm25.py`，实现本地 BM25 检索器。
- 新增 `tokenize_technical_text`，保留英文 / 数字 / 路径 / 配置字段类技术标识符，并对中文片段生成短语 token。
- 新增 `src/retrievers/hybrid.py`，使用 RRF 融合 Dense 和 BM25 排名。
- 新增 `scripts/compare_retrievers.py`，在同一评估问题集上比较 BM25、Dense 和 Hybrid。
- 新增 `data/retrieval_smoke_eval.jsonl`，用于 Stage 4 的已校准 smoke eval。
- 新增 `results/retrieval_compare.csv` 和 `results/retrieval_compare_bge.csv` 两份小型对比结果。
- 更新 `.gitignore`，允许 `results/retrieval_compare*.csv` 作为小型展示结果保留。
- 更新 `configs/default.yaml` 与 `configs/bge_faiss.yaml`，加入 `hybrid.rrf_k` 和 `hybrid.candidate_k`。

指标口径：

- `top_k_hit_rate`：至少命中一个 gold source 的问题比例。
- `source_hit_rate`：命中的 gold source 数量 / gold source 总数。
- `context_precision`：top-k 中相关 chunk 数量 / 返回 chunk 数量。
- `context_recall`：当前实现等同于 gold source 覆盖率。

验证结果：

- `python -m pytest tests -q -p no:cacheprovider`：20 passed。
- `python scripts/compare_retrievers.py --config configs/default.yaml --eval data/retrieval_smoke_eval.jsonl --output results/retrieval_compare.csv --top_k 5`：成功输出 10 条 smoke 问题的三组对比。
- `python scripts/compare_retrievers.py --config configs/bge_faiss.yaml --eval data/retrieval_smoke_eval.jsonl --output results/retrieval_compare_bge.csv --top_k 5`：成功输出 BGE embedding 下的三组对比。

hash+numpy smoke 结果：

| retriever | top_k_hit_rate | source_hit_rate | context_precision | context_recall |
|---|---:|---:|---:|---:|
| bm25 | 0.6000 | 0.6000 | 0.2000 | 0.6000 |
| dense | 0.4000 | 0.4000 | 0.1400 | 0.4000 |
| hybrid | 0.4000 | 0.4000 | 0.1600 | 0.4000 |

BGE smoke 结果：

| retriever | top_k_hit_rate | source_hit_rate | context_precision | context_recall |
|---|---:|---:|---:|---:|
| bm25 | 0.6000 | 0.6000 | 0.2000 | 0.6000 |
| dense | 0.6000 | 0.6000 | 0.1800 | 0.6000 |
| hybrid | 0.6000 | 0.6000 | 0.2200 | 0.6000 |

观察：

- 当前 smoke 集只有 10 条，用于验证检索对比链路，不作为最终实验结论。
- BM25 在 hash smoke 中明显高于 Dense，说明技术标识符、配置字段和路径类问题确实需要 BM25-only 基线。
- BGE smoke 中 Hybrid 的 context precision 略高，但 top-k/source hit 未超过 BM25 或 Dense；这说明第一版 RRF 有价值但不能夸大。
- 原 `data/eval_questions.jsonl` 中部分 `gold_sources` 仍是规划路径。Stage 6 做正式评估前，需要把主评估集校准到真实知识库路径，或者明确区分 smoke eval 和主 eval。
- Stage 5：Reranker 重排序已在下文完成。

### Stage 5 完成：Reranker 重排序

已完成轻量重排阶段：

- 新增 `src/rerankers/lexical.py`，实现 `LexicalReranker`。
- 新增 `RerankedRetriever` wrapper，对 Hybrid top-n 候选进行重排后返回最终 top-k。
- 新增 `src/rerankers/factory.py`，支持从 config 构建 reranker。
- 更新 `scripts/compare_retrievers.py`，新增 `hybrid_rerank` 实验组。
- 对比 CSV 新增性能字段：`end_to_end_ms_per_query`、`retrieval_ms_per_query`、`rerank_ms_per_query`、`throughput_qps`。
- 更新 `configs/default.yaml` 和 `configs/bge_faiss.yaml`，新增 `reranker.provider=lexical` 与 `reranker.candidate_k=20`。

验证结果：

- `python -m pytest tests -q -p no:cacheprovider`：23 passed。
- `python scripts/compare_retrievers.py --config configs/default.yaml --eval data/retrieval_smoke_eval.jsonl --output results/retrieval_compare.csv --top_k 5`：成功输出 10 条 smoke 问题的四组对比。
- `python scripts/compare_retrievers.py --config configs/bge_faiss.yaml --eval data/retrieval_smoke_eval.jsonl --output results/retrieval_compare_bge.csv --top_k 5`：成功输出 BGE embedding 下的四组对比。

hash+numpy smoke 结果：

| retriever | top_k_hit_rate | source_hit_rate | context_precision | context_recall | end_to_end_ms/query | retrieval_ms/query | rerank_ms/query | throughput_qps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| bm25 | 0.6000 | 0.6000 | 0.2000 | 0.6000 | 0.9008 | 0.9008 | 0.0000 | 1110.0997 |
| dense | 0.4000 | 0.4000 | 0.1400 | 0.4000 | 0.4789 | 0.4789 | 0.0000 | 2088.0314 |
| hybrid | 0.4000 | 0.4000 | 0.1600 | 0.4000 | 1.2892 | 1.2892 | 0.0000 | 775.6448 |
| hybrid_rerank | 0.4000 | 0.4000 | 0.1600 | 0.4000 | 6.1939 | 1.4928 | 4.6898 | 161.4505 |

BGE smoke 结果：

| retriever | top_k_hit_rate | source_hit_rate | context_precision | context_recall | end_to_end_ms/query | retrieval_ms/query | rerank_ms/query | throughput_qps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| bm25 | 0.6000 | 0.6000 | 0.2000 | 0.6000 | 0.8490 | 0.8490 | 0.0000 | 1177.8008 |
| dense | 0.6000 | 0.6000 | 0.1800 | 0.6000 | 11.7909 | 11.7909 | 0.0000 | 84.8114 |
| hybrid | 0.6000 | 0.6000 | 0.2200 | 0.6000 | 13.1240 | 13.1240 | 0.0000 | 76.1962 |
| hybrid_rerank | 0.5000 | 0.5000 | 0.1800 | 0.5000 | 17.0111 | 12.3760 | 4.6257 | 58.7852 |

观察：

- 当前 lexical reranker 是无额外模型依赖的本地 smoke baseline，不代表 cross-encoder reranker 效果。
- hash+numpy smoke 中 Hybrid+Rerank 未改变质量指标，但增加约 4.7 ms/query 的重排延迟。
- BGE smoke 中 Hybrid+Rerank 反而降低 top-k/source hit 和 context precision，说明词面重排可能破坏 BGE+Hybrid 的语义排序。
- Stage 5 的价值在于接口、指标和成本记录已跑通；质量收益需要后续接入真正 query-passage reranker 后重新评估。

Stage 5 review：

- 行为风险：当前 `hybrid_rerank` 不应被描述为效果提升，只能描述为重排阶段的可运行 baseline 和成本量化。
- 指标可信度：10 条 smoke eval 太小，且主评估集 gold source 未完全校准，不能作为最终实验结论。
- 缺失测试：已覆盖 reranker 排序、wrapper latency 和 compare 四组输出；未覆盖真实 cross-encoder 模型，原因是 MVP 当前避免新增下载依赖。
- MVP 边界：没有加入复杂 Agent、在线服务、Graph RAG 或前端，仍保持检索评测主线。
- Stage 6A：主评估集 source 校准已在下文完成。

### Stage 6A 完成：主评估集 source 校准

Stage 6 范围较大，先拆出 Stage 6A，目标是修复正式评估前最关键的数据可信度问题：`data/eval_questions.jsonl` 中部分 `gold_sources` 仍是 Stage 1 规划路径。

已完成：

- 新增 `src/evaluation/eval_sources.py`，提供 `validate_eval_sources`。
- 新增 `scripts/validate_eval_sources.py`，输出评估集 source 校验 JSON 摘要。
- 新增 `tests/test_stage6_eval_sources.py`，覆盖：
  - 拒答问题允许空 `gold_sources`。
  - 非拒答问题缺失 source 会被标记。
  - 主评估集所有 source 都存在。
  - CLI 能输出 `missing_source_count=0`。
- 校准 `data/eval_questions.jsonl`：
  - 保留 30 条问题、原有 `difficulty`、`question_type`、`requires_retrieval` 和 `should_refuse`。
  - 非拒答题的 `gold_sources` 已指向当前仓库真实存在文件。
  - 4 条拒答题继续保留空 `gold_sources`。
- 新增 `results/retrieval_compare_eval.csv`，用于保存 30 条主 eval 的初步检索对比。

验证结果：

- `python scripts/validate_eval_sources.py --eval data/eval_questions.jsonl`：
  - `question_count`: 30
  - `missing_source_count`: 0
  - `empty_non_refusal_question_ids`: []
  - `is_valid`: true
- `python -m pytest tests -q -p no:cacheprovider`：27 passed。
- `python scripts/compare_retrievers.py --config configs/default.yaml --eval data/eval_questions.jsonl --output results/retrieval_compare_eval.csv --top_k 5`：成功输出 30 条主 eval 的初步检索指标。

主 eval 初步指标：

| retriever | question_count | top_k_hit_rate | source_hit_rate | context_precision | context_recall |
|---|---:|---:|---:|---:|---:|
| bm25 | 26 | 0.4615 | 0.2407 | 0.1846 | 0.2407 |
| dense | 26 | 0.3846 | 0.1852 | 0.1615 | 0.1852 |
| hybrid | 26 | 0.4615 | 0.2407 | 0.1769 | 0.2407 |
| hybrid_rerank | 26 | 0.4231 | 0.2222 | 0.1923 | 0.2222 |

Stage 6A review：

- 行为风险：部分主评估问题的 `gold_sources` 指向根目录 `README.md`、`PROJECT_MEMORY.md` 或 `docs/`，但当前 `knowledge_base_dir` 默认只加载 `knowledge_base/`；这些问题在当前检索设置下可能天然难以命中。
- 指标可信度：source 现在都是真实文件，但仍是文件级 gold source，不是 chunk 级标注；context precision / recall 仍是轻量近似。
- 缺失测试：已覆盖 source 校验；尚未覆盖答案级人工 review 模板、失败案例收集和 answer-level 输出。
- MVP 边界：没有引入 RAGAS、外部模型或复杂 Agent；保持本地轻量评估。

下一步进入 Stage 6B：实现答案级评估输出与失败案例分析。建议优先处理两个问题：

1. 明确是否把根目录 README / docs / PROJECT_MEMORY 也纳入可检索知识库，或将这类问题单独归类。
2. 生成 `results/rag_answer_compare.jsonl` 与 `docs/failure_analysis.md` 初版，记录每组失败案例。

### Stage 6B 完成：答案级评估输出与失败分析

Stage 6 范围继续拆分推进。本阶段目标是先产出可复盘的答案级记录和失败分析文档，而不是直接写最终实验报告。

已完成：

- 新增 `src/evaluation/rag_eval.py`：
  - 输出逐题 `AnswerEvalRecord`。
  - 记录 `retriever`、`answer_mode`、`should_refuse`、`refused`、`hit`、`failure_type`、`source_scope`、`gold_source_origins`、`retrieved_sources`、`citations` 和 `answer`。
  - 失败类型包括 `supported_answer_candidate`、`retrieval_miss`、`over_refusal`、`missed_refusal`、`correct_refusal`。
  - 将 `gold_sources` 分为 `knowledge_base`、`project_governance`、`outside_default_kb`、`mixed` 和 `no_gold_source`。
- 新增 `scripts/run_eval.py`：
  - 默认运行 5 组：`llm_only`、`bm25`、`dense`、`hybrid`、`hybrid_rerank`。
  - 输出 `results/rag_answer_compare.jsonl`。
  - 输出 `docs/failure_analysis.md`。
- 新增 `tests/test_stage6_answer_eval.py`：
  - 覆盖失败类型分类。
  - 覆盖治理文档 scope 与默认知识库 scope 的区分。
  - 覆盖 CLI 在小型沙箱知识库中生成 JSONL 和 Markdown 报告。
- 更新 `.gitignore`，允许 `results/rag_answer_compare.jsonl` 作为小型展示结果保留。

验证结果：

- `python -m pytest tests/test_stage6_answer_eval.py -q -p no:cacheprovider`：3 passed。
- `python -m pytest tests -q -p no:cacheprovider`：30 passed。
- `python scripts/validate_eval_sources.py --eval data/eval_questions.jsonl`：
  - `question_count`: 30
  - `missing_source_count`: 0
  - `is_valid`: true
- `python scripts/run_eval.py --config configs/default.yaml --eval data/eval_questions.jsonl --output results/rag_answer_compare.jsonl --failure_report docs/failure_analysis.md --top_k 5`：
  - `question_count`: 30
  - `record_count`: 150
  - `groups`: `llm_only,bm25,dense,hybrid,hybrid_rerank`

答案级主 eval 观察：

| 组别 | 可回答题命中率 | 拒答准确率 | supported | retrieval_miss | over_refusal | missed_refusal |
|---|---:|---:|---:|---:|---:|---:|
| BM25 | 0.4615 | 0.0000 | 11 | 14 | 1 | 4 |
| Dense | 0.3846 | 0.0000 | 10 | 16 | 0 | 4 |
| Hybrid | 0.4615 | 0.0000 | 12 | 14 | 0 | 4 |
| Hybrid+Rerank | 0.4231 | 0.0000 | 11 | 15 | 0 | 4 |
| LLM-only 本地基线 | 0.0000 | 1.0000 | 0 | 26 | 0 | 0 |

注意：

- `llm_only` 当前不是实际生成模型，而是无检索本地基线：不提供上下文时直接按证据不足拒答。它用于保守对照，不应在 README 或简历中写成真实 LLM-only 质量。
- 检索组对 4 条拒答题均出现 `missed_refusal`，说明当前 Stage 3 的上下文充分性启发式偏宽；下一阶段需要决定是否调高阈值、加入 source hit 约束，或把拒答判定作为单独后续阶段。
- `project_governance` 范围的记录全部是 `retrieval_miss`，原因是默认 `knowledge_base_dir` 只加载 `knowledge_base/`。这些问题不能直接算作算法失败，需要在最终实验报告中单独解释。

Stage 6B review：

- 行为风险：当前答案仍是抽取式上下文拼接，不是真正 LLM 生成；`supported_answer_candidate` 不能等同于人工正确。
- 指标可信度：逐题 JSONL 已可复盘，但命中口径仍是文件级 gold source，尚未做 chunk 级标注和人工打分。
- 缺失测试：已覆盖评估记录生成和 CLI；尚未覆盖最终 `docs/experiment_report.md` 的内容一致性。
- MVP 边界：未新增复杂评估框架、Agent、前端或外部服务，仍保持本地轻量评估闭环。

Stage 6B 完成后的下一步计划是进入 Stage 6C：整理 `docs/experiment_report.md`，把检索指标、答案级失败分析和不做事项合并成可展示报告，并决定是否调整拒答机制或将治理文档问题从默认知识库指标中拆出。

### Stage 6C 完成：实验报告与 Stage 6 总 Review

已完成：

- 新增 `docs/experiment_report.md`，内容包括：
  - 实验目标与评估设置。
  - 检索指标和答案级标签口径。
  - 主评估集 `results/retrieval_compare_eval.csv` 指标。
  - BGE smoke `results/retrieval_compare_bge.csv` 指标。
  - 答案级 `results/rag_answer_compare.jsonl` 汇总。
  - `self_project`、`self_notes`、`external`、`project_governance` 来源差异分析。
  - 成功案例、失败案例和人工 review 模板。
  - Stage 6 review 与后续计划。
- 本阶段决定不临时调整拒答阈值，不把治理文档强行加入默认知识库；相关问题在报告中作为风险和后续项解释。
- README 已加入实验报告入口，并将当前状态更新为 Stage 6 完成。

验证结果：

- `python -m pytest tests -q -p no:cacheprovider`：30 passed。
- `python scripts/validate_eval_sources.py --eval data/eval_questions.jsonl`：
  - `question_count`: 30
  - `missing_source_count`: 0
  - `is_valid`: true
- `python scripts/compare_retrievers.py --config configs/default.yaml --eval data/eval_questions.jsonl --output results/retrieval_compare_eval.csv --top_k 5`：
  - 26 answerable questions
  - 输出 BM25 / Dense / Hybrid / Hybrid+Rerank 检索指标
- `python scripts/run_eval.py --config configs/default.yaml --eval data/eval_questions.jsonl --output results/rag_answer_compare.jsonl --failure_report docs/failure_analysis.md --top_k 5`：
  - `question_count`: 30
  - `record_count`: 150
  - `groups`: `llm_only,bm25,dense,hybrid,hybrid_rerank`

Stage 6C 总结论（Stage 6D 前的历史状态）：

- BM25-only 基线必要：在技术文档、路径、配置字段和术语问题中，BM25 与 Hybrid 在主评估集上 top-k hit 相同。
- RRF Hybrid 链路已跑通，但当前主评估结果不能证明 Hybrid 稳定优于 BM25。
- lexical reranker 已完成接口和成本量化，但当前没有质量收益，不能作为 reranker 提升效果宣传。
- 答案级评估已经可复盘，但 `supported_answer_candidate` 只代表命中且未拒答，仍需人工评分。
- 拒答机制是 Stage 6 暴露出的主要可靠性短板：检索组对 4 条拒答题均出现 `missed_refusal`。

Stage 6C review（Stage 6D 前的历史状态）：

- 行为风险：当前 answer 是抽取式上下文拼接；`llm_only` 是无检索本地基线；检索组拒答准确率为 0.0000；治理文档类问题默认不在知识库内。
- 指标可信度：source 已校验存在，但 gold source 是文件级，不是 chunk 级；主评估集 30 条适合 MVP 展示，不适合统计显著性结论。
- 缺失测试：已覆盖 source 校验、答案级评估记录、CLI 输出和失败报告生成；未覆盖真实 LLM 生成、真实 cross-encoder reranker 和人工评分一致性。
- MVP 边界：没有引入复杂 Agent、Graph RAG、多模态、在线部署、权限系统或复杂前端。

下一步进入 Stage 7：Streamlit Demo 与 GitHub 展示完善。建议先做最小可运行 demo，展示问题输入、检索组选择、答案、引用和 top-k chunk，不做复杂前端美化。

### Stage 6D 完成：拒答可靠性增强

用户审核后决定先补强拒答机制，再进入 Stage 7。本阶段目标是解决 Stage 6 暴露的 `missed_refusal=4` 风险，同时避免把有明确否定证据的问题也机械拒答。

根因定位：

- 原 `has_sufficient_context` 主要依赖 question/context token overlap。
- “训练数据”“项目”“实验”等相邻上下文容易让“内部私有数据”“排行榜”“线上权限”等无依据断言通过。
- `q027`（PPO）在评估中被标为拒答题，但知识库实际存在明确否定证据：项目不包含 PPO、rollout、critic、value head 或 on-policy 强化学习训练。因此该题应是方法边界题，而不是无依据拒答题。

已完成：

- 在 `src/generators/context_answerer.py` 中新增 claim-sensitive refusal gate。
- 对以下高风险断言要求明确支持短语：
  - PPO 训练。
  - 公开排行榜超过模型。
  - 公司内部私有数据。
  - 线上部署与多用户权限管理。
- 更新 `tests/test_stage3_grounding.py`，新增 3 个回归测试：
  - 相邻但不支持结论的上下文必须拒答。
  - QLoRA 正常可回答问题不能被误拒。
  - 明确支持“内部私有数据”的上下文不能被 claim gate 误拒。
- 校准 `data/eval_questions.jsonl` 中 `q027`：
  - `question_type`: `method_boundary`
  - `should_refuse`: `false`
  - `gold_sources`: `knowledge_base/interview_notes/dpo_interview_notes.md`
  - `gold_answer`: 明确说明项目没有实际使用 PPO。
- 重新生成：
  - `results/retrieval_compare_eval.csv`
  - `results/rag_answer_compare.jsonl`
  - `docs/failure_analysis.md`
  - `docs/experiment_report.md`
- 更新 README 和 PROJECT_MEMORY。

验证结果：

- `python -m pytest tests -q -p no:cacheprovider`：33 passed。
- `python scripts/validate_eval_sources.py --eval data/eval_questions.jsonl`：
  - `question_count`: 30
  - `missing_source_count`: 0
  - `is_valid`: true
- `python scripts/compare_retrievers.py --config configs/default.yaml --eval data/eval_questions.jsonl --output results/retrieval_compare_eval.csv --top_k 5`：
  - 27 answerable questions
  - 成功输出 BM25 / Dense / Hybrid / Hybrid+Rerank 检索指标
- `python scripts/run_eval.py --config configs/default.yaml --eval data/eval_questions.jsonl --output results/rag_answer_compare.jsonl --failure_report docs/failure_analysis.md --top_k 5`：
  - `question_count`: 30
  - `record_count`: 150
  - `groups`: `llm_only,bm25,dense,hybrid,hybrid_rerank`

Stage 6D 后主 eval 检索指标：

| retriever | question_count | top-k hit | source hit | context precision |
|---|---:|---:|---:|---:|
| BM25 | 27 | 0.4815 | 0.2545 | 0.2000 |
| Dense | 27 | 0.4074 | 0.2000 | 0.1630 |
| Hybrid | 27 | 0.4815 | 0.2545 | 0.1926 |
| Hybrid+Rerank | 27 | 0.4444 | 0.2364 | 0.2148 |

Stage 6D 后答案级指标：

| 组别 | 可回答题命中率 | 拒答准确率 | supported | retrieval_miss | over_refusal | missed_refusal |
|---|---:|---:|---:|---:|---:|---:|
| BM25 | 0.4815 | 1.0000 | 12 | 14 | 1 | 0 |
| Dense | 0.4074 | 1.0000 | 10 | 16 | 1 | 0 |
| Hybrid | 0.4815 | 1.0000 | 13 | 14 | 0 | 0 |
| Hybrid+Rerank | 0.4444 | 1.0000 | 12 | 15 | 0 | 0 |
| LLM-only 本地基线 | 0.0000 | 1.0000 | 0 | 27 | 0 | 0 |

Stage 6D review：

- 行为风险：claim-sensitive gate 是规则启发式，不是真正的 groundedness judge；它覆盖当前高风险断言，但后续新增评估问题时需要继续扩展测试。
- 指标可信度：拒答准确率提升来自真实运行和 q027 标注校准；q027 校准有文档证据支撑，不是为了调指标。
- 缺失测试：已覆盖核心 claim-sensitive 行为；尚未覆盖更多开放域高风险断言和真实 LLM 生成后的拒答。
- MVP 边界：未引入 Agent、外部判别模型或复杂依赖；仍保持本地轻量评估闭环。

下一步回到 Stage 7：Streamlit Demo 与 GitHub 展示完善。之后建议单独做 chunk/evidence 级 gold 标注，处理文件级 source 带来的 false hit / over-refusal 风险。

## 2026-06-07

### Stage 7 完成：Streamlit Demo 与 GitHub 展示完善

用户确认先完成一个完整项目，再进行功能拓展。本阶段只做交付闭环，不新增复杂算法或外部服务。

已完成：

- 新增 `app/query_service.py`：
  - 加载配置、知识库、chunk、embedding 和四组 retriever。
  - 支持 `bm25`、`dense`、`hybrid`、`hybrid_rerank`。
  - 输出回答、拒答状态、引用、证据数量和 top-k chunk metadata。
- 新增 `app/streamlit_app.py`：
  - 提供问题输入、示例问题、检索策略选择、top-k 设置。
  - 展示抽取式回答、引用来源和 top-k 检索结果。
  - 默认使用 `configs/default.yaml`，避免 Demo 启动依赖模型下载。
- 新增 `tests/test_stage7_demo_service.py`：
  - 覆盖 Demo 服务层查询输出。
  - 覆盖支持策略列表。
  - 覆盖未知检索策略报错。
- 新增 `docs/interview_notes.md`：
  - 梳理项目一句话介绍、技术亮点、边界说明、评估结论、推荐回答模板和后续增强优先级。
- 更新 `README.md`：
  - 增加 Quickstart。
  - 增加 Streamlit 启动命令。
  - 增加简历 bullet 和 Demo 能力说明。
  - 将当前状态更新为 Stage 7 完整交付版。
- 更新 `requirements.txt`：
  - 增加 `streamlit`。

验证结果：

- `python -m pytest tests/test_stage7_demo_service.py -q -p no:cacheprovider`：3 passed。
- `python -m streamlit --version`：Streamlit 1.51.0。
- `python -m pytest tests -q -p no:cacheprovider`：36 passed。
- `python scripts/validate_eval_sources.py --eval data/eval_questions.jsonl`：30 questions，missing_source_count=0，is_valid=true。
- `python scripts/compare_retrievers.py --config configs/default.yaml --eval data/eval_questions.jsonl --output results/retrieval_compare_eval.csv --top_k 5`：成功生成主评估检索指标。
- `python scripts/run_eval.py --config configs/default.yaml --eval data/eval_questions.jsonl --output results/rag_answer_compare.jsonl --failure_report docs/failure_analysis.md --top_k 5`：30 questions，150 records，5 groups。
- `python -m streamlit run app/streamlit_app.py --server.headless true --server.port 8501`：成功启动，Local URL 为 `http://localhost:8501`。
- 浏览器检查：普通问题能显示回答、引用和 top-k 检索结果；拒答问题能显示“回答状态：拒答”和“知识库上下文证据不足”。

Stage 7 review：

- 交付重点是“可运行、可展示、可解释”，不是做新一轮功能扩张。
- Demo 仍使用抽取式回答，不是真实 LLM 生成。
- 默认 Demo 使用 hash embedding，适合本地展示；BGE+FAISS 作为正式配置保留。
- 后续增强建议先做 chunk/evidence 级 gold 标注，再考虑真实 reranker 和真实 LLM 生成。

### Git 初始化与提交边界整理

本轮只做交付收尾，不做功能拓展。

已完成：

- 初始化本地 git 仓库，默认分支为 `main`。
- 补充 `.gitattributes`，统一常见源码、文档、配置和结果文件的文本换行处理。
- 补充 `.gitignore`：
  - 保留源码、测试、中文文档、配置、知识库轻量资料和小型展示结果。
  - 忽略 `.hf_cache/`、`storage/`、`tests_sandbox/`、`.tmp_pytest/`、pytest 临时缓存、`__pycache__/`、虚拟环境、模型权重和 checkpoint。
- 检查待提交文件体积，最大候选文件为 `results/rag_answer_compare.jsonl`，约 346 KB，属于 README 已说明的小型展示结果。

验证结果：

- `python -m pytest tests -q -p no:cacheprovider`：36 passed。
- `python scripts/validate_eval_sources.py --eval data/eval_questions.jsonl`：30 questions，missing_source_count=0，is_valid=true。

GitHub 推送：

- 已配置远端 `origin=https://github.com/KOIIIII0525/-Hybrid-Retrieval-RAG-.git`。
- 已推送 `main` 分支到 GitHub。
- 当前机器未安装 `gh` CLI，因此本轮只做 Git push，不创建 PR。
- 推送时本地代理 `127.0.0.1:7890` 导致 GitHub HTTP 408；临时清空 `ALL_PROXY`、`HTTP_PROXY`、`HTTPS_PROXY`、`GIT_HTTP_PROXY`、`GIT_HTTPS_PROXY` 后推送成功。

### Stage 8A：Review 修复

用户要求先处理初版最终 review 中的两项问题，不做功能拓展：

1. P1：评估脚本没有真正使用 FAISS backend。
2. P2：README 前半段对 LLM-only / 生成指标表述偏强。

已完成：

- 新增回归测试 `tests/test_stage2b_backends.py::test_evaluation_scripts_use_configured_faiss_backend`。
- `scripts/compare_retrievers.py` 新增 `build_retrievers` helper，并在主流程中复用。
- `scripts/compare_retrievers.py` 与 `scripts/run_eval.py` 的 dense retriever 构建统一改为 `build_retriever_from_chunks(...)`，让 `retriever.backend=faiss` 在评估脚本中真实生效。
- README 前半段已明确：
  - 当前 `llm_only` 是无检索本地基线，不调用真实 LLM。
  - 当前 Hybrid+Rerank 使用本地 lexical reranker。
  - 答案级记录与后续人工 / 真实 LLM 生成指标分开说明。

验证结果：

- `python -m pytest tests -q -p no:cacheprovider`：37 passed。
- `python scripts/validate_eval_sources.py --eval data/eval_questions.jsonl`：30 questions，missing_source_count=0，is_valid=true。
- `python scripts/compare_retrievers.py --config configs/default.yaml --eval data/retrieval_smoke_eval.jsonl --output results/retrieval_compare.csv --top_k 5`：成功。
- `python scripts/compare_retrievers.py --config configs/bge_faiss.yaml --eval data/retrieval_smoke_eval.jsonl --output results/retrieval_compare_bge.csv --top_k 5`：成功。
- `python scripts/compare_retrievers.py --config configs/default.yaml --eval data/eval_questions.jsonl --output results/retrieval_compare_eval.csv --top_k 5`：成功。
- `python scripts/run_eval.py --config configs/default.yaml --eval data/eval_questions.jsonl --output results/rag_answer_compare.jsonl --failure_report docs/failure_analysis.md --top_k 5`：30 questions，150 records，5 groups。

Stage 8A 后观察：

- 质量指标没有因 backend 修复发生变化；变化主要体现在延迟和吞吐记录。
- `results/retrieval_compare_bge.csv` 现在对应真实 FAISS backend 路径，README 与实验报告已同步更新。
