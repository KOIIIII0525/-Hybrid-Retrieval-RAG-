# 项目记忆

## 当前状态

- 当前阶段：Stage 7 已完成，项目进入完整交付版。已完成 Streamlit Demo、GitHub README 展示完善、面试讲解文档，并保留 Stage 6D 生成的 `docs/experiment_report.md`、`docs/failure_analysis.md`、`results/retrieval_compare_eval.csv` 和 `results/rag_answer_compare.jsonl`。
- 仓库状态：已初始化为本地 git 仓库，默认分支为 `main`，并已推送到 GitHub：`https://github.com/KOIIIII0525/-Hybrid-Retrieval-RAG-.git`。提交边界已整理：提交源码、文档、配置、知识库轻量资料、小型评估结果；忽略 `.hf_cache/`、`storage/`、`tests_sandbox/`、`__pycache__/`、pytest 临时缓存、模型权重和 checkpoint。
- 最近更新：2026-06-07。
- 文档语言约定：项目文档默认使用中文。

## 项目目标

围绕用户之前完成的 Qwen2.5 QLoRA/DPO 后训练项目，构建一个本地可复现的 RAG 检索评测系统。系统重点不是做普通问答产品，而是比较不同检索策略在技术知识库上的效果，并生成有引用、有拒答、有评估报告的实验闭环。

## 项目名称

中文简历标题：

**基于 Hybrid Retrieval 的大模型后训练知识库 RAG 评测系统**

英文展示标题：

**Hybrid RAG Evaluation System for a Post-Training Knowledge Base**

## 用户背景

用户已完成一个轻量级大模型后训练项目：

- 基座模型：Qwen2.5-0.5B-Instruct。
- 数据：BELLE 中文指令数据子集。
- 硬件约束：RTX 3060 Laptop，6GB 显存。
- 实验内容：QLoRA 指令微调、小规模 DPO 偏好对齐、推理对比、自动评估和人工样例分析。
- 技术栈：Qwen2.5、Transformers、PEFT、LoRA、QLoRA、TRL、DPO、bitsandbytes、ROUGE-L、perplexity、JSONL、Python、PyTorch。

这个 RAG 项目用于丰富简历，不应抢走主项目的位置。

## 已采纳的 Review 反馈

- 实验组从 4 组扩展为 5 组：LLM-only、BM25-only、Dense、Hybrid、Hybrid+Rerank。
- 评估问题需要加入 `difficulty` 字段，区分原文匹配、改写型、多跳推理。
- 知识库主体仍来自用户后训练项目，但需要混入少量 external 内容，并在 metadata 中标记来源。
- Stage 5 reranker 评估需要明确延迟和吞吐指标，而不是只写“质量和延迟对比”。
- 模型选型要考虑 6GB 显存：优先 bge-small-zh / bge-base-zh，生成模型优先 Qwen2.5-0.5B-Instruct 4bit，API 模式作为备选。

## 关键技术决策

- 不做普通 PDF ChatBot。
- 不做复杂 Agent 系统。
- 项目重点是检索策略对比与评估闭环。
- 知识库主体来自用户的 QLoRA/DPO 项目，这是 eval-first 的 Cranfield-style 评测设计，不包装成真实未知知识问答。
- 第一版 Dense retrieval 使用 FAISS，因为它本地、轻量、可复现。
- 加入 BM25，因为代码、配置字段、路径、函数名、技术术语往往需要精确匹配。
- Hybrid retrieval 第一版使用 RRF，避免直接融合 dense 与 BM25 原始分数造成尺度问题。
- Reranker 有价值，但在 Dense 与 Hybrid 跑通后再接入。
- RAGAS 有价值，但不作为 MVP 阻塞项，先用自定义检索指标和人工评估。

## 计划中的 MVP

MVP 必须包含：

- `knowledge_base/` 目录，用于放项目文档、代码、配置、实验结果、面试笔记、论文笔记和少量 external 内容。
- Markdown、Python、YAML、JSON、JSONL loader。
- chunk 切分与 metadata 保存。
- BGE embedding + FAISS dense retrieval。
- BM25-only sparse retrieval。
- Dense + BM25 的 RRF Hybrid retrieval。
- 基于上下文的 prompt、引用溯源和拒答机制。
- 固定评估问题集，规模 20-30 条。
- 5 组对比：LLM-only、BM25-only、Dense RAG、Hybrid RAG、Hybrid + Rerank。
- README、实验报告和失败案例分析。

MVP 不包含：

- Graph RAG。
- 复杂 Agent。
- 重型前端。
- 在线部署。
- 权限系统。
- 大规模 PDF 解析。

## 新对话接管说明

新对话恢复项目时，请按顺序阅读：

1. `AGENTS.md`
2. 本文件
3. `docs/stage_plan.md`
4. `docs/progress_log.md`
5. `docs/decisions.md`

然后从本文件记录的当前阶段继续。

## 下一步

功能拓展暂缓。后续增强优先级为 chunk/evidence 级 gold 标注、真实 cross-encoder reranker、真实 LLM 生成和更大评估集。

## Stage 8A：Review 修复

本阶段只处理初版最终 review 中的两项可信度问题，不做功能拓展：

- P1：`scripts/compare_retrievers.py` 与 `scripts/run_eval.py` 统一使用 `src.retrievers.factory.build_retriever_from_chunks` 构建 dense retriever，确保 `configs/bge_faiss.yaml` 中的 `retriever.backend=faiss` 在评估脚本里真实生效。
- P2：收紧 README 前半段的 LLM-only 和生成指标表述，明确当前 `llm_only` 是无检索本地基线，不是实际大模型生成；答案级记录与后续人工/真实 LLM 指标分开说明。

新增测试：

- `tests/test_stage2b_backends.py::test_evaluation_scripts_use_configured_faiss_backend`

验证结果：

- `python -m pytest tests -q -p no:cacheprovider`：37 passed。
- `python scripts/validate_eval_sources.py --eval data/eval_questions.jsonl`：30 questions，missing_source_count=0，is_valid=true。
- `python scripts/compare_retrievers.py --config configs/default.yaml --eval data/retrieval_smoke_eval.jsonl --output results/retrieval_compare.csv --top_k 5`：成功。
- `python scripts/compare_retrievers.py --config configs/bge_faiss.yaml --eval data/retrieval_smoke_eval.jsonl --output results/retrieval_compare_bge.csv --top_k 5`：成功，当前评估脚本已按配置走 FAISS backend。
- `python scripts/compare_retrievers.py --config configs/default.yaml --eval data/eval_questions.jsonl --output results/retrieval_compare_eval.csv --top_k 5`：成功。
- `python scripts/run_eval.py --config configs/default.yaml --eval data/eval_questions.jsonl --output results/rag_answer_compare.jsonl --failure_report docs/failure_analysis.md --top_k 5`：30 questions，150 records，5 groups。

Stage 1 已完成以下准备：

- 创建 `knowledge_base/` 目录结构。
- 创建 `docs/metadata_schema.md`。
- 创建 `data/eval_questions.jsonl`，共 30 条问题。
- 评估问题覆盖概念、复现、代码理解、配置解释、实验分析、方法对比、拒答和定位类问题。
- 每道题都包含 `difficulty` 字段。
- 当前知识库目录中只有 `.gitkeep` 占位文件，尚未导入真实前置项目资料。

随后已从 `D:\100programs\LLaMA2_model` 导入真实知识库资料：

- 项目文档与实验文档：`knowledge_base/project_docs/`
- 训练、推理、评估脚本：`knowledge_base/code_repo/scripts/`
- 核心工具源码：`knowledge_base/code_repo/src/`
- 测试文件：`knowledge_base/code_repo/tests/`
- 配置文件：`knowledge_base/configs/`
- 小型指标摘要：`knowledge_base/results/`
- 面试知识梳理：`knowledge_base/interview_notes/dpo_interview_notes.md`
- external 对照笔记：`knowledge_base/external_refs/`

Stage 2A 已完成：

- `src/loaders/file_loader.py`
- `src/splitters/text_splitter.py`
- `src/embeddings/hash_embedding.py`
- `src/retrievers/dense.py`
- `scripts/build_index.py`
- `scripts/run_query.py`
- `configs/default.yaml`
- 单元测试与脚本集成测试。

Stage 2B 已完成：

- 安装并验证 `faiss-cpu` 与 `sentence-transformers`。
- 新增 `src/embeddings/bge_embedding.py`。
- 新增 `src/embeddings/factory.py`。
- 新增 `src/retrievers/faiss_dense.py`。
- 新增 `src/retrievers/factory.py`。
- 新增 `src/config.py`，支持从配置中设置 `HF_HOME`。
- 新增 `configs/bge_faiss.yaml`。
- 更新 `scripts/build_index.py` 和 `scripts/run_query.py`，支持 `embedding.provider` 与 `retriever.backend` 配置。
- BGE 模型缓存放在 `.hf_cache/`，该目录已加入 `.gitignore`。

验证结果：

- `python -m pytest tests/test_stage2b_backends.py tests/test_stage2_pipeline.py tests/test_stage2_scripts.py -q -p no:cacheprovider`：10 passed。
- `python scripts/build_index.py --config configs/default.yaml`：hash+numpy fallback 成功。
- `python scripts/build_index.py --config configs/bge_faiss.yaml`：55 documents，363 chunks，BGE+FAISS 成功。
- `python scripts/run_query.py --config configs/bge_faiss.yaml --question "QLoRA 和 DPO 项目做了哪些实验？" --top_k 2`：返回 BGE+FAISS 检索结果和引用路径。

Stage 3 已完成：

- 新增 `src/utils/citations.py`，统一输出 `[rank] chunk_id (lines start-end)` 引用格式。
- 新增 `src/generators/context_answerer.py`，基于检索结果构造 grounded answer。
- 新增 `src/generators/prompts.py`，记录后续接入 LLM 时使用的基于证据回答 prompt 模板。
- `scripts/run_query.py` 现在输出 `answer`、`refused`、`citations`、`evidence_count` 和原始 `results`。
- `configs/default.yaml` 与 `configs/bge_faiss.yaml` 新增 `answerer.max_evidence_chunks` 与 `answerer.min_overlap`。

验证结果：

- `python -m pytest tests -q -p no:cacheprovider`：15 passed。
- `python scripts/build_index.py --config configs/default.yaml`：55 documents，363 chunks，hash+numpy 成功。
- `python scripts/run_query.py --config configs/default.yaml --question "QLoRA 和 DPO 项目做了哪些实验？" --top_k 3`：返回引用与 `refused=false`。
- `python scripts/run_query.py --config configs/default.yaml --question "项目是否接入 Kubernetes 集群调度？" --top_k 3`：返回拒答与 `refused=true`。
- `python scripts/build_index.py --config configs/bge_faiss.yaml`：55 documents，363 chunks，BGE+FAISS 成功。
- `python scripts/run_query.py --config configs/bge_faiss.yaml --question "QLoRA 和 DPO 项目做了哪些实验？" --top_k 2`：返回正式 Dense 检索引用与 `refused=false`。
- `python scripts/run_query.py --config configs/bge_faiss.yaml --question "项目是否接入 Kubernetes 集群调度？" --top_k 3`：返回拒答与 `refused=true`。

注意：当前 `run_query.py` 的 answer 仍是基于检索上下文的抽取式组装，不是真正 LLM 生成。Stage 4：BM25-only、Dense 与 RRF Hybrid 检索对比已在下文完成。

Stage 4 已完成：

- 新增 `src/retrievers/bm25.py`，实现本地 BM25 retriever 和面向中文 / 技术标识符的 tokenization。
- 新增 `src/retrievers/hybrid.py`，实现 Dense + BM25 的 Reciprocal Rank Fusion。
- 新增 `scripts/compare_retrievers.py`，在同一问题集上输出 BM25、Dense、Hybrid 的检索指标。
- 新增 `data/retrieval_smoke_eval.jsonl`，作为已校准到当前真实知识库路径的小型 Stage 4 smoke eval 集；原 `data/eval_questions.jsonl` 保留为主评估集，但其中部分 `gold_sources` 仍是 Stage 1 规划路径，后续 Stage 6 前需要校准。
- 新增 `results/retrieval_compare.csv` 与 `results/retrieval_compare_bge.csv`，作为小型可展示对比结果；`.gitignore` 已允许 `results/retrieval_compare*.csv` 进入版本管理。
- `configs/default.yaml` 与 `configs/bge_faiss.yaml` 新增 `hybrid.rrf_k` 和 `hybrid.candidate_k`。

验证结果：

- `python -m pytest tests -q -p no:cacheprovider`：20 passed。
- `python scripts/compare_retrievers.py --config configs/default.yaml --eval data/retrieval_smoke_eval.jsonl --output results/retrieval_compare.csv --top_k 5`：10 questions，输出 BM25/Dense/Hybrid 三组指标。
- `python scripts/compare_retrievers.py --config configs/bge_faiss.yaml --eval data/retrieval_smoke_eval.jsonl --output results/retrieval_compare_bge.csv --top_k 5`：10 questions，输出 BGE embedding 下的三组指标。

Stage 4 观察：

- hash+numpy smoke：BM25 top-k/source hit 为 0.6000，Dense 为 0.4000，Hybrid 为 0.4000。
- BGE smoke：BM25、Dense、Hybrid top-k/source hit 均为 0.6000；Hybrid context precision 为 0.2200，略高于 BM25 的 0.2000 和 Dense 的 0.1800。
- 结论需要保守表达：在当前 10 条 smoke eval 中，Hybrid 没有全面超过 BM25；BM25-only 基线证明技术标识符和配置字段问题中稀疏检索很重要。

Stage 5 已完成：

- 新增 `src/rerankers/lexical.py`，实现轻量 lexical reranker 和 `RerankedRetriever` wrapper。
- 新增 `src/rerankers/factory.py`，支持从 config 构建 reranker。
- 更新 `scripts/compare_retrievers.py`，新增 `hybrid_rerank` 实验组。
- 对比 CSV 新增 `end_to_end_ms_per_query`、`retrieval_ms_per_query`、`rerank_ms_per_query` 和 `throughput_qps`。
- `configs/default.yaml` 与 `configs/bge_faiss.yaml` 新增 `reranker.provider=lexical` 和 `reranker.candidate_k=20`。

验证结果：

- `python -m pytest tests -q -p no:cacheprovider`：23 passed。
- `python scripts/compare_retrievers.py --config configs/default.yaml --eval data/retrieval_smoke_eval.jsonl --output results/retrieval_compare.csv --top_k 5`：成功输出 BM25/Dense/Hybrid/Hybrid+Rerank 四组指标。
- `python scripts/compare_retrievers.py --config configs/bge_faiss.yaml --eval data/retrieval_smoke_eval.jsonl --output results/retrieval_compare_bge.csv --top_k 5`：成功输出 BGE embedding 下四组指标。

Stage 5 观察：

- hash+numpy smoke：Hybrid+Rerank top-k/source hit 为 0.4000，context precision 为 0.1600，未优于 Hybrid；rerank 延迟约 4.6898 ms/query，吞吐约 161.4505 queries/sec。
- BGE smoke：Hybrid+Rerank top-k/source hit 为 0.5000，context precision 为 0.1800，低于 Hybrid 的 0.6000 / 0.2200；rerank 延迟约 4.6257 ms/query，吞吐约 58.7852 queries/sec。
- 结论必须保守：当前 lexical reranker 只作为本地可解释 smoke baseline，不代表 cross-encoder reranker 效果。它证明了重排阶段的接口、指标和成本记录已经跑通，但质量收益需要后续接入真正 query-passage reranker 后再评估。

Stage 5 review：

- 行为风险：`hybrid_rerank` 可能降低检索指标，因此 README 和报告不能写成“reranker 提升效果”，只能写成“已量化重排收益与成本”。
- 指标可信度：当前仅 10 条 smoke eval，且 reranker 是 lexical baseline，不能作为最终实验结论。
- 测试覆盖：已覆盖 reranker 排序、wrapper latency、compare 脚本四组输出；未覆盖真实 cross-encoder，因为 MVP 当前不下载新模型。
- MVP 边界：未加入复杂 Agent、Graph RAG、前端或新服务，仍聚焦检索评测。

Stage 6A 已完成：

- 新增 `src/evaluation/eval_sources.py`，用于校验评估集 `gold_sources` 是否存在。
- 新增 `scripts/validate_eval_sources.py`，输出 source 校验 JSON 摘要。
- 新增 `tests/test_stage6_eval_sources.py`，覆盖拒答题空 source、非拒答题缺失 source、主评估集校验和 CLI 输出。
- 校准 `data/eval_questions.jsonl`：30 条问题保留，非拒答题的 `gold_sources` 已指向当前仓库真实存在文件；4 条拒答题保留空 `gold_sources`。
- 新增 `results/retrieval_compare_eval.csv`，使用校准后的 30 条主评估集跑默认 hash+numpy 检索对比。

验证结果：

- `python scripts/validate_eval_sources.py --eval data/eval_questions.jsonl`：30 questions，missing_source_count=0，is_valid=true。
- `python -m pytest tests -q -p no:cacheprovider`：27 passed。
- `python scripts/compare_retrievers.py --config configs/default.yaml --eval data/eval_questions.jsonl --output results/retrieval_compare_eval.csv --top_k 5`：30 questions，成功输出主 eval 初步检索指标。

主 eval 初步指标：

- BM25：top-k hit 0.4615，source hit 0.2407，context precision 0.1846。
- Dense hash：top-k hit 0.3846，source hit 0.1852，context precision 0.1615。
- Hybrid：top-k hit 0.4615，source hit 0.2407，context precision 0.1769。
- Hybrid+Rerank：top-k hit 0.4231，source hit 0.2222，context precision 0.1923。

Stage 6A review：

- 行为风险：部分 `gold_sources` 指向根目录 README / docs，而当前 `knowledge_base_dir` 只加载 `knowledge_base/`，因此主 eval 指标仍可能低估这些问题的检索效果；Stage 6B 需要明确是否把项目治理文档纳入知识库，或单独解释这类问题。
- 指标可信度：source 已真实存在，但 gold source 粒度仍是文件级，不是 chunk 级；context precision / recall 仍是轻量近似指标。
- 测试覆盖：已覆盖 source 校验逻辑和 CLI；尚未覆盖答案级人工 review 模板与失败案例收集。
- MVP 边界：没有新增外部依赖或复杂评估框架，仍使用本地自定义指标。

Stage 6B 已完成：

- 新增 `src/evaluation/rag_eval.py`，实现答案级评估记录、失败类型分类、source scope / source origin 归类和 Markdown 失败报告生成。
- 新增 `scripts/run_eval.py`，默认输出 5 组记录：`llm_only`、`bm25`、`dense`、`hybrid`、`hybrid_rerank`。
- 新增 `tests/test_stage6_answer_eval.py`，覆盖失败类型分类、治理文档 scope 归类和 CLI 产物生成。
- 新增 `results/rag_answer_compare.jsonl`，保存 30 条主评估集 × 5 组 = 150 条答案级记录。
- 新增 `docs/failure_analysis.md`，按实验组、资料范围和来源类型汇总失败。
- 更新 `.gitignore`，允许小型展示产物 `results/rag_answer_compare.jsonl` 纳入版本管理。

Stage 6B 验证结果：

- `python -m pytest tests/test_stage6_answer_eval.py -q -p no:cacheprovider`：3 passed。
- `python -m pytest tests -q -p no:cacheprovider`：30 passed。
- `python scripts/validate_eval_sources.py --eval data/eval_questions.jsonl`：30 questions，missing_source_count=0，is_valid=true。
- `python scripts/run_eval.py --config configs/default.yaml --eval data/eval_questions.jsonl --output results/rag_answer_compare.jsonl --failure_report docs/failure_analysis.md --top_k 5`：30 questions，150 records，5 groups。

Stage 6B 观察（Stage 6D 前的历史状态）：

- `llm_only` 是无检索本地基线，不调用真实 LLM；它对 4 条拒答题全部正确拒答，对 26 条可回答题全部标记为 retrieval_miss。README 和报告中必须继续说明这一点。
- 默认 hash+numpy 配置下，可回答题命中率：BM25 0.4615，Dense 0.3846，Hybrid 0.4615，Hybrid+Rerank 0.4231。
- 检索组对 4 条拒答题均未拒答，`missed_refusal=4`。这说明当前 Stage 3 的轻量上下文充分性启发式在检索到项目边界或相邻内容时偏宽，后续要么调阈值，要么加入更明确的拒答判定。
- `project_governance` scope 的记录全部为 retrieval_miss，因为默认 `knowledge_base_dir` 只加载 `knowledge_base/`，不加载根目录 `README.md`、`PROJECT_MEMORY.md` 和 `docs/`。

Stage 6C 已完成：

- 新增 `docs/experiment_report.md`，汇总 Stage 6 的评估设置、指标口径、主评估集检索结果、BGE smoke、答案级评估、来源范围分析、成功/失败案例、人工 review 模板、Stage 6 review 和后续计划。
- Stage 6C 没有修改检索或拒答实现；当前拒答偏宽的问题作为行为风险和后续增强项记录，不通过临时调参掩盖。
- README 已加入 `docs/experiment_report.md`，并把当前状态推进到 Stage 6 完成。

Stage 6C 验证结果：

- `python -m pytest tests -q -p no:cacheprovider`：30 passed。
- `python scripts/validate_eval_sources.py --eval data/eval_questions.jsonl`：30 questions，missing_source_count=0，is_valid=true。
- `python scripts/compare_retrievers.py --config configs/default.yaml --eval data/eval_questions.jsonl --output results/retrieval_compare_eval.csv --top_k 5`：26 answerable questions，成功输出主评估检索指标。
- `python scripts/run_eval.py --config configs/default.yaml --eval data/eval_questions.jsonl --output results/rag_answer_compare.jsonl --failure_report docs/failure_analysis.md --top_k 5`：30 questions，150 records，5 groups。

Stage 6C 总 review（Stage 6D 前的历史状态）：

- 行为风险：当前 answer 是抽取式拼接；`llm_only` 是无检索本地基线；当时检索组拒答准确率为 0.0000；lexical reranker 不能代表真实 cross-encoder。
- 指标可信度：`gold_sources` 已校验存在，但仍是文件级标注；主评估集 30 条适合 MVP，不适合统计显著性结论；治理文档类问题需要单独解释。
- 缺失测试：已覆盖 source 校验、答案级记录和 CLI；未覆盖真实 LLM 生成、真实 reranker 和人工评分一致性。
- MVP 边界：未加入 Agent、Graph RAG、在线部署、权限系统或复杂前端；仍聚焦检索评测闭环。

Stage 6D 已完成：

- 新增 claim-sensitive refusal gate：对 PPO、公开排行榜、内部私有数据、线上部署/多用户权限等高风险断言，要求上下文出现明确支持短语，否则拒答。
- 新增 3 个 Stage 3 grounding 回归测试，覆盖：
  - 相邻但不支持结论的上下文必须拒答。
  - QLoRA 等正常可回答问题不被误拒。
  - 明确支持“内部私有数据”的上下文不应被 claim gate 误拒。
- 校准 `data/eval_questions.jsonl` 中 `q027`：该题从拒答题修正为 `method_boundary`，因为知识库中已有明确否定证据说明项目不包含 PPO、rollout、critic、value head 或 on-policy 强化学习训练。
- 重新生成 `results/retrieval_compare_eval.csv`、`results/rag_answer_compare.jsonl`、`docs/failure_analysis.md`，并更新 `docs/experiment_report.md` 与 README。

Stage 6D 验证结果：

- `python -m pytest tests -q -p no:cacheprovider`：33 passed。
- `python scripts/validate_eval_sources.py --eval data/eval_questions.jsonl`：30 questions，missing_source_count=0，is_valid=true。
- `python scripts/compare_retrievers.py --config configs/default.yaml --eval data/eval_questions.jsonl --output results/retrieval_compare_eval.csv --top_k 5`：27 answerable questions，成功输出主评估检索指标。
- `python scripts/run_eval.py --config configs/default.yaml --eval data/eval_questions.jsonl --output results/rag_answer_compare.jsonl --failure_report docs/failure_analysis.md --top_k 5`：30 questions，150 records，5 groups。

Stage 6D 观察：

- 真正无依据拒答题从 4 条校准为 3 条；`q027` 现在是有否定证据的方法边界题。
- 答案级拒答准确率：BM25/Dense/Hybrid/Hybrid+Rerank 均为 1.0000，`missed_refusal=0`。
- 可回答题命中率：BM25 0.4815，Dense 0.4074，Hybrid 0.4815，Hybrid+Rerank 0.4444。
- BM25 和 Dense 各有 1 条 `over_refusal`。其中 q027 的 Dense 结果是文件级命中但未命中真正 PPO 证据 chunk，说明下一步风险 3 应通过 chunk/evidence 级 gold 标注处理。

Stage 7 已完成：

- 新增 `app/query_service.py`，把 Demo 查询逻辑拆成可测试服务层，支持 BM25、Dense、Hybrid、Hybrid+Rerank 四种检索策略。
- 新增 `app/streamlit_app.py`，提供最小可运行 Streamlit Demo：问题输入、示例问题、检索策略选择、回答、引用和 top-k chunk 展示。
- 新增 `tests/test_stage7_demo_service.py`，覆盖 Demo 服务层返回回答/引用/检索结果、列出支持策略和拒绝未知策略。
- 新增 `docs/interview_notes.md`，整理项目一句话介绍、技术亮点、边界说明、评估结论和面试回答模板。
- 更新 `README.md`，加入 Quickstart、Streamlit 启动命令、简历 bullet、Demo 能力和完整项目状态。
- 更新 `requirements.txt`，加入 `streamlit`。

Stage 7 验证结果：

- `python -m pytest tests/test_stage7_demo_service.py -q -p no:cacheprovider`：3 passed。
- `python -m pytest tests -q -p no:cacheprovider`：36 passed。
- `python scripts/validate_eval_sources.py --eval data/eval_questions.jsonl`：30 questions，missing_source_count=0，is_valid=true。
- `python scripts/compare_retrievers.py --config configs/default.yaml --eval data/eval_questions.jsonl --output results/retrieval_compare_eval.csv --top_k 5`：30 questions，成功输出主评估检索指标。
- `python scripts/run_eval.py --config configs/default.yaml --eval data/eval_questions.jsonl --output results/rag_answer_compare.jsonl --failure_report docs/failure_analysis.md --top_k 5`：30 questions，150 records，5 groups。
- `python -m streamlit --version`：Streamlit 1.51.0。
- `python -m streamlit run app/streamlit_app.py --server.headless true --server.port 8501`：成功启动，Local URL 为 `http://localhost:8501`。
- 浏览器检查：普通问题能显示回答、引用和 top-k 检索结果；拒答问题能显示“回答状态：拒答”和“知识库上下文证据不足”。

Stage 7 review：

- 交付重点：让项目能被 GitHub 访问者快速运行和理解，而不是新增算法功能。
- Demo 边界：默认使用 `configs/default.yaml`，保证无需下载模型即可启动；`configs/bge_faiss.yaml` 保留为正式 Dense retrieval 配置。
- MVP 边界：没有加入复杂前端、多轮记忆、Agent、Graph RAG、在线部署或权限系统。
