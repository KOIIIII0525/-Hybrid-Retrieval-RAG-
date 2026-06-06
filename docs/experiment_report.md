# 实验报告

## 实验目标

本阶段目标是把 RAG 项目从“能检索、能回答”的 demo 推进到可复盘的评估闭环：在固定问题集上比较 BM25-only、Dense、Hybrid 和 Hybrid+Rerank，并输出答案级失败分析。

本报告聚焦检索策略和基于证据回答，不把当前系统包装成完整 LLM 问答产品。当前 `answer` 是基于检索上下文的抽取式组装；`llm_only` 是无检索本地基线，不调用真实生成模型。

## 评估设置

评估集：

- 主评估集：`data/eval_questions.jsonl`
- 问题数量：30 条
- 非拒答问题：27 条
- 拒答问题：3 条
- 问题包含 `question_type`、`difficulty`、`gold_answer`、`gold_sources`、`requires_retrieval`、`should_refuse`
- `gold_sources` 已通过 `scripts/validate_eval_sources.py` 校验，当前 `missing_source_count=0`

知识库：

- 默认知识库目录：`knowledge_base/`
- 当前包含 55 个非占位文档，切分为 363 个 chunk
- 来源类型包括 `self_project`、`self_notes` 和 `external`
- 主评估集中保留少量项目治理文档问题，其 `gold_sources` 指向根目录 `README.md`、`PROJECT_MEMORY.md` 或 `docs/`；这些文件默认不在 `knowledge_base_dir` 中

默认配置：

- `configs/default.yaml`
- embedding：hash embedding
- dense backend：numpy
- BM25：本地实现
- Hybrid：RRF
- Reranker：lexical baseline
- `top_k=5`

补充 smoke 配置：

- `configs/bge_faiss.yaml`
- embedding：`BAAI/bge-small-zh-v1.5`
- dense backend：FAISS `IndexFlatIP`

## 指标口径

检索指标：

- `top_k_hit_rate`：top-k 结果中至少命中一个 gold source 的问题比例
- `source_hit_rate`：命中的 gold source 数量 / gold source 总数
- `context_precision`：top-k 中相关 chunk 数量 / 返回 chunk 数量
- `context_recall`：当前实现等同于 gold source 覆盖率

答案级标签：

- `supported_answer_candidate`：检索命中且未拒答，表示候选答案有来源，但不等于人工正确
- `retrieval_miss`：可回答题未命中 gold source
- `over_refusal`：可回答题命中 gold source 但回答拒答
- `missed_refusal`：应拒答问题没有拒答
- `correct_refusal`：应拒答问题正确拒答

性能指标：

- `end_to_end_ms_per_query`
- `retrieval_ms_per_query`
- `rerank_ms_per_query`
- `throughput_qps`

## 主评估集检索结果

命令：

```powershell
python scripts/compare_retrievers.py --config configs/default.yaml --eval data/eval_questions.jsonl --output results/retrieval_compare_eval.csv --top_k 5
```

结果：

| retriever | question_count | top-k hit | source hit | context precision | context recall | end-to-end ms/query | rerank ms/query | throughput qps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BM25 | 27 | 0.4815 | 0.2545 | 0.2000 | 0.2545 | 0.9735 | 0.0000 | 1027.2057 |
| Dense | 27 | 0.4074 | 0.2000 | 0.1630 | 0.2000 | 0.2693 | 0.0000 | 3713.6373 |
| Hybrid | 27 | 0.4815 | 0.2545 | 0.1926 | 0.2545 | 1.5812 | 0.0000 | 632.4325 |
| Hybrid+Rerank | 27 | 0.4444 | 0.2364 | 0.2148 | 0.2364 | 7.3307 | 5.4942 | 136.4118 |

观察：

- BM25 和 Hybrid 的 top-k hit/source hit 相同，说明当前主评估集里精确匹配、路径、配置字段和术语问题占比较高。
- Dense hash baseline 低于 BM25，符合预期：hash embedding 只是本地 smoke fallback，不代表正式语义检索效果。
- Hybrid 没有显著超过 BM25，不能写成“融合策略带来稳定提升”；更准确的说法是 RRF 融合链路已跑通，但当前默认配置下收益有限。
- Hybrid+Rerank 的 context precision 略高，但 top-k hit/source hit 下降，并引入约 5.4942 ms/query 的重排延迟；当前 lexical reranker 不能代表 cross-encoder reranker 效果。

## BGE Smoke 对比

命令：

```powershell
python scripts/compare_retrievers.py --config configs/bge_faiss.yaml --eval data/retrieval_smoke_eval.jsonl --output results/retrieval_compare_bge.csv --top_k 5
```

结果：

| retriever | question_count | top-k hit | source hit | context precision | end-to-end ms/query | rerank ms/query | throughput qps |
|---|---:|---:|---:|---:|---:|---:|---:|
| BM25 | 10 | 0.6000 | 0.6000 | 0.2000 | 0.8490 | 0.0000 | 1177.8008 |
| Dense | 10 | 0.6000 | 0.6000 | 0.1800 | 11.7909 | 0.0000 | 84.8114 |
| Hybrid | 10 | 0.6000 | 0.6000 | 0.2200 | 13.1240 | 0.0000 | 76.1962 |
| Hybrid+Rerank | 10 | 0.5000 | 0.5000 | 0.1800 | 17.0111 | 4.6257 | 58.7852 |

观察：

- BGE smoke 中 BM25、Dense、Hybrid 的 top-k/source hit 相同，Hybrid 的 context precision 略高。
- Hybrid+Rerank 在 BGE smoke 中降低了命中率，说明当前 lexical reranker 可能破坏语义召回排序。
- 该 smoke 集只有 10 条，只能说明 BGE+FAISS 和对比脚本可运行，不能作为最终质量结论。

## 答案级评估结果

命令：

```powershell
python scripts/run_eval.py --config configs/default.yaml --eval data/eval_questions.jsonl --output results/rag_answer_compare.jsonl --failure_report docs/failure_analysis.md --top_k 5
```

结果：

| 组别 | 记录数 | 可回答题命中率 | 拒答准确率 | supported | retrieval_miss | over_refusal | missed_refusal |
|---|---:|---:|---:|---:|---:|---:|---:|
| BM25 | 30 | 0.4815 | 1.0000 | 12 | 14 | 1 | 0 |
| Dense | 30 | 0.4074 | 1.0000 | 10 | 16 | 1 | 0 |
| Hybrid | 30 | 0.4815 | 1.0000 | 13 | 14 | 0 | 0 |
| Hybrid+Rerank | 30 | 0.4444 | 1.0000 | 12 | 15 | 0 | 0 |
| LLM-only 本地基线 | 30 | 0.0000 | 1.0000 | 0 | 27 | 0 | 0 |

观察：

- `llm_only` 当前是无检索本地基线，因此对所有可回答题都拒答，对 3 条拒答题全部正确拒答。它不是实际 LLM-only 生成结果。
- Stage 6D 后，检索组对 3 条真正无依据拒答题均为 `correct_refusal`，`missed_refusal=0`。
- BM25 和 Dense 各有 1 条 `over_refusal`。其中 q027 的 Dense 结果是文件级命中但没有拿到真正 PPO 证据 chunk，说明文件级 gold source 仍会放大 over-refusal 风险。
- `supported_answer_candidate` 只能说明有 gold source 命中且未拒答，后续人工 review 仍要检查答案是否完整、是否把片段上下文拼得过宽。

## 来源范围分析

`docs/failure_analysis.md` 将结果按资料范围拆分：

| 范围 | 记录数 | retrieval_miss | over_refusal | correct_refusal | 说明 |
|---|---:|---:|---:|---:|---|
| knowledge_base | 65 | 35 | 2 | 0 | 默认知识库内资料 |
| mixed | 25 | 6 | 0 | 0 | 同一问题混合多个范围 |
| no_gold_source | 15 | 0 | 0 | 15 | 拒答题或无 gold source |
| project_governance | 45 | 45 | 0 | 0 | 根目录 README / PROJECT_MEMORY / docs，默认不在 knowledge_base_dir 内 |

按来源类型拆分：

| 来源类型 | 记录数 | retrieval_miss | supported |
|---|---:|---:|---:|
| external | 25 | 6 | 19 |
| none | 15 | 0 | 0 |
| project_governance | 70 | 51 | 19 |
| self_notes | 25 | 5 | 19 |
| self_project | 60 | 34 | 25 |

解释：

- `project_governance` 的 retrieval miss 主要来自评估集保留的项目治理文档类问题。默认检索目录不包含这些文档，因此这类失败不能直接归因到 BM25、Dense 或 Hybrid 算法本身。
- `external` 当前样本较少，且多为对照笔记；可以作为“已覆盖 external 来源”的证据，但不能夸大为大规模外部知识库评测。
- `self_notes` 命中表现较好，说明面试笔记这类集中整理文档对检索友好。
- `self_project` 包含文档、代码、配置和结果文件，格式更分散，因此 retrieval miss 更多。

## 成功案例

代表性成功记录可在 `results/rag_answer_compare.jsonl` 中查看。

示例：

- `q001`：QLoRA 和 LoRA 的核心区别是什么？
  - BM25、Dense、Hybrid 和 Hybrid+Rerank 都命中 `knowledge_base/interview_notes/dpo_interview_notes.md`
  - 说明集中式面试笔记对概念解释类问题有效
- `q004`：DPO 训练阶段主要使用哪类数据？
  - 检索可以命中偏好数据处理脚本或 DPO 面试笔记
  - 说明代码与笔记结合能支撑方法流程类问题

这些案例只能说明检索上下文支持回答候选，不代表最终答案已经人工满分。

## 失败案例

代表性失败：

- `q002`：这个后训练项目使用的基座模型是什么？
  - BM25、Dense、Hybrid 和 Hybrid+Rerank 都集中返回 `knowledge_base/interview_notes/dpo_interview_notes.md`
  - gold source 包含 `knowledge_base/project_docs/README.md` 和 `knowledge_base/configs/lora_qwen_0.5b.yaml`
  - 失败原因：问题表述泛化，检索容易被面试笔记中的高频项目概述吸走，而不是定位到配置文件
- `q003`：SFT 训练脚本的入口命令在哪里可以找到？
  - 多组返回 progress/error_log/interview_notes，而非 `train_lora.py`
  - 失败原因：入口命令与脚本路径需要更强的路径/代码定位能力
- 拒答题：
  - Stage 6D 后，3 条真正无依据拒答题在所有检索组均正确拒答
  - q027 已从拒答题修正为方法边界题，因为知识库存在明确否定证据：项目不包含 PPO、rollout、critic、value head 或 on-policy 强化学习训练

## 人工 Review 模板

后续人工复核每条 `supported_answer_candidate` 时建议记录：

| 字段 | 说明 |
|---|---|
| question_id | 评估问题 ID |
| retriever | 实验组 |
| citation_correct | 引用是否指向真正支持答案的 chunk |
| answer_complete | 答案是否覆盖 gold_answer 的关键点 |
| answer_overstated | 是否添加了上下文没有支持的内容 |
| refusal_expected | 是否应该拒答 |
| manual_score | 0/1/2，分别表示错误、部分正确、基本正确 |
| notes | 失败原因或可改进点 |

## Stage 6 Review

行为风险：

- 当前 answer 是抽取式拼接，容易显得冗长，不等于自然语言生成质量。
- `llm_only` 是无检索本地基线，不是实际 LLM-only 结果。
- Stage 6D 后，检索组对 3 条真正无依据拒答题的拒答准确率为 1.0000；但 BM25/Dense 仍各有 1 条 `over_refusal`，需要通过 chunk/evidence 级标注继续降低误判。
- lexical reranker 可能降低命中率，不能写成“重排提升效果”。

指标可信度：

- `gold_sources` 已全部存在，数据路径可信度比 Stage 6A 前更高。
- 当前 gold source 是文件级，不是 chunk 级，因此 context precision/context recall 是近似指标。
- 主评估集只有 30 条，适合 MVP 和简历展示，不适合统计显著性结论。
- `project_governance` 问题不在默认知识库范围内，报告必须单独解释。

缺失测试：

- 已覆盖 source 校验、答案级记录、CLI 输出和失败报告生成。
- 尚未覆盖真实 LLM 生成、真实 cross-encoder reranker 和人工评分一致性。

MVP 边界：

- 没有引入复杂 Agent、Graph RAG、多模态、在线部署或权限系统。
- 没有为了指标好看修改 gold source 或静默忽略失败。
- Stage 6 结果足以支撑“检索评测闭环”叙事，但还不是完整产品 demo。

## 结论

当前阶段最可信的结论是：

- BM25-only 基线非常必要，因为技术文档、代码路径、配置字段和术语问题中，稀疏检索常常不弱于 Hybrid。
- RRF Hybrid 链路已经跑通，但默认 hash+numpy 主评估下没有显著超过 BM25；BGE smoke 中 Hybrid 的 context precision 略高，但样本数太小，不能夸大。
- lexical reranker 完成了接口和成本量化，但当前没有质量收益，甚至可能降低命中率。
- 失败分析已经能区分知识库内资料、项目治理文档、self_project、self_notes 和 external 来源，为后续改进提供方向。
- 拒答机制已通过 Stage 6D 做了第一轮增强；下一步最值得改进的是 chunk/evidence 级标注和真实 LLM 生成。

## 后续计划

优先级建议：

1. Stage 7：实现轻量 Streamlit demo 和 README 展示完善，让项目可演示。
2. 后续增强：补充 chunk/evidence 级 gold 标注，降低文件级命中导致的 over-refusal / false hit 误判。
3. 后续增强：接入真实 Qwen2.5-0.5B-Instruct 4bit 或 API 模式，重跑真实 LLM-only 与 RAG 生成评估。
4. 后续增强：将 lexical reranker 替换为真正 query-passage reranker 后重新评估质量与延迟。
