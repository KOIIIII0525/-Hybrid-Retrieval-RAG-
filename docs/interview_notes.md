# 面试讲解要点

## 一句话介绍

这是一个围绕前置 Qwen2.5 QLoRA/DPO 后训练项目构建的本地 RAG 检索评测系统。它重点不是做通用 PDF ChatBot，而是比较 BM25、Dense、RRF Hybrid 和 Hybrid+Rerank 在技术知识库上的检索表现，并输出带引用、可拒答、可复盘的评估结果。

## 和前置项目的关系

前置项目展示低资源后训练能力：在 RTX 3060 Laptop 6GB 显存约束下，用 Qwen2.5-0.5B-Instruct 和 BELLE 中文指令数据子集完成 QLoRA SFT、小规模 DPO 偏好对齐、推理对比和评估分析。

本项目展示 RAG 应用与评估能力：把前置项目的 README、实验文档、配置、训练脚本、结果摘要和面试笔记整理成知识库，用固定问题集比较检索策略，分析哪些问题适合 BM25、哪些问题需要 Dense/Hybrid，以及拒答机制如何避免把无依据断言说成事实。

## 技术亮点

- Loader 支持 Markdown、Python、YAML、JSON、JSONL，并保留 source path、document type、chunk id、line range、source origin 等 metadata。
- Dense retrieval 支持 hash fallback 和 BGE+FAISS 两套配置；默认 hash 配置用于本地 smoke，BGE+FAISS 用于正式语义检索。
- Sparse retrieval 使用本地 BM25，并针对中文和技术标识符做 tokenization。
- Hybrid retrieval 使用 RRF，避免直接混合 BM25 和 dense 原始分数导致尺度不一致。
- Reranker 阶段先接 lexical baseline，重点量化重排接口、延迟和吞吐，不夸大质量收益。
- 回答层使用检索上下文抽取式组装，输出引用和拒答状态；当前不是实际 LLM 生成。
- Stage 6D 加入 claim-sensitive refusal gate，对 PPO、公开排行榜、内部私有数据、线上部署/多用户权限等高风险断言要求明确证据。

## 面试中要主动说明的边界

- 前置项目实际做的是 DPO，不是 PPO，也不是完整 RLHF。
- 当前 `llm_only` 是无检索本地基线，不代表真实 LLM-only 生成质量。
- 当前回答是抽取式上下文组装，不是完整生成式 RAG。
- 当前 reranker 是 lexical baseline，不能说 reranker 带来质量提升。
- 当前 gold source 是文件级标注，不是 chunk/evidence 级标注；这会带来 false hit 或 over-refusal 风险。
- 知识库主体来自自有项目，这是 eval-first 的可控检索评测设计，不包装成外部业务知识库。

## 可以展开的评估结论

- BM25-only 基线很必要：技术文档中函数名、路径、配置字段、英文缩写和指标名很多，稀疏检索能稳定命中部分精确匹配问题。
- RRF Hybrid 链路已经跑通，但当前 30 条主评估集里 Hybrid top-k hit 与 BM25 相同，不能说稳定优于 BM25。
- Hybrid+Rerank 当前没有质量收益，但记录了 rerank 阶段的额外延迟和吞吐下降，这体现工程取舍。
- Stage 6D 后，3 条真正无依据拒答题在检索组上 `missed_refusal=0`，说明第一轮高风险断言 gate 对当前问题集有效。

## 推荐回答模板

如果面试官问“这个项目的核心贡献是什么”：

> 我没有把它做成普通 ChatBot，而是把前一个 QLoRA/DPO 后训练项目整理成可评估知识库，重点比较 BM25、Dense、Hybrid 和 Rerank 的检索差异。项目里有固定评估问题集、引用溯源、拒答机制、答案级失败分析和 Streamlit Demo，所以它更像一个小型 RAG 评测闭环，而不是单纯能问答的页面。

如果面试官问“为什么 Hybrid 没有明显超过 BM25”：

> 这是我刻意保留的实验结论。技术知识库里有大量路径、配置字段、函数名和缩写，BM25 对这类精确匹配很强。Hybrid 的价值不是保证一定超过 BM25，而是提供一种融合语义召回和精确匹配的可复现实验框架。当前结果说明 BM25 baseline 必须保留，后续要通过 chunk 级标注、query 分类和更强 reranker 再分析收益来源。

如果面试官问“为什么没有接真实 LLM 生成”：

> 第一版目标是先把检索、引用、拒答和评估闭环做扎实。生成模型会引入额外显存、推理延迟和幻觉变量。当前用抽取式回答能更直接观察检索上下文是否支持答案；后续如果接入 Qwen2.5-0.5B 4bit 或 API，我会重新区分 LLM-only 和 RAG 的生成质量。

## 后续增强优先级

1. 做 chunk/evidence 级 gold 标注，减少文件级 source 带来的误判。
2. 接入真实 cross-encoder reranker，重新评估 Hybrid+Rerank 的质量和成本。
3. 接入本地 Qwen2.5-0.5B 4bit 或 API 生成，替换当前抽取式回答层。
4. 扩展评估集到 50-80 条，并按 literal、paraphrase、multi-hop、refusal 分层汇总。
