# Review Feedback：RAG 项目方案修改建议

> 项目：基于 Hybrid Retrieval 的大模型后训练知识库 RAG 评测系统
> 当前阶段：Stage 0 完成，准备进入 Stage 1
> 审查日期：2026-06-06

---

## 实验组：缺 BM25-only 基线

**当前 4 组：** LLM-only / Dense / Hybrid / Hybrid+Rerank

**问题：** 如果 Hybrid 比 Dense 好，无法归因——是 BM25 单独强，还是融合机制有效？

**建议改为 5 组：** LLM-only / BM25-only / Dense / Hybrid / Hybrid+Rerank

**涉及文件：**
- `README.md` 实验组表格
- `docs/stage_plan.md` Stage 4 的输出和验收标准

---

## 知识库：自指循环问题

**现状：** 知识库内容全部来自你自己写的训练脚本、config、实验结果。

**问题：** 面试官会问——你本来就懂这些内容，RAG 检索有什么意义？你既是作者又是评测者，可信度存疑。

**建议：**
1. 在 `docs/decisions.md` 中正式记录这个设计取舍——承认这是 eval-first 的 Cranfield-style 评测设计，而非真实"未知知识"问答
2. 在知识库中混入少量非自有内容（论文笔记、他人开源项目 README、外部技术文章），标记来源为 external
3. 在 failure analysis 中单独分析外部内容 vs 自有内容的检索效果差异

**涉及文件：**
- `docs/decisions.md` 新增一条决策
- `README.md` 知识库结构中标记哪些内容来源为 external
- `docs/failure_analysis.md`（Stage 6 产出时注意）

---

## 评估问题：缺少难度分层

**现状：** 20-30 个评估问题按类型分类（概念、复现、代码、config、实验、对比、拒绝、定位），但没有难度维度。

**问题：** 如果所有问题都从原文直接摘取关键词，检索指标会虚高。面试官可能质疑评估是否真正考验了检索能力。

**建议：** 问题增加一层难度标注，至少包含三类：

| 难度 | 定义 | 占比建议 |
|---|---|---|
| 原文匹配 | 问题关键词与原文高度重叠 | 40% |
| 改写型 | 同一语义，不同表述方式 | 40% |
| 多跳推理 | 需要结合多个 chunk 才能回答 | 20% |

每道题在 `eval_questions.jsonl` 中加 `difficulty` 字段。

**涉及文件：**
- `docs/stage_plan.md` Stage 1 的 eval_questions 说明
- `data/eval_questions.jsonl`（Stage 1 产出时注意）
- `docs/decisions.md` 新增一条关于评估问题构造策略的决策

---

## Reranker 指标：太模糊

**现状：** Stage 5 只写了 "latency and quality comparison"。

**建议改为具体指标：**
- 端到端延迟（ms/query）
- 检索阶段延迟 vs 重排阶段延迟 分开记录
- Top-k 召回率在 rerank 前后的变化
- 吞吐量（queries/sec）

**涉及文件：**
- `docs/stage_plan.md` Stage 5 的 Acceptance Criteria

---

## 模型规格：未明确

**现状：** 只说 BGE embedding，没指定版本；没说明生成模型。

**问题：** 6GB 显存下，BGE-large（1.3GB）和 BGE-small（100MB）选哪个差别很大。面试追问时需要有明确答案。

**建议：**
- Embedding 推荐 bge-small-zh（384维，~100MB）或 bge-base-zh（768维，~400MB）
- 生成模型用 Qwen2.5-0.5B-Instruct（4bit 约 1GB），与后训练项目一致
- 在 `docs/decisions.md` 中加一条，记录模型选型和显存计算
- 在 `configs/default.yaml` 中做好模型可切换设计

**涉及文件：**
- `docs/decisions.md` 新增一条
- `configs/default.yaml`（Stage 2 产出时注意）

---

## AGENTS.md 补充

**在 Non-Goals 区域加一条：**

> Do not overclaim about the knowledge base being externally sourced. It mainly comes from the prior post-training project and this is by design for eval-first comparison.

**涉及文件：**
- `AGENTS.md`

---

## 涉及文件汇总

| 文件 | 改动类型 |
|---|---|
| `README.md` | 实验组 4→5、标记外部内容来源 |
| `docs/stage_plan.md` | Stage 1 加难度分层、Stage 4 加 BM25-only、Stage 5 指标具体化 |
| `docs/decisions.md` | 新增 3 条：自指局限、模型选型、评估问题策略 |
| `AGENTS.md` | Non-Goals 加一条 |
| `data/eval_questions.jsonl` | Stage 1 产出时注意难度字段（暂不涉及） |
| `configs/default.yaml` | Stage 2 产出时注意模型可切换（暂不涉及） |
| `docs/failure_analysis.md` | Stage 6 产出时注意内外部内容区分（暂不涉及） |
