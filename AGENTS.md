# Agent 协作说明

## 项目定位

本仓库是一个用于简历展示的 LLM/RAG 项目：

**基于 Hybrid Retrieval 的大模型后训练知识库 RAG 评测系统。**

项目用于补充用户已经完成的 Qwen2.5 QLoRA/DPO 后训练项目。它不应该发展成普通 PDF ChatBot，也不应该变成复杂 Agent 平台。核心价值是：检索策略对比、基于证据的生成、引用溯源、拒答机制和评估闭环。

## 目标岗位与简历定位

- 目标岗位：LLM 算法 / LLM 应用方向实习。
- 目标场景：偏小厂或中小团队，重视能跑通、能解释、能复现的项目。
- 简历叙事：先完成低资源大模型后训练，再构建面向该项目知识库的 RAG 检索评测系统，展示 fine-tuning 与 RAG 的互补关系。

## MVP 核心范围

MVP 必须聚焦：

- 加载 Markdown、Python、YAML、JSON、JSONL 文件。
- 文档 chunk 切分，并保留 source path、document type、chunk id、line range、source_origin 等 metadata。
- 使用 BGE embedding + FAISS 实现 Dense retrieval。
- 使用 BM25 实现 sparse retrieval。
- 使用 RRF 实现 Dense + BM25 的 Hybrid retrieval。
- 加入 BM25-only 基线，便于判断 Hybrid 提升是否来自 BM25 本身。
- 可选接入 reranker，对 Hybrid 召回候选进行重排序。
- 基于检索上下文生成答案，并输出引用来源。
- 当上下文证据不足时拒答。
- 使用固定评估问题集输出对比报告。

## MVP 明确不做

除非用户明确批准后续扩展，否则不要加入：

- 复杂 Agent 或多 Agent 工作流。
- 多轮对话长期记忆。
- Graph RAG 或图数据库。
- 多模态 RAG。
- 在线部署、认证、权限系统。
- 复杂前端美化。
- 大模型训练。
- 第一阶段强行支持 PDF 解析。
- 夸大知识库外部来源。知识库主体来自用户之前的后训练项目，这是为了做 eval-first 的检索对比设计；只会混入少量 external 内容用于对照分析。

## 阶段推进规则

一次只推进一个阶段。开始任何阶段前，先阅读：

1. `PROJECT_MEMORY.md`
2. `docs/stage_plan.md`
3. `docs/progress_log.md`
4. `docs/decisions.md`

然后确认当前阶段、验收标准和不做事项。

完成阶段后，必须更新：

1. `PROJECT_MEMORY.md`
2. `docs/progress_log.md`
3. 如有新的技术取舍，更新 `docs/decisions.md`
4. 如影响 GitHub 展示、使用方式或实验结果，更新 `README.md`

## 文档规则

- 文档内容默认使用中文。
- 保持具体、可执行，不写空泛口号。
- 不编造实验结果，不写未测量的数字。
- 未实现功能必须标注为“计划中”或“后续阶段”。
- README 面向 GitHub 展示，既要能给人看懂，也要避免过度承诺。

## 代码规则

- 默认使用 Python。
- 模块要小而清晰，每个文件职责明确。
- 优先使用本地轻量工具，避免一开始依赖重服务。
- 检索参数、模型选择、评估配置写入 config。
- 脚本必须能从仓库根目录运行。
- 大型索引文件和实验输出默认不纳入版本控制，除非是小型 demo 结果。

## 验证规则

每个实现阶段都要有可运行的验证命令。例如：

- `python scripts/build_index.py --config configs/default.yaml`
- `python scripts/run_query.py --question "..."`
- `python scripts/compare_retrievers.py --config configs/default.yaml`
- `python scripts/run_eval.py --config configs/eval.yaml`
- `pytest`

没有运行并检查对应验证命令前，不要声称某阶段已完成。

## 新对话接管顺序

如果换对话或换 agent，请按顺序阅读：

1. `AGENTS.md`
2. `PROJECT_MEMORY.md`
3. `docs/stage_plan.md`
4. `docs/progress_log.md`
5. `docs/decisions.md`
6. `README.md`

