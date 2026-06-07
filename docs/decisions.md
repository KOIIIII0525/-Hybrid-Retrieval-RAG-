# 技术决策记录

本文件记录项目关键取舍，方便后续对话理解为什么项目这样设计。

## 2026-06-06：项目应与 QLoRA/DPO 后训练项目形成互补

**决策：** RAG 系统围绕用户之前的 Qwen2.5 QLoRA/DPO 项目资料构建。

**原因：** 这样简历叙事更连贯：先做低资源后训练，再用 RAG 管理和检索该项目知识，形成完整 LLM 项目组合。

**放弃方案：** 随机找一批 PDF 或公开文档做知识库。

**取舍：** 知识库规模可能更小，但更可解释、更适合面试展开。

## 2026-06-06：MVP 不做普通 PDF ChatBot

**决策：** MVP 不以 PDF 上传问答为中心。

**原因：** PDF ChatBot 太常见，简历区分度较低。本项目要突出检索策略对比、引用、拒答和评估。

**放弃方案：** 先做通用 PDF 问答工具。

**取舍：** 第一版产品感较弱，但更适合算法和 LLM 应用方向简历。

## 2026-06-06：知识库主体来自自有项目，但要承认自指局限

**决策：** 知识库主体来自用户自己的后训练项目，同时混入少量 external 内容，并在 metadata 中标记来源。

**原因：** 使用自有项目资料可以让两个简历项目互相支撑，但也存在自指循环问题：作者本人熟悉内容，不能包装成真实未知知识问答。因此本项目定位为 eval-first 的 Cranfield-style 检索评测设计，重点是可控问题集和策略对比。

**放弃方案：** 声称知识库完全来自外部真实业务资料。

**取舍：** 项目真实性表达更谨慎，但可信度更高。后续 failure analysis 需要单独比较 `self_project`、`self_notes`、`external` 内容上的表现差异。

## 2026-06-06：第一版 Dense index 使用 FAISS

**决策：** 使用 FAISS 作为第一版 dense vector index。

**原因：** FAISS 本地、轻量、适合笔记本规模项目，避免在检索实验尚未验证前引入服务部署复杂度。

**放弃方案：** 一开始使用 Qdrant、Milvus、Elasticsearch 或云向量库。

**取舍：** FAISS 服务化能力较弱，但 MVP 可复现性更好。

## 2026-06-06：Hybrid retrieval 第一版使用 RRF

**决策：** Dense + BM25 的融合方式第一版使用 Reciprocal Rank Fusion。

**原因：** Dense 和 BM25 原始分数不在同一尺度上，直接加权容易不稳定。RRF 基于排名融合，第一版更稳健。

**放弃方案：** 直接对 dense score 和 BM25 score 做加权求和。

**取舍：** RRF 简单稳健，但不能学习最优权重。

## 2026-06-06：实验组加入 BM25-only 基线

**决策：** 实验组采用 5 组：LLM-only、BM25-only、Dense、Hybrid、Hybrid+Rerank。

**原因：** 如果只比较 Dense 与 Hybrid，无法判断 Hybrid 提升是否仅来自 BM25 本身。BM25-only 基线能帮助做归因分析。

**放弃方案：** 只保留 LLM-only、Dense、Hybrid、Hybrid+Rerank 四组。

**取舍：** 多一组实验会增加评估工作量，但显著提升结论可信度。

## 2026-06-06：评估问题需要难度分层

**决策：** `eval_questions.jsonl` 中加入 `difficulty` 字段，至少包含 `literal`、`paraphrase`、`multi_hop`。

**原因：** 如果问题都和原文高度重叠，检索指标会虚高。难度分层能更真实地观察 Dense、BM25、Hybrid 在不同问题类型上的差异。

**放弃方案：** 只按问题类型分类，不记录难度。

**取舍：** 构造评估集更费时间，但面试时更能解释评估设计。

## 2026-06-06：模型选型优先适配 6GB 显存

**决策：** 默认 embedding 优先使用 `BAAI/bge-small-zh-v1.5`，资源允许时切换到 `BAAI/bge-base-zh-v1.5`；生成模型优先使用 `Qwen2.5-0.5B-Instruct` 4bit，API 模式作为备选。

**原因：** 用户本地显卡是 RTX 3060 Laptop 6GB。项目重点是 RAG 检索链路，不应让大模型显存占用阻塞实验。

**放弃方案：** 默认使用 bge-large 或更大的生成模型。

**取舍：** 小模型效果可能有限，但更贴合低资源、本地化、可复现的简历叙事。

## 2026-06-06：RAGAS 不作为 MVP 阻塞项

**决策：** RAGAS 作为增强项，MVP 先实现自定义指标。

**原因：** top-k hit rate、source hit rate、refusal accuracy 和人工评分已经能体现评估意识。RAGAS 可能带来额外模型依赖、API 成本和配置复杂度。

**放弃方案：** 第一版强制接入 RAGAS。

**取舍：** 早期指标较简单，但项目更容易完成。

## 2026-06-06：MVP 避免复杂 Agent 功能

**决策：** MVP 不实现复杂 Agent、多步工具调用或长期记忆。

**原因：** 项目目标是检索评测，不是 Agent 编排。

**放弃方案：** 一开始做 Agentic RAG。

**取舍：** 系统看起来没有那么“潮”，但范围更清晰、更容易评估。

## 2026-06-06：Stage 3 先使用轻量上下文充分性启发式

**决策：** 第一版拒答机制不引入额外判别模型，而是在检索后基于问题与上下文的有效 token overlap 做启发式判断；如果问题包含英文 / 数字技术关键词，则要求这些关键词至少有一个出现在上下文中。

**原因：** Stage 3 的目标是让回答先具备引用溯源和基本拒答能力，避免在 BM25 / Hybrid 检索尚未实现前引入新的模型依赖或复杂评估变量。

**放弃方案：** 直接接入 LLM self-check、NLI/entailment 模型或 reranker 分数阈值作为拒答依据。

**取舍：** 该策略轻量、可测试、可解释，但会有边界情况。例如文档中明确写了“不支持权限系统”时，系统应基于否定证据回答“不支持”，而不是机械拒答；这类细粒度 grounded answer 需要在后续生成与评估阶段继续改进。

## 2026-06-06：Stage 4 使用本地 BM25 实现并保留 smoke eval

**决策：** 第一版 BM25 不引入额外依赖，使用本地 Python 实现；同时新增 `data/retrieval_smoke_eval.jsonl` 作为已校准到当前真实知识库路径的小型检索评估集。

**原因：** BM25 公式实现简单，当前项目规模较小，本地实现更轻量、可读、可测试。原 `data/eval_questions.jsonl` 在 Stage 1 创建时使用了部分规划路径，真实知识库导入后尚未完全校准；直接用它输出指标会得到大量 0，无法区分检索问题和标注路径问题。

**放弃方案：** 直接安装 `rank_bm25` 或为了得到更好看的结果修改 gold source 匹配规则。

**取舍：** 本地 BM25 不追求工业级性能，但足够支持 MVP 检索对比。`retrieval_smoke_eval.jsonl` 只能代表 smoke 结果，不替代后续正式评估集；Stage 6 前仍需要校准主评估集。

## 2026-06-06：不夸大 Hybrid 第一版结果

**决策：** Stage 4 报告如实记录 BM25、Dense 和 Hybrid 的 smoke 指标，即使 Hybrid 没有全面超过 BM25。

**原因：** 本项目核心价值是检索策略对比和可解释评估，而不是证明某个方法必然最好。当前 10 条 smoke eval 中，技术标识符和配置字段问题较多，BM25 表现很强；这正好说明 BM25-only 基线有必要。

**放弃方案：** 调整评估集或融合参数来让 Hybrid 指标看起来更高。

**取舍：** 结论不那么“漂亮”，但更适合面试和 GitHub 展示：可以解释 Hybrid 的收益、边界和后续 reranker 的必要性。

## 2026-06-06：Stage 5 先用 lexical reranker baseline

**决策：** Stage 5 第一版 reranker 使用无额外模型依赖的 lexical reranker，而不是立即下载 cross-encoder reranker。

**原因：** 当前目标是跑通 Hybrid+Rerank 的工程接口和评估指标，尤其是记录端到端延迟、检索延迟、重排延迟和吞吐量。直接接入 cross-encoder 会引入新的模型下载、缓存和推理成本变量，可能阻塞 Stage 5 的可复现 smoke 验证。

**放弃方案：** 立即使用 `BAAI/bge-reranker-base` 或其他 cross-encoder 模型作为默认 reranker。

**取舍：** lexical reranker 可解释、轻量、可测试，但质量上可能弱于甚至破坏 BGE+Hybrid 的排序。因此当前结果只能说明“重排阶段和成本量化已跑通”，不能说明 reranker 已经带来质量提升。后续如资源允许，可以把 cross-encoder 作为 Stage 6/增强项再评估。

## 2026-06-06：Reranker 结果必须同时报告质量和成本

**决策：** `compare_retrievers.py` 从 Stage 5 起为所有检索组输出 `end_to_end_ms_per_query`、`retrieval_ms_per_query`、`rerank_ms_per_query` 和 `throughput_qps`。

**原因：** Reranker 的核心取舍不是只有质量，还包括额外延迟和吞吐下降。如果只记录 top-k hit 或 source hit，会掩盖重排阶段的工程成本。

**放弃方案：** 只比较 Hybrid 和 Hybrid+Rerank 的命中率，不记录性能。

**取舍：** CSV 字段更多，但后续报告可以直接解释 reranker 是否值得接入，以及在哪些问题类型上值得接入。

## 2026-06-06：正式评估前必须校验 gold_sources

**决策：** Stage 6 起新增 `scripts/validate_eval_sources.py`，正式评估前必须确认 `data/eval_questions.jsonl` 中非拒答问题的 `gold_sources` 都指向真实存在的本地文件；拒答问题允许空 `gold_sources`。

**原因：** Stage 1 创建评估集时使用了部分规划路径，真实知识库导入后路径不完全一致。如果不先校验 source，检索指标会把标注路径错误误算成检索失败，导致结论不可信。

**放弃方案：** 在评估脚本里对不存在路径做模糊匹配或静默忽略。

**取舍：** source 校验增加一步前置流程，但能把数据标注问题和检索算法问题分开，后续 failure analysis 更可信。

## 2026-06-06：治理文档类问题需要单独归类

**决策：** 主评估集保留少量关于本 RAG 项目设计取舍的问题，其 `gold_sources` 可指向根目录 `README.md`、`PROJECT_MEMORY.md` 或 `docs/`；但在报告中要说明当前默认 `knowledge_base_dir` 只加载 `knowledge_base/`，这类问题可能天然不被知识库检索命中。

**原因：** 这些问题有面试价值，能解释 BM25-only、RRF、eval difficulty 等设计，但它们属于本 RAG 项目的治理文档，不完全属于前置 QLoRA/DPO 知识库主体。

**放弃方案：** 删除所有治理文档类问题，或无说明地把它们混入知识库评估。

**取舍：** 保留这些问题能增强项目叙事，但 Stage 6B 需要在失败分析中区分 `knowledge_base/` 内资料与根目录治理文档，避免把检索失败误解释成算法失败。

## 2026-06-06：Stage 6B 的 LLM-only 先定义为无检索本地基线

**决策：** `scripts/run_eval.py` 默认输出 `llm_only` 组，但当前不调用真实生成模型，而是使用空检索上下文触发保守拒答，并在记录中标记 `answer_mode=no_retrieval_baseline`。

**原因：** 当前项目已经实现的是基于检索上下文的抽取式回答、引用和拒答，还没有稳定接入本地 Qwen2.5 4bit 或 API 生成。为了保持 5 组评估表结构，同时不编造 LLM-only 结果，先把它作为“无知识库证据时的保守基线”。

**放弃方案：** 随机手写 LLM-only 答案，或把抽取式回答伪装成真实 LLM 生成。

**取舍：** 该基线能验证拒答链路和结果表结构，但不能代表真实 LLM-only 的幻觉率或回答质量。后续如果接入生成模型，需要重新跑 `llm_only`，并在报告中区分旧的本地基线与真实模型结果。

## 2026-06-06：答案级评估先使用可复盘失败标签

**决策：** Stage 6B 为每条问题 × 实验组记录 `failure_type`，包括 `supported_answer_candidate`、`retrieval_miss`、`over_refusal`、`missed_refusal` 和 `correct_refusal`。

**原因：** 当前没有人工打分或 LLM-as-judge，不应直接声称 answer relevance / faithfulness 已自动评估。先用检索命中、拒答状态和 gold source 范围形成可复盘标签，方便后续人工 review。

**放弃方案：** 只输出聚合指标，或者未经人工确认就写自动 correctness 分数。

**取舍：** 标签粒度比最终答案质量评分粗，但更诚实、可解释。`supported_answer_candidate` 只表示“检索命中且未拒答”，不等于答案完全正确。

## 2026-06-06：Stage 6C 不通过临时调参掩盖拒答失败

**决策：** Stage 6C 只整理实验报告和 Stage 6 review，不修改 `answerer.min_overlap` 或强行加入新的拒答规则来让拒答准确率变好。

**原因：** 当前检索组对 4 条拒答题均出现 `missed_refusal`，这是重要的可靠性发现。如果在没有新增测试和更明确设计的情况下临时调阈值，可能让可回答题出现更多 `over_refusal`，也会让报告看起来像为了指标服务。

**放弃方案：** 直接调高 overlap 阈值，或用 gold source 命中结果参与线上拒答判断。

**取舍：** 指标不漂亮，但问题暴露得更真实。后续应把拒答机制作为独立增强项，用新增拒答测试和人工样例验证，而不是在实验报告阶段即兴修补。

## 2026-06-06：治理文档问题不强行并入默认知识库

**决策：** Stage 6C 继续将 `README.md`、`PROJECT_MEMORY.md`、`docs/` 相关问题归为 `project_governance`，默认 `knowledge_base_dir` 仍只加载 `knowledge_base/`。

**原因：** 本项目的核心知识库主体是前置 QLoRA/DPO 项目资料。治理文档类问题有面试叙事价值，但如果把它们无说明地并入默认知识库，会混淆“前置项目知识库评测”和“本 RAG 项目治理文档检索”两个任务。

**放弃方案：** 为了提高主评估命中率，把根目录治理文档直接混入默认知识库。

**取舍：** 部分 `project_governance` 问题在默认检索指标中表现为 retrieval miss，但报告中能清楚解释原因，避免把范围问题误报为算法问题。

## 2026-06-06：Stage 6D 用 claim-sensitive gate 增强拒答

**决策：** 在 `has_sufficient_context` 中加入轻量 claim-sensitive refusal gate。对 PPO 训练、公开排行榜、公司内部私有数据、线上部署和多用户权限等高风险断言，要求上下文出现明确支持短语，否则拒答。

**原因：** Stage 6 暴露出检索组对 4 条拒答题均 `missed_refusal`。根因不是没有检索结果，而是相邻技术上下文容易通过 token overlap，例如“训练数据”“项目实验”会误支持“内部私有数据”这类断言。

**放弃方案：** 引入 LLM judge、NLI 模型或复杂安全分类器。

**取舍：** 规则 gate 轻量、可测试、适合 MVP，但覆盖范围有限。后续新增高风险问题时需要补测试和规则，不能声称已经解决所有 groundedness 判断。

## 2026-06-06：q027 从拒答题校准为方法边界题

**决策：** 将 `data/eval_questions.jsonl` 中 q027“这个项目是否实际使用了 PPO 进行训练？”从 `should_refuse=true` 修正为 `should_refuse=false`，并将 `gold_sources` 指向 `knowledge_base/interview_notes/dpo_interview_notes.md`。

**原因：** 知识库中存在明确否定证据：项目不包含 Reward Model、PPO、rollout、critic、value head 或 on-policy 强化学习训练。按照 RAG 可靠性设计，有明确否定证据时应回答“没有使用”，而不是拒答。

**放弃方案：** 为了让拒答指标更整齐，继续把 q027 当作无依据拒答题。

**取舍：** 拒答题数量从 4 条变为 3 条，但标注更符合证据事实。该修正也暴露文件级 gold source 的限制：Dense 可能命中文件但未命中真正 PPO 证据 chunk，从而出现 `over_refusal`。

## 2026-06-07：Stage 7 Demo 默认使用轻量本地配置

**决策：** Streamlit Demo 默认使用 `configs/default.yaml`，即 hash embedding + numpy dense retriever；`configs/bge_faiss.yaml` 继续作为正式 Dense retrieval 配置保留。

**原因：** Stage 7 的目标是让 GitHub 访问者和面试现场能快速启动项目。默认依赖 BGE 模型会把 Demo 启动绑定到模型下载、缓存和网络环境，容易影响展示稳定性。hash 配置虽然不是正式语义检索结果，但足以展示检索策略切换、引用、拒答和 top-k chunk。

**放弃方案：** Streamlit Demo 默认强制使用 BGE+FAISS。

**取舍：** 默认 Demo 结果不代表正式 Dense retrieval 效果，因此 README 需要明确区分 smoke 展示配置与正式 BGE 配置。

## 2026-06-07：Demo 逻辑拆到 query_service

**决策：** 新增 `app/query_service.py` 承载 Demo 查询逻辑，`app/streamlit_app.py` 只负责页面展示。

**原因：** Streamlit 页面不适合承载复杂检索组装逻辑。拆出服务层后，可以用 pytest 覆盖 BM25、Dense、Hybrid、Hybrid+Rerank 的查询输出，避免 Demo 只有人工点击验证。

**放弃方案：** 直接把加载配置、构建 retriever、生成回答全部写进 `streamlit_app.py`。

**取舍：** 多一个文件，但职责更清晰，也便于后续接入真实 LLM 生成时复用服务层。

## 2026-06-07：评估脚本必须复用 retriever factory

**决策：** `scripts/compare_retrievers.py` 和 `scripts/run_eval.py` 构建 Dense retriever 时统一使用 `src.retrievers.factory.build_retriever_from_chunks`。

**原因：** `configs/bge_faiss.yaml` 通过 `retriever.backend=faiss` 表示正式 Dense retrieval 应使用 FAISS。如果评估脚本绕过 factory 直接调用 `DenseRetriever.from_chunks`，BGE 评估会使用 BGE embedding，但不会真正走 FAISS backend，导致 README 和实验报告中 “BGE+FAISS” 的表述不够严谨。

**放弃方案：** 只在 `build_index.py` 和 `run_query.py` 支持 FAISS，而评估脚本继续使用 numpy dense retriever。

**取舍：** 评估脚本多一个可测试的 `build_retrievers` helper，但配置语义在查询、构建索引和评估三类入口中保持一致。

## 2026-06-07：README 区分当前本地基线与后续真实 LLM 评估

**决策：** README 前半段不再把当前 `llm_only` 描述为“直接让模型回答”，而是明确为无检索本地基线；同时把当前答案级记录和后续人工 / 真实 LLM 生成指标分开说明。

**原因：** 当前回答层是抽取式组装，`llm_only` 不调用真实生成模型。如果 README 先写成完整 LLM-only 和生成指标，读者容易误以为项目已经完成真实生成质量评估。

**放弃方案：** 只在 README 后半段用注意事项澄清。

**取舍：** 前半段展示更保守，但更符合项目真实状态，也更适合面试时解释项目边界。
