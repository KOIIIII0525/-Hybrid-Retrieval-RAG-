# 失败案例分析

本报告由 `scripts/run_eval.py` 基于 `results/rag_answer_compare.jsonl` 生成。当前回答层是基于检索上下文的抽取式组装，不是真正 LLM 生成；`llm_only` 是无检索本地基线，用于标记没有知识库证据时的保守表现。

## 按实验组汇总

| 组别 | 记录数 | 可回答题命中率 | 拒答准确率 | supported | retrieval_miss | over_refusal | missed_refusal |
|---|---:|---:|---:|---:|---:|---:|---:|
| bm25 | 30 | 0.4815 | 1.0000 | 12 | 14 | 1 | 0 |
| dense | 30 | 0.4074 | 1.0000 | 10 | 16 | 1 | 0 |
| hybrid | 30 | 0.4815 | 1.0000 | 13 | 14 | 0 | 0 |
| hybrid_rerank | 30 | 0.4444 | 1.0000 | 12 | 15 | 0 | 0 |
| llm_only | 30 | 0.0000 | 1.0000 | 0 | 27 | 0 | 0 |

## 按资料范围汇总

| 范围 | 记录数 | retrieval_miss | over_refusal | correct_refusal | 说明 |
|---|---:|---:|---:|---:|---|
| knowledge_base | 65 | 35 | 2 | 0 | 默认知识库内资料。 |
| mixed | 25 | 6 | 0 | 0 | 同一问题混合多个范围。 |
| no_gold_source | 15 | 0 | 0 | 15 | 拒答题或无 gold source。 |
| project_governance | 45 | 45 | 0 | 0 | 根目录 README / PROJECT_MEMORY / docs，默认不在 knowledge_base_dir 内。 |

## 按来源类型汇总

| 来源类型 | 记录数 | retrieval_miss | supported |
|---|---:|---:|---:|
| external | 25 | 6 | 19 |
| none | 15 | 0 | 0 |
| project_governance | 70 | 51 | 19 |
| self_notes | 25 | 5 | 19 |
| self_project | 60 | 34 | 25 |

## 代表性失败样例

- `q001` / `llm_only` / `retrieval_miss`
  - 问题：QLoRA 和 LoRA 的核心区别是什么？
  - gold_sources：knowledge_base/interview_notes/dpo_interview_notes.md, knowledge_base/project_docs/README.md
  - retrieved_sources：无
- `q002` / `llm_only` / `retrieval_miss`
  - 问题：这个后训练项目使用的基座模型是什么？
  - gold_sources：knowledge_base/project_docs/README.md, knowledge_base/configs/lora_qwen_0.5b.yaml
  - retrieved_sources：无
- `q002` / `bm25` / `retrieval_miss`
  - 问题：这个后训练项目使用的基座模型是什么？
  - gold_sources：knowledge_base/project_docs/README.md, knowledge_base/configs/lora_qwen_0.5b.yaml
  - retrieved_sources：knowledge_base/interview_notes/dpo_interview_notes.md, knowledge_base/interview_notes/dpo_interview_notes.md, knowledge_base/interview_notes/dpo_interview_notes.md, knowledge_base/interview_notes/dpo_interview_notes.md, knowledge_base/interview_notes/dpo_interview_notes.md
- `q002` / `dense` / `retrieval_miss`
  - 问题：这个后训练项目使用的基座模型是什么？
  - gold_sources：knowledge_base/project_docs/README.md, knowledge_base/configs/lora_qwen_0.5b.yaml
  - retrieved_sources：knowledge_base/interview_notes/dpo_interview_notes.md, knowledge_base/interview_notes/dpo_interview_notes.md, knowledge_base/interview_notes/dpo_interview_notes.md, knowledge_base/interview_notes/dpo_interview_notes.md, knowledge_base/interview_notes/dpo_interview_notes.md
- `q002` / `hybrid` / `retrieval_miss`
  - 问题：这个后训练项目使用的基座模型是什么？
  - gold_sources：knowledge_base/project_docs/README.md, knowledge_base/configs/lora_qwen_0.5b.yaml
  - retrieved_sources：knowledge_base/interview_notes/dpo_interview_notes.md, knowledge_base/interview_notes/dpo_interview_notes.md, knowledge_base/interview_notes/dpo_interview_notes.md, knowledge_base/interview_notes/dpo_interview_notes.md, knowledge_base/interview_notes/dpo_interview_notes.md
- `q002` / `hybrid_rerank` / `retrieval_miss`
  - 问题：这个后训练项目使用的基座模型是什么？
  - gold_sources：knowledge_base/project_docs/README.md, knowledge_base/configs/lora_qwen_0.5b.yaml
  - retrieved_sources：knowledge_base/interview_notes/dpo_interview_notes.md, knowledge_base/interview_notes/dpo_interview_notes.md, knowledge_base/interview_notes/dpo_interview_notes.md, knowledge_base/interview_notes/dpo_interview_notes.md, knowledge_base/interview_notes/dpo_interview_notes.md
- `q003` / `llm_only` / `retrieval_miss`
  - 问题：SFT 训练脚本的入口命令在哪里可以找到？
  - gold_sources：knowledge_base/project_docs/README.md, knowledge_base/code_repo/scripts/train_lora.py
  - retrieved_sources：无
- `q003` / `bm25` / `retrieval_miss`
  - 问题：SFT 训练脚本的入口命令在哪里可以找到？
  - gold_sources：knowledge_base/project_docs/README.md, knowledge_base/code_repo/scripts/train_lora.py
  - retrieved_sources：knowledge_base/project_docs/progress.md, knowledge_base/project_docs/progress.md, knowledge_base/project_docs/error_log.md, knowledge_base/project_docs/progress.md, knowledge_base/project_docs/progress.md
- `q003` / `dense` / `retrieval_miss`
  - 问题：SFT 训练脚本的入口命令在哪里可以找到？
  - gold_sources：knowledge_base/project_docs/README.md, knowledge_base/code_repo/scripts/train_lora.py
  - retrieved_sources：knowledge_base/project_docs/progress.md, knowledge_base/interview_notes/dpo_interview_notes.md, knowledge_base/interview_notes/dpo_interview_notes.md, knowledge_base/interview_notes/dpo_interview_notes.md, knowledge_base/interview_notes/dpo_interview_notes.md
- `q003` / `hybrid` / `retrieval_miss`
  - 问题：SFT 训练脚本的入口命令在哪里可以找到？
  - gold_sources：knowledge_base/project_docs/README.md, knowledge_base/code_repo/scripts/train_lora.py
  - retrieved_sources：knowledge_base/project_docs/progress.md, knowledge_base/project_docs/progress.md, knowledge_base/interview_notes/dpo_interview_notes.md, knowledge_base/interview_notes/dpo_interview_notes.md, knowledge_base/interview_notes/dpo_interview_notes.md
- `q003` / `hybrid_rerank` / `retrieval_miss`
  - 问题：SFT 训练脚本的入口命令在哪里可以找到？
  - gold_sources：knowledge_base/project_docs/README.md, knowledge_base/code_repo/scripts/train_lora.py
  - retrieved_sources：knowledge_base/project_docs/error_log.md, knowledge_base/interview_notes/dpo_interview_notes.md, knowledge_base/interview_notes/dpo_interview_notes.md, knowledge_base/interview_notes/dpo_interview_notes.md, knowledge_base/interview_notes/dpo_interview_notes.md
- `q004` / `llm_only` / `retrieval_miss`
  - 问题：DPO 训练阶段主要使用哪类数据？
  - gold_sources：knowledge_base/interview_notes/dpo_interview_notes.md, knowledge_base/code_repo/scripts/prepare_preference_data.py
  - retrieved_sources：无

## Review 备注

- `supported_answer_candidate` 只表示检索命中且回答未拒答，仍需人工检查答案是否完整、是否有过度抽取。
- 主评估集中治理文档类问题如果未命中，不能直接解释为检索算法失败；默认配置只加载 `knowledge_base/`。
- 当前 lexical reranker 是轻量 baseline，若指标下降，应记录为重排策略风险，而不是调参掩盖。
