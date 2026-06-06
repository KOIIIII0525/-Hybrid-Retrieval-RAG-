# RAG 评估外部笔记

source_origin: external

## 用途

本文件用于补充 RAG 评估相关的外部视角，作为自有项目资料之外的对照知识。

## 常见评估维度

RAG 系统不能只看最终答案是否“看起来合理”。至少需要拆成两个层面：

1. 检索是否找到了正确上下文。
2. 生成是否忠实使用了上下文。

检索层面可以观察 top-k hit rate、source hit rate、context precision、context recall。

生成层面可以观察 answer relevance、faithfulness、refusal accuracy 和人工正确性评分。

## 失败归因

如果 gold source 没有进入 top-k，优先检查检索器、chunk 切分和 query 表达。

如果 gold source 已经进入 top-k，但答案仍然错误，优先检查 prompt、上下文排序、模型能力和拒答策略。

如果无依据问题被模型回答，说明拒答机制或上下文充分性判断需要加强。

