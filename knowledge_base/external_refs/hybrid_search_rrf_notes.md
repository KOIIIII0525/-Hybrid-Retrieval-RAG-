# Hybrid Search 与 RRF 外部笔记

source_origin: external

## 用途

本文件用于给 RAG 评估知识库加入少量外部对照内容，避免知识库完全由自有项目资料构成。

## Dense Retrieval 与 Sparse Retrieval 的互补性

Dense retrieval 依赖 embedding 表示语义相似度，适合处理同义改写、概念解释、自然语言问题。它的弱点是对函数名、配置字段、路径名、错误码等精确符号不一定敏感。

Sparse retrieval 以 BM25 为代表，依赖词面匹配和词频统计，适合检索明确出现的术语、变量名、文件路径、配置字段。

技术知识库 RAG 往往同时包含自然语言文档和代码/配置，因此只使用 Dense 或只使用 BM25 都可能有盲区。

## RRF 的意义

Reciprocal Rank Fusion 通过排名融合多个检索器的结果，不直接相加原始分数。这样可以避免 BM25 分数和向量相似度分数尺度不同导致的融合不稳定问题。

第一版 Hybrid Retrieval 使用 RRF，主要是为了稳健和易解释，而不是追求最优融合权重。

