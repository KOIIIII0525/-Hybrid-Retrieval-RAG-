from __future__ import annotations

from pathlib import Path
import sys

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.query_service import available_retrievers, load_demo_context, run_demo_query


EXAMPLE_QUESTIONS = [
    "QLoRA 和 DPO 项目做了哪些实验？",
    "DPO 训练阶段主要使用哪类数据？",
    "这个项目是否实际使用了 PPO 进行训练？",
    "项目是否部署到了线上并支持多用户权限管理？",
]


st.set_page_config(
    page_title="Hybrid RAG Evaluation Demo",
    layout="wide",
)


@st.cache_resource(show_spinner=False)
def get_context(config_path: str):
    return load_demo_context(config_path)


st.title("Hybrid RAG Evaluation Demo")
st.caption("面向 Qwen2.5 QLoRA/DPO 后训练知识库的检索评测 Demo")

with st.sidebar:
    st.header("设置")
    config_path = st.text_input("配置文件", value="configs/default.yaml")
    top_k = st.slider("Top-k", min_value=1, max_value=10, value=5)
    st.markdown("默认配置使用 hash embedding，适合本地快速演示。")

try:
    context = get_context(config_path)
except Exception as exc:  # pragma: no cover - Streamlit runtime display path.
    st.error(f"加载 Demo 失败：{exc}")
    st.stop()

retriever_names = available_retrievers(context)
selected_retriever = st.sidebar.selectbox("检索策略", retriever_names, index=retriever_names.index("hybrid"))

left, right = st.columns([2, 1])
with left:
    question = st.text_area("问题", value=EXAMPLE_QUESTIONS[0], height=100)
with right:
    st.markdown("示例问题")
    for example in EXAMPLE_QUESTIONS:
        if st.button(example, use_container_width=True):
            question = example

if st.button("运行查询", type="primary"):
    try:
        response = run_demo_query(context, question, retriever_name=selected_retriever, top_k=top_k)
    except Exception as exc:  # pragma: no cover - Streamlit runtime display path.
        st.error(f"查询失败：{exc}")
        st.stop()

    status = "拒答" if response.refused else "已回答"
    st.subheader(f"回答状态：{status}")
    st.markdown(response.answer)

    if response.citations:
        st.subheader("引用")
        for citation in response.citations:
            st.code(citation, language="text")

    st.subheader("Top-k 检索结果")
    for result in response.results:
        line_range = ""
        if result["start_line"] is not None and result["end_line"] is not None:
            line_range = f" lines {result['start_line']}-{result['end_line']}"
        with st.expander(
            f"#{result['rank']} {result['source_path']}{line_range} | score={result['score']:.4f}",
            expanded=result["rank"] == 1,
        ):
            st.caption(f"{result['chunk_id']} · {result['source_origin']}")
            st.write(result["text"])
else:
    st.info("输入问题并点击运行查询。")
