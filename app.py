"""Main Streamlit entrypoint for 985 Applied Statistics 432 Q&A Agent & ML Dashboard."""

from __future__ import annotations

import os
import sys
import uuid
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

ML_AGENT_DIR = Path(__file__).resolve().parent
if str(ML_AGENT_DIR) not in sys.path:
    sys.path.insert(0, str(ML_AGENT_DIR))

load_dotenv(ML_AGENT_DIR / ".env")
load_dotenv(ML_AGENT_DIR.parent / ".env")

st.set_page_config(
    page_title="985 应统 432 智能问答 Agent & 机器学习实验台",
    page_icon=":material/school:",
    layout="wide",
)

def _get_config(key: str, default: str = "") -> str:
    val = os.getenv(key, "")
    if val:
        return val
    try:
        if key in st.secrets:
            return str(st.secrets[key])
    except Exception:
        pass
    return default


# Initialize shared session state once
if "chats" not in st.session_state:
    st.session_state.chats = {}
if "chat_id" not in st.session_state:
    st.session_state.chat_id = uuid.uuid4().hex
if st.session_state.chat_id not in st.session_state.chats:
    st.session_state.chats[st.session_state.chat_id] = []
if "api_key_input" not in st.session_state:
    st.session_state.api_key_input = _get_config("DEEPSEEK_API_KEY", "")
if "use_llm_agent" not in st.session_state:
    st.session_state.use_llm_agent = bool(st.session_state.api_key_input.strip())
if "deepseek_model" not in st.session_state:
    st.session_state.deepseek_model = _get_config("DEEPSEEK_MODEL", "deepseek-chat")


def new_chat() -> None:
    if st.session_state.chats.get(st.session_state.chat_id):
        new_id = uuid.uuid4().hex
        st.session_state.chat_id = new_id
        st.session_state.chats[new_id] = []


def open_chat(cid: str) -> None:
    st.session_state.chat_id = cid


with st.sidebar:
    st.markdown("### :material/psychology: 985 应统 432 Agent")
    st.caption("覆盖 28 所 985 · 43 个方向 · 23 套 2026 LaTeX 真题 · 1,509 条名单样本")

    with st.container(border=True):
        st.markdown("**推理引擎配置**")
        api_key = st.text_input(
            "DeepSeek API Key",
            type="password",
            key="api_key_input",
            placeholder="sk-...",
            help="仅保存在当前浏览器会话内存中，用于调用 DeepSeek Tool-Calling Agent；留空可直接使用离线 ML + Hybrid RAG 模式。",
        )
        model_choice = st.segmented_control(
            "DeepSeek 模型",
            ["deepseek-chat", "deepseek-reasoner"],
            key="deepseek_model",
            required=True,
        )
        use_llm = st.toggle(
            "启用 DeepSeek Agent 推理",
            key="use_llm_agent",
            help="关闭时使用本地 ML 意图路由 + 精确工具 + Hybrid RAG 离线输出。",
        )
        if use_llm and not (api_key or "").strip():
            st.caption(":orange[:material/warning:] 未检测到 API Key，提问时将自动降级为离线 ML + RAG 模式。")
        elif use_llm:
            st.caption(f":green[:material/check_circle:] 已就绪（{model_choice}）")
        else:
            st.caption(":blue[:material/offline_bolt:] 当前为离线 ML + Hybrid RAG 模式")

    st.button(
        "新建对话",
        icon=":material/edit_square:",
        width="stretch",
        on_click=new_chat,
    )
    active_chats = [(cid, msgs) for cid, msgs in reversed(st.session_state.chats.items()) if msgs]
    if active_chats:
        st.caption("历史会话")
        with st.container(gap=None):
            for cid, msgs in active_chats[:10]:
                label = msgs[0]["content"][:32]
                st.button(
                    f"**{label}**" if cid == st.session_state.chat_id else label,
                    type="tertiary",
                    wrap=False,
                    key=f"hist_{cid}",
                    on_click=open_chat,
                    args=(cid,),
                )

page = st.navigation(
    [
        st.Page(
            "app_pages/qa_agent.py",
            title="智能问答 Agent",
            icon=":material/chat:",
            help="基于意图分类、机器学习录取预测、院校聚类推荐与公式感知 Hybrid RAG 的对话式 985 应统 432 助手。",
        ),
        st.Page(
            "app_pages/predictor_dashboard.py",
            title="录取预测与 985 聚类",
            icon=":material/insights:",
            help="交互式初试分数录取概率预测器与 K-Means 院校画像聚类可视化看板。",
        ),
        st.Page(
            "app_pages/ml_experiments.py",
            title="ML 与 RAG 实验评测",
            icon=":material/science:",
            help="展示监督意图分类、GroupKFold 录取概率校准、K-Means 聚类及 Hybrid RAG 消融实验结果。",
        ),
    ],
    position="top",
)

page.run()
