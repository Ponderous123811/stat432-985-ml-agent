"""Page 1: Interactive 985 Applied Statistics 432 Q&A Agent."""

from __future__ import annotations

import json
import uuid
from typing import Any

import pandas as pd
import streamlit as st

from src.agent import run_agent

SUGGESTIONS = {
    ":blue[:material/analytics:] 395分报复旦大数据学院稳吗？": "我初试总分395分，数学三135分、432专业课128分，报考复旦大学大数据学院录取概率多大？",
    ":green[:material/functions:] 清华26真题贝叶斯与极限分布": "找出清华大学2026年432真题里考察先验/后验分布或极限分布的原题题干",
    ":orange[:material/compare:] 人大统计院 vs 南开 vs 厦大": "对比中国人民大学统计学院、南开大学和厦门大学2026年分数线、复试淘汰率与难度差异",
    ":violet[:material/route:] 吉林大学同梯队985平替推荐": "和吉林大学432难度及分数门槛相近的985平替院校有哪些？怎么规划备考？",
}


def _build_prob_chart(preds: list[dict[str, Any]]) -> tuple[dict[str, Any], str] | None:
    valid = [p for p in preds if p.get("predictable")]
    if not valid:
        return None
    df = pd.DataFrame(
        [
            {
                "院校方向": p["displayName"].replace(" · ", "\n"),
                "预测录取概率": round(p["predicted_admission_prob"], 4),
                "队列初试分位": round(p["cohort_percentile_rank"] / 100.0, 4),
            }
            for p in valid
        ]
    )
    option = {
        "legend": {},
        "tooltip": {"trigger": "axis", "valueFormatter": "percent"},
        "dataset": {"source": df},
        "xAxis": {"type": "category"},
        "yAxis": {"type": "value", "min": 0, "max": 1, "axisLabel": {"formatter": "percent"}},
        "series": [
            {"type": "bar", "name": "ML预测录取概率"},
            {"type": "bar", "name": "2026队列初试分位"},
        ],
    }
    alt = f"机器学习预测拟录取概率与2026初试分位对比：{valid[0]['displayName']}预测概率 {valid[0]['predicted_admission_prob']*100:.1f}%"
    return option, alt


def _render_agent_steps(msg: dict[str, Any]) -> None:
    steps = msg.get("steps") or []
    intent_info = msg.get("intent")
    if not steps and not intent_info:
        return
    sec = msg.get("elapsed_sec", 0.0)
    mode_tag = msg.get("mode", "offline_ml_rag")
    label = f"已完成路由与 {len(steps)} 步工具调用（耗时 {sec:.2f}s · {mode_tag}）"
    with st.status(label, type="compact", state="complete"):
        if intent_info:
            with st.status(
                f"意图路由（Calibrated LinearSVC）：{intent_info['intent_cn']}（置信度 {intent_info['confidence']*100:.1f}%）",
                type="step",
                state="complete",
            ):
                st.json(intent_info["distribution"])
        for step in steps:
            with st.status(f"工具 `{step['tool']}` → {step['summary']}", type="step", state="complete"):
                st.caption(f"参数：`{json.dumps(step['arguments'], ensure_ascii=False)}`")
                st.json(step["result"])


st.title("985 应用统计 432 智能问答 Agent", icon=":material/chat:", anchor=False)
st.caption("集成意图分类器 + GroupKFold 校准录取概率模型 + K-Means 院校聚类 + 公式感知 Hybrid RRF 检索。")

open_id = st.session_state.chat_id
messages: list[dict[str, Any]] = st.session_state.chats.setdefault(open_id, [])

for msg in messages:
    with st.chat_message(msg["role"]):
        if msg["role"] == "assistant":
            _render_agent_steps(msg)
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            if chart := msg.get("chart"):
                st.echarts_chart(
                    chart,
                    height=260,
                    alt=msg.get("chart_alt", "候选院校预测录取概率与初试分位对比"),
                    key=f"chat_chart_{msg['id']}",
                )
            st.feedback("thumbs", key=f"fb_{msg['id']}", persist_state="session")

prompt = st.chat_input(
    "输入你的问题（如：390分考复旦大数据稳吗？/ 查清华26年极大似然真题 / 对比南开与厦大）",
    submit_mode="disable",
    key="qa_chat_input",
)

if not messages:
    suggestions_slot = st.empty()
    picked = suggestions_slot.pills(
        "快速体验示例提问：",
        list(SUGGESTIONS.keys()),
        key=f"suggest_{open_id}",
    )
    if picked:
        prompt = SUGGESTIONS[picked]
    if prompt:
        suggestions_slot.empty()

if prompt:
    user_msg = {"id": uuid.uuid4().hex, "role": "user", "content": prompt}
    messages.append(user_msg)
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.status(":shimmer[正在进行意图识别、工具调度与 Hybrid RAG 检索...]", type="compact") as status:
            history_payload = [
                {"role": m["role"], "content": m["content"]}
                for m in messages[:-1]
            ]
            res = run_agent(
                query=prompt,
                history=history_payload,
                api_key=st.session_state.get("api_key_input"),
                model_name=st.session_state.get("deepseek_model", "deepseek-chat"),
                use_llm=bool(st.session_state.get("use_llm_agent", True)),
            )
            intent_info = res["intent"]
            with st.status(
                f"意图路由（Calibrated LinearSVC）：{intent_info['intent_cn']}（置信度 {intent_info['confidence']*100:.1f}%）",
                type="step",
                state="complete",
            ):
                st.json(intent_info["distribution"])

            chart_spec = None
            chart_alt = ""
            for tr in res["traces"]:
                with st.status(f"工具 `{tr['tool']}` → {tr['summary']}", type="step", state="complete"):
                    st.caption(f"参数：`{json.dumps(tr['arguments'], ensure_ascii=False)}`")
                    st.json(tr["result"])
                if tr["tool"] == "predict_admission_prob" and tr["result"].get("predictions"):
                    built = _build_prob_chart(tr["result"]["predictions"])
                    if built:
                        chart_spec, chart_alt = built

            status.update(
                label=f"已完成路由与 {len(res['traces'])} 步工具调用（耗时 {res['elapsed_sec']:.2f}s · {res['mode']}）",
                state="complete",
            )

        st.markdown(res["answer"])
        msg_id = uuid.uuid4().hex
        if chart_spec:
            st.echarts_chart(
                chart_spec,
                height=260,
                alt=chart_alt,
                key=f"chat_chart_{msg_id}",
            )

    messages.append(
        {
            "id": msg_id,
            "role": "assistant",
            "content": res["answer"],
            "mode": res["mode"],
            "intent": res["intent"],
            "steps": res["traces"],
            "elapsed_sec": res["elapsed_sec"],
            "chart": chart_spec,
            "chart_alt": chart_alt,
        }
    )
    # Move active chat to top in sidebar order
    st.session_state.chats[open_id] = st.session_state.chats.pop(open_id)
    st.rerun()
