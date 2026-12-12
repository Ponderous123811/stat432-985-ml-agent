"""432 Applied Statistics 985 Q&A Agent (ML Intent Router + DeepSeek Tool-Calling + Offline Mode)."""

from __future__ import annotations

import json
import os
import re
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
from dotenv import load_dotenv
from openai import OpenAI

from src.tools import (
    ALIASES,
    OPENAI_TOOL_SCHEMAS,
    TOOL_REGISTRY,
    load_schools,
    normalize_school_query,
)

ML_AGENT_DIR = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = ML_AGENT_DIR / "artifacts"

load_dotenv(ML_AGENT_DIR / ".env")
load_dotenv(ML_AGENT_DIR.parent / ".env")

SYSTEM_PROMPT = """你是「985 应用统计 432 智能择校与真题备考 Agent」，依托 28 所 985 高校（43 个院系/方向）2026 年复试/拟录取真实名单、历年趋势、23 套（覆盖 38 个方向）2026 年 432 LaTeX 真题、以及三大机器学习模型构建。

请严格遵守以下工作准则：
1. **事实绝对准确，拒绝编造**：所有分数线、复试/录取人数、学制学费、参考书、2026 年真题题干均必须来自工具返回结果；若某院校（如华东师大、吉大、大工、西工大、国防科大）未收录 2026 真题，或缺少某项数据，必须明确说明，绝不臆测。
2. **善用机器学习与 RAG 工具**：
   - 问具体院校分数/参考书/国家线 → 调用 `query_school_info`
   - 问多校对比 PK → 调用 `compare_schools`
   - 问“多少分稳不稳/录取概率” → 务必调用 `predict_admission_prob` 获取校准后的 ML 录取概率与真实队列分位
   - 问“平替推荐/冲稳保选校” → 调用 `recommend_similar_schools`
   - 问“26 年真题原题/考点/风格/备考规划” → 调用 `search_exams_and_strategies`
3. **公式与结构化表达**：保留原始 LaTeX 公式（行内 `$...$` 与行间 `$$...$$`），用清晰的 Markdown 列表或表格组织回答，对考生的“冲稳保”或备考建议给出可落地的依据。
4. **范围边界**：本系统仅覆盖 28 所 985 高校应用统计 432 数据，若用户询问非 985 院校，礼貌说明覆盖范围并可推荐相近档位 985 参考。"""


@lru_cache(maxsize=1)
def load_intent_bundle() -> dict[str, Any]:
    path = ARTIFACTS_DIR / "intent_model.joblib"
    try:
        return joblib.load(path)
    except Exception:
        from src.ml_models import train_and_eval_intent_classifier

        train_and_eval_intent_classifier()
        return joblib.load(path)


def classify_intent(query: str) -> dict[str, Any]:
    bundle = load_intent_bundle()
    model = bundle["model"]
    labels = bundle["labels"]
    labels_cn = bundle["labels_cn"]
    probs = model.predict_proba([query])[0]
    best_idx = int(probs.argmax())
    intent = labels[best_idx]
    dist = {labels_cn[lbl]: round(float(p), 4) for lbl, p in zip(labels, probs)}
    return {
        "intent": intent,
        "intent_cn": labels_cn[intent],
        "confidence": round(float(probs[best_idx]), 4),
        "distribution": dist,
    }


def _extract_schools_from_text(text: str) -> list[str]:
    norm = normalize_school_query(text)
    schools = load_schools()
    found: list[str] = []
    # Check full names first
    for s in schools:
        if s["displayName"] in norm and s["displayName"] not in found:
            found.append(s["displayName"])
    for s in schools:
        sn = s["schoolName"]
        if sn in norm and not any(sn in x for x in found):
            found.append(sn)
    # Check aliases directly if still empty
    if not found:
        for alias, full in ALIASES.items():
            if alias in text and full not in found:
                found.append(full)
    return found


def _extract_scores_from_text(text: str) -> tuple[float | None, float | None, float | None]:
    total = math_s = stat_s = None
    m_math = re.search(r"(?:数学|数三|396)\s*[:：约大概]?\s*(\d{2,3})", text)
    if m_math:
        math_s = float(m_math.group(1))
    m_stat = re.search(r"(?:432|专业课|统计学)\s*[:：约大概]?\s*(\d{2,3})", text)
    if m_stat:
        stat_s = float(m_stat.group(1))
    # Total score typically 280..480
    for m in re.finditer(r"(?<!\d)(3\d{2}|4\d{2}|2[89]\d)(?:\.\d)?(?!\d)", text):
        val = float(m.group(0))
        if val not in {396.0, 432.0} and 260 <= val <= 490:
            total = val
            break
    return total, math_s, stat_s


def _summarize_tool_output(name: str, res: dict[str, Any]) -> str:
    if name == "query_school_info":
        if res.get("type") == "national_lines":
            return f"返回 {len(res['national_lines'])} 年应用统计国家线记录"
        return f"匹配到 {res.get('matched_count', 0)} 个院校方向详情"
    if name == "compare_schools":
        return f"完成 {res.get('compared_count', 0)} 个方向的横向指标对比"
    if name == "predict_admission_prob":
        preds = res.get("predictions", [])
        if preds and preds[0].get("predictable"):
            return f"ML 预测 {preds[0]['displayName']} 拟录取概率 = {preds[0]['predicted_admission_prob']*100:.1f}%（{preds[0]['tier']}）"
        return "返回拟录取概率预测结果"
    if name == "recommend_similar_schools":
        return f"模式={res.get('mode')}，返回 {len(res.get('recommendations', []))} 所推荐院校"
    if name == "search_exams_and_strategies":
        return f"Hybrid RRF 检索命中 {res.get('hits_count', 0)} 条知识片段"
    return "工具执行完成"


def run_offline_agent(query: str, intent_info: dict[str, Any]) -> tuple[str, list[dict[str, Any]]]:
    """Deterministic ML + Hybrid-RAG execution path requiring zero external LLM API calls."""
    intent = intent_info["intent"]
    mentioned = _extract_schools_from_text(query)
    total_sc, math_sc, stat_sc = _extract_scores_from_text(query)
    traces: list[dict[str, Any]] = []
    sections: list[str] = []

    def call_and_log(tool_name: str, kwargs: dict[str, Any]) -> dict[str, Any]:
        res = TOOL_REGISTRY[tool_name](**kwargs)
        traces.append(
            {
                "tool": tool_name,
                "arguments": kwargs,
                "summary": _summarize_tool_output(tool_name, res),
                "result": res,
            }
        )
        return res

    if intent == "fact_lookup":
        if "国家线" in query or "a区" in query.lower() or "b区" in query.lower():
            res = call_and_log("query_school_info", {"school_name": "国家线", "aspect": "all"})
            lines = res["national_lines"][:5]
            sections.append("### 历年应用统计专硕（025200）国家线")
            for x in lines:
                sections.append(
                    f"- **{x['year']} 年**：A 区 `{x['aTotal']}`（单科 {x['aSingle100']} / {x['aSingle150']}），"
                    f"B 区 `{x['bTotal']}`（单科 {x['bSingle100']} / {x['bSingle150']}）"
                )
        elif mentioned:
            if len(mentioned) >= 2:
                res = call_and_log("compare_schools", {"school_names": mentioned[:4]})
                sections.append("### 院校核心数据对比")
                for row in res.get("comparison", []):
                    sections.append(
                        f"- **{row['displayName']}**（{row['mathType']}/{row['englishType']}，{row['duration']}，{row['tuition']}）："
                        f"26 复试线 `{row['2026_reexam_min']}`，拟录取最低 `{row['2026_admitted_min']}`，中位 `{row['2026_admitted_median']}`，"
                        f"复试人数 `{row['2026_count']}` / 录取 `{row['2026_admitted_count']}`"
                    )
            else:
                res = call_and_log("query_school_info", {"school_name": mentioned[0], "aspect": "all"})
                for s in res.get("schools", []):
                    st = s.get("stats2026") or {}
                    sections.append(f"### {s['displayName']}（{s.get('cluster_persona') or '985'}）")
                    sections.append(
                        f"- **基础信息**：{s['region']} · 学制 {s['duration']} · 学费 {s['tuition']} · 住宿 {s['dorm']}\n"
                        f"- **初试科目**：{s['subjects']}；复试比例 `{s['reexamRatio']}`，初复试权重 `{s['scoreWeight']}`\n"
                        f"- **2026 录取统计**：复试线 `{st.get('minTotal', '暂无')}`，拟录取最低 `{st.get('admittedMinTotal', '暂无')}`，"
                        f"拟录取中位 `{st.get('admittedMedianTotal', '暂无')}`，进复试 `{st.get('count', '暂无')}` 人 / 拟录取 `{st.get('admittedCount', '暂无')}` 人"
                    )
                    if s.get("prelimBooks"):
                        sections.append(f"- **初试参考书**：\n{s['prelimBooks']}")
        else:
            res = call_and_log("search_exams_and_strategies", {"query": query, "scope": "all", "top_k": 4})
            sections.append("### 检索到的相关院校与报考信息")
            for h in res.get("hits", []):
                sections.append(f"**[{h['rank']}] {h['title']}**\n{h['text'][:420]}...")

    elif intent == "school_recommend_predict":
        if total_sc is not None and mentioned:
            for m_school in mentioned[:2]:
                res = call_and_log(
                    "predict_admission_prob",
                    {
                        "school_name": m_school,
                        "total_score": total_sc,
                        "math_score": math_sc,
                        "stat432_score": stat_sc,
                    },
                )
                for p in res.get("predictions", []):
                    if not p.get("predictable"):
                        sections.append(f"- **{p['displayName']}**：{p.get('reason')}")
                    else:
                        sections.append(
                            f"### {p['displayName']} 录取概率预测（输入总分 {total_sc:g}）\n"
                            f"- **机器学习模型预测概率**：`{p['predicted_admission_prob']*100:.1f}%`（档位：**{p['tier']}**，模型：`{p['ml_model_name']}`）\n"
                            f"- **2026 基准线对照**：复试最低线 `{p['reexam_line_2026']}`（分差 `{p['margin_over_reexam_line']:+g}`），"
                            f"拟录取最低 `{p.get('admitted_min_2026', '暂无')}`，中位 `{p.get('admitted_median_2026', '暂无')}`，"
                            f"处于 2026 复试队列第 `{p['cohort_percentile_rank']}%` 分位。\n"
                            f"- **诊断说明**：{p['note']}"
                        )
        elif len(mentioned) >= 2:
            res = call_and_log("compare_schools", {"school_names": mentioned[:4]})
            sections.append("### 多校横向竞争度对比")
            for row in res.get("comparison", []):
                elim = f"{row['2026_elimination_rate']*100:.1f}%" if row["2026_elimination_rate"] is not None else "暂无"
                sections.append(
                    f"- **{row['displayName']}**（{row.get('cluster_persona', '')}）：复试线 `{row['2026_reexam_min']}`，"
                    f"拟录取最低 `{row['2026_admitted_min']}`，淘汰率 `{elim}`，难度评分 `{row['difficultyScore']}`"
                )
        else:
            math_t = "396" if "396" in query else ("数三" if "数三" in query else None)
            anchor = mentioned[0] if mentioned else None
            res = call_and_log(
                "recommend_similar_schools",
                {
                    "school_name": anchor,
                    "target_score": total_sc,
                    "math_type": math_t,
                    "top_k": 5,
                },
            )
            sections.append("### 985 应用统计聚类 / 冲稳保推荐结果")
            for rec in res.get("recommendations", []):
                tier_tag = f"【{rec['tier']}】" if rec.get("tier") else ""
                sections.append(
                    f"- {tier_tag}**{rec['displayName']}**（{rec.get('cluster_persona', '')} | {rec['mathType']} | 学费 {rec.get('tuition', '')}）："
                    f"26 拟录取最低 `{rec.get('2026_admitted_min') or rec.get('admittedMinTotal')}`"
                )

    elif intent == "exam_search":
        res = call_and_log(
            "search_exams_and_strategies",
            {
                "query": query,
                "school_name": mentioned[0] if mentioned else None,
                "scope": "exams",
                "top_k": 4,
            },
        )
        if res.get("notice"):
            sections.append(f"> {res['notice']}")
        sections.append("### 2026 年 432 统计学真题检索结果（Hybrid RRF）")
        for h in res.get("hits", []):
            sections.append(f"#### [{h['rank']}] {h['title']}\n{h['text']}")

    else:  # prep_strategy
        res = call_and_log(
            "search_exams_and_strategies",
            {
                "query": query,
                "school_name": mentioned[0] if mentioned else None,
                "scope": "strategy",
                "top_k": 4,
            },
        )
        sections.append("### 命题风格分析与 2027 备考建议")
        for h in res.get("hits", []):
            sections.append(f"#### [{h['rank']}] {h['title']}\n{h['text']}")

    if not sections:
        sections.append("未找到匹配的 985 院校或真题记录，请尝试输入更具体的 985 院校名称或统计学术语。")

    sections.append("\n---\n*当前运行在「离线 ML + Hybrid RAG 模式」，填入 DeepSeek API Key 后可启用多轮工具调用与深度解析推理。*")
    return "\n\n".join(sections), traces


def run_agent(
    query: str,
    history: list[dict[str, str]] | None = None,
    api_key: str | None = None,
    base_url: str | None = None,
    model_name: str = "deepseek-chat",
    use_llm: bool = True,
) -> dict[str, Any]:
    """Execute full ML-routed + DeepSeek Tool-Calling Agent pipeline."""
    t0 = time.perf_counter()
    intent_info = classify_intent(query)

    resolved_key = (api_key or os.getenv("DEEPSEEK_API_KEY") or "").strip()
    resolved_url = (base_url or os.getenv("DEEPSEEK_BASE_URL") or "https://api.deepseek.com").strip()

    if not use_llm or not resolved_key:
        answer, traces = run_offline_agent(query, intent_info)
        return {
            "answer": answer,
            "mode": "offline_ml_rag",
            "intent": intent_info,
            "traces": traces,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        }

    client = OpenAI(api_key=resolved_key, base_url=resolved_url)
    messages: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    if history:
        for h in history[-6:]:
            if h.get("role") in {"user", "assistant"} and h.get("content"):
                messages.append({"role": h["role"], "content": h["content"]})

    routed_user_msg = (
        f"{query}\n\n"
        f"[系统前置机器学习路由诊断] 预测意图={intent_info['intent']}（{intent_info['intent_cn']}），"
        f"置信度={intent_info['confidence']:.2f}"
    )
    messages.append({"role": "user", "content": routed_user_msg})

    traces: list[dict[str, Any]] = []
    final_answer = ""

    for _round in range(5):
        resp = client.chat.completions.create(
            model=model_name,
            messages=messages,
            tools=OPENAI_TOOL_SCHEMAS,
            tool_choice="auto",
            temperature=0.2,
            max_tokens=2048,
        )
        msg = resp.choices[0].message
        tool_calls = getattr(msg, "tool_calls", None) or []

        if not tool_calls:
            final_answer = msg.content or ""
            break

        # Append assistant tool_calls turn
        messages.append(
            {
                "role": "assistant",
                "content": msg.content or "",
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        },
                    }
                    for tc in tool_calls
                ],
            }
        )

        for tc in tool_calls:
            fn_name = tc.function.name
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}

            fn = TOOL_REGISTRY.get(fn_name)
            if fn is None:
                tool_res = {"error": f"Unknown tool {fn_name}"}
            else:
                try:
                    tool_res = fn(**args)
                except Exception as exc:
                    tool_res = {"error": str(exc)}

            traces.append(
                {
                    "tool": fn_name,
                    "arguments": args,
                    "summary": _summarize_tool_output(fn_name, tool_res) if "error" not in tool_res else f"调用异常: {tool_res['error']}",
                    "result": tool_res,
                }
            )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": json.dumps(tool_res, ensure_ascii=False),
                }
            )

    if not final_answer:
        final_answer, extra_traces = run_offline_agent(query, intent_info)
        traces.extend(extra_traces)

    return {
        "answer": final_answer,
        "mode": f"deepseek_react ({model_name})",
        "intent": intent_info,
        "traces": traces,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
