"""Deterministic + ML + Hybrid-RAG tool implementations and DeepSeek tool schemas."""

from __future__ import annotations

import json
import math
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.hybrid_rag import HybridRetriever
from src.ml_models import ADMISSION_FEATURES

ML_AGENT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ML_AGENT_DIR / "data"
ARTIFACTS_DIR = ML_AGENT_DIR / "artifacts"

ALIASES = {
    "清华": "清华大学",
    "人大": "中国人民大学",
    "民大": "中央民族大学",
    "东北大": "东北大学",
    "复旦": "复旦大学",
    "华师": "华东师范大学",
    "华师大": "华东师范大学",
    "华东师大": "华东师范大学",
    "上交": "上海交通大学",
    "交大": "上海交通大学",
    "南开": "南开大学",
    "南大": "南京大学",
    "厦大": "厦门大学",
    "中科大": "中国科学技术大学",
    "科大": "中国科学技术大学",
    "武大": "武汉大学",
    "浙大": "浙江大学",
    "中南": "中南大学",
    "中大": "中山大学",
    "哈工大": "哈尔滨工业大学",
    "吉大": "吉林大学",
    "大工": "大连理工大学",
    "北师": "北京师范大学",
    "北师大": "北京师范大学",
    "西交": "西安交通大学",
    "西工大": "西北工业大学",
    "川大": "四川大学",
    "重大": "重庆大学",
    "海大": "中国海洋大学",
    "山大": "山东大学",
    "国防科大": "国防科技大学",
}


@lru_cache(maxsize=1)
def load_schools() -> list[dict[str, Any]]:
    return json.loads((DATA_DIR / "schools.json").read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def load_national_lines() -> list[dict[str, Any]]:
    return json.loads((DATA_DIR / "national_lines.json").read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def load_roster_df() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "roster_samples.csv")


@lru_cache(maxsize=1)
def load_admission_bundle() -> dict[str, Any]:
    path = ARTIFACTS_DIR / "admission_model.joblib"
    try:
        return joblib.load(path)
    except Exception:
        from src.ml_models import train_and_eval_admission_predictor

        train_and_eval_admission_predictor()
        return joblib.load(path)


@lru_cache(maxsize=1)
def load_clusters_data() -> dict[str, Any]:
    return json.loads((ARTIFACTS_DIR / "school_clusters.json").read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def get_retriever() -> HybridRetriever:
    return HybridRetriever()


def normalize_school_query(q: str) -> str:
    s = (q or "").strip()
    for alias, full in sorted(ALIASES.items(), key=lambda x: len(x[0]), reverse=True):
        if alias in s and full not in s:
            s = s.replace(alias, full)
    return s


def match_schools(query: str) -> list[dict[str, Any]]:
    schools = load_schools()
    norm = normalize_school_query(query)
    if not norm:
        return []

    # Exact displayName or id match first
    for s in schools:
        if norm == s["id"] or norm == s["displayName"]:
            return [s]

    # Department + school match
    scored: list[tuple[int, dict[str, Any]]] = []
    tokens = [t for t in re.split(r"[\s·/，,]+", norm) if t]
    for s in schools:
        hay = f"{s['schoolName']} {s['department']} {s['displayName']}"
        score = 0
        if s["schoolName"] in norm:
            score += 5
        if s["department"] and s["department"] in norm:
            score += 6
        for t in tokens:
            if t in hay:
                score += len(t)
        if score > 0:
            scored.append((score, s))

    scored.sort(key=lambda x: x[0], reverse=True)
    if not scored:
        return []
    top_score = scored[0][0]
    # If department was specific (higher score), return top match; if university-wide (tied), return all its depts
    if top_score >= 10:
        return [s for sc, s in scored if sc >= top_score - 1]
    base_school = scored[0][1]["schoolName"]
    return [s for _, s in scored if s["schoolName"] == base_school]


def _parse_tuition_num(tuition_str: str | None) -> float | None:
    if not tuition_str:
        return None
    nums = re.findall(r"\d+(?:\.\d+)?", tuition_str)
    if not nums:
        return None
    val = float(nums[0])
    if "万" in tuition_str and val < 100:
        val *= 10000
    return val


def query_school_info(school_name: str, aspect: str = "all") -> dict[str, Any]:
    """Query exact admissions data, national lines, books, and historical series."""
    if any(k in school_name for k in ["国家线", "A区", "B区"]):
        return {
            "found": True,
            "type": "national_lines",
            "national_lines": load_national_lines(),
        }

    matched = match_schools(school_name)
    if not matched:
        return {
            "found": False,
            "message": f"未在 28 所 985（43 个方向）库中匹配到「{school_name}」。注意本系统仅覆盖 985 高校 432 应用统计数据。",
        }

    clusters_map = {c["id"]: c for c in load_clusters_data().get("schools", [])}
    out = []
    for s in matched:
        st = s.get("stats2026") or {}
        elim_rate = (
            round(1.0 - s["cohortAdmittedRate"], 4)
            if s.get("cohortAdmittedRate") is not None
            else None
        )
        cinfo = clusters_map.get(s["id"], {})
        item: dict[str, Any] = {
            "id": s["id"],
            "displayName": s["displayName"],
            "region": s["region"],
            "duration": s["duration"],
            "tuition": s["tuition"],
            "dorm": s["dorm"],
            "mathType": s["mathType"],
            "englishType": s["englishType"],
            "subjects": s["subjects"],
            "reexamRatio": s["reexamRatio"],
            "scoreWeight": s["scoreWeight"],
            "has2026Exam": s["has2026Exam"],
            "examSharedFrom": s["examSharedFrom"],
            "difficultyScore": s["difficultyScore"],
            "cluster_persona": cinfo.get("persona_label"),
        }
        if aspect in {"all", "stats", "scores"}:
            item["stats2026"] = st
            item["empiricalEliminationRate"] = elim_rate
            item["chartSeries"] = s.get("chartSeries")
        if aspect in {"all", "books", "reexam"}:
            item["prelimBooks"] = s.get("prelimBooks")
            item["reexamSubjects"] = s.get("reexamSubjects")
            item["reexamBooks"] = s.get("reexamBooks")
        if aspect in {"all", "style"} and s.get("styleSummary"):
            item["styleSummary"] = s["styleSummary"]
        out.append(item)

    return {"found": True, "matched_count": len(out), "schools": out}


def compare_schools(school_names: list[str]) -> dict[str, Any]:
    """Compare multiple 985 directions side-by-side on key admissions & competition metrics."""
    rows = []
    seen_ids = set()
    clusters_map = {c["id"]: c for c in load_clusters_data().get("schools", [])}
    unmatched = []
    for q in school_names:
        ms = match_schools(q)
        if not ms:
            unmatched.append(q)
            continue
        for s in ms:
            if s["id"] in seen_ids:
                continue
            seen_ids.add(s["id"])
            st = s.get("stats2026") or {}
            adm_rate = s.get("cohortAdmittedRate")
            rows.append(
                {
                    "displayName": s["displayName"],
                    "region": s["region"],
                    "duration": s["duration"],
                    "tuition": s["tuition"],
                    "dorm": s["dorm"],
                    "mathType": s["mathType"],
                    "englishType": s["englishType"],
                    "reexamRatio": s["reexamRatio"],
                    "scoreWeight": s["scoreWeight"],
                    "2026_reexam_min": st.get("minTotal"),
                    "2026_admitted_min": st.get("admittedMinTotal"),
                    "2026_admitted_median": st.get("admittedMedianTotal"),
                    "2026_count": st.get("count"),
                    "2026_admitted_count": st.get("admittedCount"),
                    "2026_elimination_rate": round(1.0 - adm_rate, 4) if adm_rate is not None else None,
                    "2026_avg_math": st.get("avgMath"),
                    "2026_avg_stat432": st.get("avgStat432"),
                    "difficultyScore": s.get("difficultyScore"),
                    "has2026Exam": s["has2026Exam"],
                    "cluster_persona": clusters_map.get(s["id"], {}).get("persona_label"),
                }
            )
    return {"compared_count": len(rows), "unmatched": unmatched, "comparison": rows}


def predict_admission_prob(
    school_name: str,
    total_score: float,
    math_score: float | None = None,
    stat432_score: float | None = None,
) -> dict[str, Any]:
    """Predict post-reexam admission probability using calibrated ML classifier + 2026 cohort empirical stats."""
    matched = match_schools(school_name)
    if not matched:
        return {"found": False, "message": f"未找到院校「{school_name}」。"}

    bundle = load_admission_bundle()
    model = bundle["model"]
    roster_df = load_roster_df()
    predictions = []

    for s in matched:
        st = s.get("stats2026")
        if not st:
            predictions.append(
                {
                    "displayName": s["displayName"],
                    "predictable": False,
                    "reason": "该方向暂无公开 2026 复试/拟录取分数名单，无法量化预测。",
                }
            )
            continue

        sub_df = roster_df[roster_df["school_id"] == s["id"]]
        c_min = float(st.get("minTotal") or 0)
        c_max = float(st.get("maxTotal") or max(c_min + 30, total_score))
        c_med = float(st.get("medianTotal") or c_min)
        c_avg = float(st.get("avgTotal") or c_med)
        c_cnt = float(st.get("count") or max(len(sub_df), 1))
        c_avg_math = st.get("avgMath")
        c_avg_stat = st.get("avgStat432")
        span = max(c_max - c_min, 1.0)

        if len(sub_df) > 0:
            totals = sub_df["total"].values
            pct_rank = float((totals <= total_score).sum() / len(totals))
        else:
            pct_rank = float(np.clip((total_score - c_min) / span, 0.0, 1.0))

        has_sub = (
            1
            if (math_score is not None and stat432_score is not None and c_avg_math and c_avg_stat)
            else 0
        )
        math_diff = float(math_score) - float(c_avg_math) if (math_score is not None and c_avg_math) else 0.0
        stat_diff = float(stat432_score) - float(c_avg_stat) if (stat432_score is not None and c_avg_stat) else 0.0

        feat_vec = np.array(
            [
                [
                    total_score - c_min,
                    total_score - c_med,
                    total_score - c_avg,
                    total_score - c_max,
                    float(np.clip((total_score - c_min) / span, -0.5, 1.5)),
                    pct_rank,
                    s.get("reexamRatioNum") or 1.25,
                    s.get("prelimWeightNum") or 0.60,
                    c_cnt,
                    1.0 if s.get("mathType") == "数三" else 0.0,
                    1.0 if s.get("englishType") == "英语一" else 0.0,
                    float(has_sub),
                    math_diff,
                    stat_diff,
                ]
            ],
            dtype=float,
        )

        raw_prob = float(model.predict_proba(feat_vec)[0, 1])

        # Explicitly respect reexam eligibility floor (hard cutoff rule in 2026)
        passed_reexam_line = total_score >= c_min
        if not passed_reexam_line:
            adjusted_note = f"低于 2026 复试最低线 {c_min} 分（差 {round(c_min - total_score, 1)} 分），按26年规则未能进入复试。"
            final_prob = min(raw_prob, 0.08)
            tier = "未过26复试线"
        else:
            adjusted_note = "已过 2026 复试最低线"
            # Blend slight caution if school had 0 negatives (selection-only list) vs full competitive roster
            if not s.get("hasNegativeLabels") and st.get("listType") == "拟录取名单":
                adjusted_note += "（注：该校26年仅公开拟录取名单，实际淘汰情况请结合复试比参考）"
            final_prob = raw_prob
            if final_prob >= 0.85:
                tier = "保底 / 极稳"
            elif final_prob >= 0.65:
                tier = "稳健 / 把握较大"
            elif final_prob >= 0.40:
                tier = "冲刺 / 存在竞争风险"
            else:
                tier = "高风险 / 强烈依赖复试逆袭"

        adm_min = st.get("admittedMinTotal")
        predictions.append(
            {
                "displayName": s["displayName"],
                "predictable": True,
                "input_total": total_score,
                "passed_2026_reexam_line": passed_reexam_line,
                "reexam_line_2026": c_min,
                "admitted_min_2026": adm_min,
                "admitted_median_2026": st.get("admittedMedianTotal"),
                "margin_over_reexam_line": round(total_score - c_min, 1),
                "margin_over_admitted_min": round(total_score - adm_min, 1) if adm_min else None,
                "cohort_percentile_rank": round(pct_rank * 100, 1),
                "ml_model_name": bundle["model_name"],
                "predicted_admission_prob": round(final_prob, 4),
                "tier": tier,
                "note": adjusted_note,
            }
        )

    return {"found": True, "predictions": predictions}


def recommend_similar_schools(
    school_name: str | None = None,
    target_score: float | None = None,
    math_type: str | None = None,
    max_tuition: float | None = None,
    region_keyword: str | None = None,
    top_k: int = 6,
) -> dict[str, Any]:
    """Recommend peer 985 schools via K-Means clustering or score/preference filtering."""
    clusters_data = load_clusters_data()
    schools = load_schools()
    schools_by_id = {s["id"]: s for s in schools}
    c_nodes = clusters_data.get("schools", [])

    if school_name:
        matched = match_schools(school_name)
        if not matched:
            return {"found": False, "message": f"未匹配到参考院校「{school_name}」。"}
        anchor_id = matched[0]["id"]
        anchor_node = next((n for n in c_nodes if n["id"] == anchor_id), None)
        if not anchor_node:
            return {"found": False, "message": f"「{matched[0]['displayName']}」暂无完整数值画像用于聚类比对。"}

        ax, ay = anchor_node["pca_x"], anchor_node["pca_y"]
        peers = []
        for n in c_nodes:
            if n["id"] == anchor_id:
                continue
            dist = math.hypot(n["pca_x"] - ax, n["pca_y"] - ay)
            s_full = schools_by_id.get(n["id"], {})
            if math_type and s_full.get("mathType") != math_type:
                continue
            peers.append(
                {
                    "displayName": n["displayName"],
                    "region": n["region"],
                    "mathType": n["mathType"],
                    "englishType": s_full.get("englishType"),
                    "tuition": s_full.get("tuition"),
                    "dorm": s_full.get("dorm"),
                    "admittedMinTotal": n["admittedMinTotal"],
                    "cohortAdmittedRate": n["cohortAdmittedRate"],
                    "difficultyScore": n["difficultyScore"],
                    "cluster_persona": n["persona_label"],
                    "same_cluster": n["cluster_id"] == anchor_node["cluster_id"],
                    "pca_distance": round(dist, 4),
                }
            )
        peers.sort(key=lambda x: (not x["same_cluster"], x["pca_distance"]))
        return {
            "mode": "cluster_similarity",
            "anchor": {
                "displayName": anchor_node["displayName"],
                "cluster_persona": anchor_node["persona_label"],
                "admittedMinTotal": anchor_node["admittedMinTotal"],
                "difficultyScore": anchor_node["difficultyScore"],
            },
            "recommendations": peers[:top_k],
        }

    # Filter & Tier mode ("冲稳保")
    c_map = {n["id"]: n for n in c_nodes}
    filtered = []
    for s in schools:
        if math_type and math_type != "不限" and s.get("mathType") != math_type:
            continue
        if max_tuition is not None:
            t_val = _parse_tuition_num(s.get("tuition"))
            if t_val is not None and t_val > max_tuition:
                continue
        if region_keyword and region_keyword not in s.get("region", ""):
            continue
        st = s.get("stats2026") or {}
        adm_min = st.get("admittedMinTotal") or st.get("minTotal")
        adm_med = st.get("admittedMedianTotal") or st.get("medianTotal")
        if adm_min is None:
            continue

        tier = "参考"
        delta = 0.0
        if target_score is not None:
            delta = target_score - adm_min
            if adm_med and target_score >= adm_med + 5:
                tier = "保底"
            elif target_score >= adm_min:
                tier = "稳健"
            elif target_score >= adm_min - 15:
                tier = "冲刺"
            else:
                tier = "偏难冲高"

        filtered.append(
            {
                "displayName": s["displayName"],
                "region": s["region"],
                "duration": s["duration"],
                "tuition": s["tuition"],
                "dorm": s["dorm"],
                "mathType": s["mathType"],
                "englishType": s["englishType"],
                "2026_reexam_min": st.get("minTotal"),
                "2026_admitted_min": adm_min,
                "2026_admitted_median": adm_med,
                "cohortAdmittedRate": s.get("cohortAdmittedRate"),
                "cluster_persona": c_map.get(s["id"], {}).get("persona_label"),
                "tier": tier,
                "delta_vs_admitted_min": round(delta, 1),
            }
        )

    if target_score is not None:
        filtered.sort(key=lambda x: abs(x["delta_vs_admitted_min"]))
    else:
        filtered.sort(key=lambda x: x["2026_admitted_min"])

    return {
        "mode": "filter_and_tier",
        "target_score": target_score,
        "total_matched": len(filtered),
        "recommendations": filtered[:top_k],
    }


def search_exams_and_strategies(
    query: str,
    school_name: str | None = None,
    scope: str = "all",
    top_k: int = 5,
) -> dict[str, Any]:
    """Search 2026 432 LaTeX exam problems, style summaries, and prep strategies via Hybrid RRF."""
    chunk_types = None
    if scope == "exams":
        chunk_types = ["exam_problem"]
    elif scope == "strategy":
        chunk_types = ["style_strategy", "school_profile"]

    school_filter = None
    exam_missing_notice = None
    if school_name:
        ms = match_schools(school_name)
        if ms:
            school_filter = ms[0]["schoolName"]
            if scope == "exams" and all(not m["has2026Exam"] for m in ms):
                exam_missing_notice = (
                    f"说明：本库暂未收录「{ms[0]['schoolName']}」2026年432真题回忆版原文"
                    "（28所985中共覆盖23套独立真题/38个方向；华师大、吉大、大工、西工大、国防科大26真题暂缺）。"
                )

    retriever = get_retriever()
    hits = retriever.search(
        query=query,
        top_k=top_k,
        mode="hybrid_rrf",
        school_filter=school_filter,
        chunk_types=chunk_types,
    )
    return {
        "query": query,
        "school_filter": school_filter,
        "notice": exam_missing_notice,
        "hits_count": len(hits),
        "hits": hits,
    }


TOOL_REGISTRY = {
    "query_school_info": query_school_info,
    "compare_schools": compare_schools,
    "predict_admission_prob": predict_admission_prob,
    "recommend_similar_schools": recommend_similar_schools,
    "search_exams_and_strategies": search_exams_and_strategies,
}

OPENAI_TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "query_school_info",
            "description": "查询指定985高校432应用统计方向的准确招生数据（2026复试线、拟录取最低/中位分、进复试/录取人数、数学432均分、初复试比例与权重、参考书目、历年趋势）或查询2019-2026国家线。",
            "parameters": {
                "type": "object",
                "properties": {
                    "school_name": {"type": "string", "description": "高校简称或院系全称，如 '清华'、'复旦大数据'、'国家线'"},
                    "aspect": {
                        "type": "string",
                        "enum": ["all", "stats", "books", "style"],
                        "description": "查询侧重点，默认 all",
                    },
                },
                "required": ["school_name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "compare_schools",
            "description": "横向对比多所985高校432应用统计方向（支持2-6所），返回学费、学制、住宿、考试科目、复试淘汰率、26分数线与难度评分对照。",
            "parameters": {
                "type": "object",
                "properties": {
                    "school_names": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "待对比的高校名称列表，如 ['中国人民大学', '复旦大学·大数据学院', '南京大学']",
                    }
                },
                "required": ["school_names"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "predict_admission_prob",
            "description": "调用基于2026年30所985复试名单（1345条样本）训练并校准的机器学习模型，结合真实分位值预测考生报考指定高校的拟录取概率及冲稳保档位。",
            "parameters": {
                "type": "object",
                "properties": {
                    "school_name": {"type": "string", "description": "目标院校名称"},
                    "total_score": {"type": "number", "description": "考生初试总分（满分500）"},
                    "math_score": {"type": "number", "description": "可选，数学/396单科成绩（满分150）"},
                    "stat432_score": {"type": "number", "description": "可选，432统计学专业课成绩（满分150）"},
                },
                "required": ["school_name", "total_score"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "recommend_similar_schools",
            "description": "基于K-Means院校画像聚类查找同梯队平替985院校，或者根据初试目标分、数学科目(数三/396)、学费上限、地区进行'冲稳保'筛选推荐。",
            "parameters": {
                "type": "object",
                "properties": {
                    "school_name": {"type": "string", "description": "可选，若指定则按聚类找相似平替院校"},
                    "target_score": {"type": "number", "description": "可选，考生目标总分，用于划分冲稳保"},
                    "math_type": {"type": "string", "description": "可选，'数三' 或 '396'"},
                    "max_tuition": {"type": "number", "description": "可选，年学费上限（元），如 30000"},
                    "region_keyword": {"type": "string", "description": "可选，地区关键词如 '北京'、'上海'"},
                    "top_k": {"type": "integer", "description": "返回条数，默认6"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_exams_and_strategies",
            "description": "调用公式感知Hybrid RAG（BM25+Dense LSA+RRF融合）检索2026年985高校432真题LaTeX原题、考察知识点或历年命题风格与2027备考策略。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "检索关键词或数学知识点，如 '贝叶斯估计 后验分布' 或 'ARCH 模型'"},
                    "school_name": {"type": "string", "description": "可选，限定高校名称"},
                    "scope": {
                        "type": "string",
                        "enum": ["all", "exams", "strategy"],
                        "description": "检索范围：exams仅搜26真题，strategy搜风格策略，all全部",
                    },
                    "top_k": {"type": "integer", "description": "返回条数，默认5"},
                },
                "required": ["query"],
            },
        },
    },
]
