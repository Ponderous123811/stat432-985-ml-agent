"""Page 2: Live Admission Probability Predictor & 985 Clustering Dashboard."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.tools import (
    load_clusters_data,
    load_schools,
    predict_admission_prob,
    recommend_similar_schools,
)

st.title("432 录取概率预测与 985 院校聚类看板", icon=":material/insights:", anchor=False)
st.caption("使用基于 30 所 985 竞争性复试名单（1,345 条记录）训练校准的逻辑回归模型与 K-Means 画像聚类。")


@st.cache_data
def get_predictable_schools() -> list[dict]:
    return [s for s in load_schools() if s.get("stats2026") is not None]


@st.cache_data
def get_clusters_df() -> tuple[pd.DataFrame, list[dict]]:
    cdata = load_clusters_data()
    df = pd.DataFrame(cdata["schools"])
    return df, cdata["clusters"]


schools_list = get_predictable_schools()
school_names = [s["displayName"] for s in schools_list]

with st.container(border=True):
    st.subheader("初试分数拟录取概率实时测算")
    with st.form("admission_pred_form", border=False):
        c1, c2, c3, c4 = st.columns([2.2, 1.0, 1.0, 1.0], vertical_alignment="bottom")
        selected_school = c1.selectbox("目标 985 院校方向", school_names, index=0, key="dash_school")
        total_score = c2.number_input("初试总分", min_value=250.0, max_value=490.0, value=395.0, step=1.0, key="dash_total")
        math_score = c3.number_input("数学 / 396 估分", min_value=40.0, max_value=150.0, value=130.0, step=1.0, key="dash_math")
        stat_score = c4.number_input("432 统计学估分", min_value=40.0, max_value=150.0, value=125.0, step=1.0, key="dash_stat")
        submitted = st.form_submit_button("运行 ML 概率预测与同梯队匹配", icon=":material/calculate:", type="primary")

pred_res = predict_admission_prob(
    school_name=selected_school,
    total_score=float(total_score),
    math_score=float(math_score),
    stat432_score=float(stat_score),
)
pred = pred_res["predictions"][0]
peer_res = recommend_similar_schools(school_name=selected_school, top_k=5)

m1, m2, m3, m4 = st.columns(4)
m1.metric(
    "ML 预测拟录取概率",
    f"{pred['predicted_admission_prob'] * 100:.1f}%",
    pred["tier"],
    border=True,
    height="stretch",
)
m2.metric(
    "2026 队列初试分位",
    f"前 {100 - pred['cohort_percentile_rank']:.1f}%" if pred["cohort_percentile_rank"] >= 50 else f"后 {pred['cohort_percentile_rank']:.1f}%",
    f"分位点 {pred['cohort_percentile_rank']:.1f}%",
    border=True,
    height="stretch",
)
m3.metric(
    "2026 复试最低线",
    f"{pred['reexam_line_2026']:.0f} 分",
    f"{pred['margin_over_reexam_line']:+g} 分",
    border=True,
    height="stretch",
)
adm_min_val = pred.get("admitted_min_2026")
adm_delta = pred.get("margin_over_admitted_min")
m4.metric(
    "2026 拟录取最低分",
    f"{adm_min_val:.0f} 分" if adm_min_val is not None else "暂无",
    f"{adm_delta:+g} 分" if adm_delta is not None else "参考复试线",
    border=True,
    height="stretch",
)

st.info(pred["note"], icon=":material/info:")

col_left, col_right = st.columns([1.15, 1.0])
with col_left:
    with st.container(border=True):
        st.subheader("同分数段 985 冲稳保建议")
        tier_res = recommend_similar_schools(target_score=float(total_score), top_k=8)
        tier_df = pd.DataFrame(tier_res["recommendations"])[
            ["tier", "displayName", "mathType", "tuition", "2026_reexam_min", "2026_admitted_min", "delta_vs_admitted_min"]
        ].rename(
            columns={
                "tier": "定位",
                "displayName": "院校方向",
                "mathType": "数学",
                "tuition": "学费",
                "2026_reexam_min": "26复试线",
                "2026_admitted_min": "26录最低",
                "delta_vs_admitted_min": "分差",
            }
        )
        st.dataframe(
            tier_df,
            hide_index=True,
            width="stretch",
            alt=f"围绕初试总分 {total_score:.0f} 分匹配的 985 冲稳保候选方向列表",
        )

with col_right:
    with st.container(border=True):
        st.subheader(f"与「{selected_school}」聚类最相近的平替院校")
        if peer_res.get("recommendations"):
            peer_df = pd.DataFrame(peer_res["recommendations"])[
                ["displayName", "cluster_persona", "admittedMinTotal", "cohortAdmittedRate", "pca_distance"]
            ].rename(
                columns={
                    "displayName": "平替院校",
                    "cluster_persona": "聚类画像",
                    "admittedMinTotal": "26录最低",
                    "cohortAdmittedRate": "复试录取率",
                    "pca_distance": "画像PCA距离",
                }
            )
            st.dataframe(
                peer_df,
                hide_index=True,
                width="stretch",
                alt=f"与 {selected_school} 处于相近 K-Means 画像梯队的平替 985 院校",
            )

with st.container(border=True):
    st.subheader("28 所 985（42 个有分数方向）K-Means 画像聚类分布（PCA 2D）")
    cdf, c_metas = get_clusters_df()
    cdf_plot = cdf.copy()
    cdf_plot["录最低分"] = cdf_plot["admittedMinTotal"].fillna(0)
    cdf_plot["录取率"] = cdf_plot["cohortAdmittedRate"].fillna(0.85)
    personas = [m["persona_label"] for m in c_metas]

    datasets = [{"source": cdf_plot[["displayName", "persona_label", "pca_x", "pca_y", "录最低分", "录取率"]]}]
    for p in personas:
        datasets.append({"transform": {"type": "filter", "config": {"dimension": "persona_label", "=": p}}})

    series = [
        {
            "type": "scatter",
            "name": p,
            "datasetIndex": idx + 1,
            "symbolSize": 13,
            "encode": {"x": "pca_x", "y": "pca_y", "tooltip": ["displayName", "persona_label", "录最低分", "录取率"]},
        }
        for idx, p in enumerate(personas)
    ]
    st.echarts_chart(
        {
            "legend": {},
            "tooltip": {"trigger": "item"},
            "dataset": datasets,
            "xAxis": {"type": "value", "name": "PCA 主成分 1"},
            "yAxis": {"type": "value", "name": "PCA 主成分 2"},
            "series": series,
        },
        height=420,
        key="cluster_scatter_echarts",
        alt="42 个 985 应用统计方向的 K-Means 聚类二维 PCA 散点分布，分为稳健高性价比、热门中坚与顶尖竞争三档",
    )
