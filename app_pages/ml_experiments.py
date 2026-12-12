"""Page 3: ML Model Evaluation & Hybrid RAG Ablation Benchmark."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

ML_AGENT_DIR = Path(__file__).resolve().parents[1]
OUTPUTS_DIR = ML_AGENT_DIR / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"

st.title("机器学习实验与消融评测看板", icon=":material/science:", anchor=False)
st.caption("展示课程项目真实交叉验证（StratifiedKFold & GroupKFold）与 60 条基准集上的检索消融结果。")


@st.cache_data
def load_eval_artifacts() -> tuple[dict, dict]:
    ml_m = json.loads((OUTPUTS_DIR / "ml_metrics.json").read_text(encoding="utf-8"))
    rag_m = json.loads((OUTPUTS_DIR / "rag_metrics.json").read_text(encoding="utf-8"))
    return ml_m, rag_m


ml_metrics, rag_metrics = load_eval_artifacts()
adm = ml_metrics["admission_prediction"]
intent_m = ml_metrics["intent_classification"]
best_group = next(r for r in adm["group_cv"] if r["model"] == adm["best_group_model"])
best_intent = next(r for r in intent_m["benchmark"] if r["model"] == intent_m["best_model"])
best_rag = next(r for r in rag_metrics["retrieval_ablation"] if r["mode"] == "hybrid_rrf")
bm25_rag = next(r for r in rag_metrics["retrieval_ablation"] if r["mode"] == "bm25")

k1, k2, k3, k4 = st.columns(4)
k1.metric(
    "跨校泛化 GroupKFold AUC",
    f"{best_group['roc_auc']:.4f}",
    f"Brier={best_group['brier']:.4f}",
    border=True,
    height="stretch",
)
k2.metric(
    "意图路由 Macro-F1",
    f"{best_intent['macro_f1']:.4f}",
    f"较规则基线 +{best_intent['macro_f1'] - intent_m['benchmark'][0]['macro_f1']:.3f}",
    border=True,
    height="stretch",
)
k3.metric(
    "Formula-Aware Recall@5",
    f"{bm25_rag['recall_at_5']*100:.1f}%",
    f"Hybrid RRF {best_rag['recall_at_5']*100:.1f}%",
    border=True,
    height="stretch",
)
k4.metric(
    "985 录取预测训练集",
    f"{adm['dataset_rows']} 人",
    f"覆盖 {adm['schools_used']} 所竞争复试校",
    border=True,
    height="stretch",
)

section = st.segmented_control(
    "选择查看实验模块",
    ["1. 意图分类路由", "2. 录取概率预测与校准", "3. 院校画像聚类", "4. 公式感知 RAG 消融"],
    default="1. 意图分类路由",
    required=True,
    key="exp_section_ctrl",
)

if section == "1. 意图分类路由":
    with st.container(border=True):
        st.subheader("Query 意图分类模型对比（5-Fold StratifiedKFold, N=220）")
        idf = pd.DataFrame(intent_m["benchmark"]).rename(
            columns={"model": "模型", "accuracy": "准确率", "macro_f1": "Macro-F1", "weighted_f1": "Weighted-F1"}
        )
        st.dataframe(idf, hide_index=True, width="stretch", alt="规则基线与三类 TF-IDF 监督分类器的五折交叉验证性能表")
        st.image(
            str(FIGURES_DIR / "fig1_intent_confusion_matrix.png"),
            width="stretch",
            alt="意图分类五折准确率与宏平均F1对比柱状图及最优 Calibrated LinearSVC 混淆矩阵，显示26真题检索识别率高达54/55",
        )

elif section == "2. 录取概率预测与校准":
    with st.container(border=True):
        st.subheader("初试后录取概率预测：跨校泛化 (GroupKFold) vs 校内随机切分 (StratifiedKFold)")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**GroupKFold（按院校分组留一，真实模拟新院校预测）**")
            st.dataframe(
                pd.DataFrame(adm["group_cv"]),
                hide_index=True,
                width="stretch",
                alt="GroupKFold 跨校泛化验证指标对比表，LogisticRegression 取得最高 ROC-AUC 0.8543 与最低 Brier 0.1227",
            )
        with c2:
            st.markdown("**StratifiedKFold（五折分层随机验证）**")
            st.dataframe(
                pd.DataFrame(adm["stratified_cv"]),
                hide_index=True,
                width="stretch",
                alt="StratifiedKFold 五折分层验证指标对比表，三模型 ROC-AUC 均达 0.863 以上",
            )
        st.image(
            str(FIGURES_DIR / "fig2_admission_roc_calibration.png"),
            width="stretch",
            alt="GroupKFold ROC 曲线与概率校准可靠性曲线，LogisticRegression 在高分段与中低分段均最接近理想对角线",
        )
        st.image(
            str(FIGURES_DIR / "fig3_admission_feature_importance.png"),
            width="stretch",
            alt="基于 GroupKFold 的排列特征重要性分析，总分距复试中位分差与初试队列分位排名贡献最大",
        )

elif section == "3. 院校画像聚类":
    with st.container(border=True):
        st.subheader("28 所 985 院校（42 个方向）无监督 K-Means 聚类分析")
        clust_df = pd.DataFrame(ml_metrics["school_clustering"]["clusters"])[
            ["cluster_id", "persona_label", "count", "mean_admitted_min", "mean_admitted_rate", "mean_difficulty"]
        ].rename(
            columns={
                "cluster_id": "簇ID",
                "persona_label": "梯队画像标签",
                "count": "方向数",
                "mean_admitted_min": "平均拟录取最低分",
                "mean_admitted_rate": "平均复试录取率",
                "mean_difficulty": "平均真题难度分",
            }
        )
        st.dataframe(clust_df, hide_index=True, width="stretch", alt="K-Means 三大 985 院校聚类中心画像统计表")
        st.image(
            str(FIGURES_DIR / "fig4_school_clusters.png"),
            width="stretch",
            alt="K=2到7轮廓系数选择图与 PCA 二维聚类散点分布，前两主成分累计解释 70.5% 方差",
        )

else:
    with st.container(border=True):
        st.subheader("公式感知 Hybrid RAG 检索消融（N=60 标准问答基准）")
        rdf = pd.DataFrame(rag_metrics["retrieval_ablation"]).rename(
            columns={
                "label": "检索方法",
                "recall_at_1": "Recall@1",
                "recall_at_3": "Recall@3",
                "recall_at_5": "Recall@5",
                "mrr_at_10": "MRR@10",
                "ndcg_at_5": "nDCG@5",
            }
        )
        st.dataframe(rdf, hide_index=True, width="stretch", alt="Dense LSA、Naive BM25、Formula-Aware BM25 与 Hybrid RRF 在 60 条基准上的召回率与 MRR 对比")
        st.image(
            str(FIGURES_DIR / "fig5_rag_ablation.png"),
            width="stretch",
            alt="RAG 消融实验柱状图：保留 LaTeX 公式词元的 Formula-Aware 方案将 Recall@5 从 0.72/0.90 提升至 0.933",
        )
