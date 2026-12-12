"""Train, evaluate, calibrate, and export the three ML models + high-res figures."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    roc_curve,
    silhouette_score,
)
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.inspection import permutation_importance

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ML_AGENT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ML_AGENT_DIR / "data"
ARTIFACTS_DIR = ML_AGENT_DIR / "artifacts"
OUTPUTS_DIR = ML_AGENT_DIR / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"

INTENT_LABELS = [
    "fact_lookup",
    "school_recommend_predict",
    "exam_search",
    "prep_strategy",
]

INTENT_CN = {
    "fact_lookup": "信息/数据查询",
    "school_recommend_predict": "择校推荐/录取预测",
    "exam_search": "26真题检索",
    "prep_strategy": "风格与备考策略",
}

ADMISSION_FEATURES = [
    "delta_from_reexam_line",
    "delta_from_median",
    "delta_from_avg",
    "delta_from_max",
    "norm_position_in_cohort",
    "cohort_percentile_rank",
    "reexam_ratio_num",
    "prelim_weight_num",
    "cohort_count",
    "is_math3",
    "is_eng1",
    "has_subscores",
    "math_diff_from_avg",
    "stat432_diff_from_avg",
]

FEATURE_CN = {
    "delta_from_reexam_line": "总分超出复试线分差",
    "delta_from_median": "总分距复试中位分差",
    "delta_from_avg": "总分距复试均分差",
    "delta_from_max": "总分距最高分差",
    "norm_position_in_cohort": "复试分数区间归一化位置",
    "cohort_percentile_rank": "复试名单初试分位排名",
    "reexam_ratio_num": "院校复试比例",
    "prelim_weight_num": "初试成绩权重",
    "cohort_count": "进复试人数规模",
    "is_math3": "是否考数三",
    "is_eng1": "是否考英语一",
    "has_subscores": "是否有单科明细",
    "math_diff_from_avg": "数学单科超出均分差",
    "stat432_diff_from_avg": "432专业课超出均分差",
}


def rule_based_intent_predict(text: str) -> str:
    t = text.lower()
    if any(k in t for k in ["真题", "原题", "大题", "选择题", "证明题", "计算题", "mle", "arch", "\\theta", "\\chi", "题干"]):
        return "exam_search"
    if any(k in t for k in ["概率", "稳吗", "稳不稳", "推荐", "冲稳保", "对比", "pk", "淘汰率", "录取把握", "能上"]):
        return "school_recommend_predict"
    if any(k in t for k in ["风格", "备考", "规划", "刷题", "怎么复习", "趋势", "重点看", "容错率"]):
        return "prep_strategy"
    return "fact_lookup"


def build_intent_vectorizer() -> FeatureUnion:
    return FeatureUnion(
        [
            (
                "word_zh",
                TfidfVectorizer(
                    analyzer="word",
                    token_pattern=r"(?:\\[a-zA-Z]+|[A-Za-z0-9_]+|[\u4e00-\u9fff]{1,2})",
                    ngram_range=(1, 2),
                    sublinear_tf=True,
                ),
            ),
            (
                "char_wb",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(2, 4),
                    sublinear_tf=True,
                ),
            ),
        ]
    )


def train_and_eval_intent_classifier() -> dict[str, Any]:
    rows = [
        json.loads(line)
        for line in (DATA_DIR / "intent_dataset.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    texts = [r["text"] for r in rows]
    labels = np.array([INTENT_LABELS.index(r["intent"]) for r in rows])

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # Rule-based baseline
    rule_preds = np.array([INTENT_LABELS.index(rule_based_intent_predict(t)) for t in texts])
    results: list[dict[str, Any]] = [
        {
            "model": "Rule-Based Heuristic",
            "accuracy": round(float(accuracy_score(labels, rule_preds)), 4),
            "macro_f1": round(float(f1_score(labels, rule_preds, average="macro")), 4),
            "weighted_f1": round(float(f1_score(labels, rule_preds, average="weighted")), 4),
        }
    ]

    candidates = {
        "TF-IDF + MultinomialNB": Pipeline(
            [("vec", build_intent_vectorizer()), ("clf", MultinomialNB(alpha=0.5))]
        ),
        "TF-IDF + LogisticRegression": Pipeline(
            [
                ("vec", build_intent_vectorizer()),
                ("clf", LogisticRegression(alpha=0.25, max_iter=1500, random_state=42)),
            ]
        ),
        "TF-IDF + Calibrated LinearSVC": Pipeline(
            [
                ("vec", build_intent_vectorizer()),
                (
                    "clf",
                    CalibratedClassifierCV(
                        LinearSVC(C=1.0, random_state=42), cv=3, method="sigmoid"
                    ),
                ),
            ]
        ),
    }

    best_name = ""
    best_f1 = -1.0
    best_oof_preds = None

    for name, pipe in candidates.items():
        oof_preds = np.zeros(len(labels), dtype=int)
        for tr_idx, va_idx in skf.split(texts, labels):
            m = clone(pipe)
            x_tr = [texts[i] for i in tr_idx]
            x_va = [texts[i] for i in va_idx]
            m.fit(x_tr, labels[tr_idx])
            oof_preds[va_idx] = m.predict(x_va)

        acc = float(accuracy_score(labels, oof_preds))
        mf1 = float(f1_score(labels, oof_preds, average="macro"))
        wf1 = float(f1_score(labels, oof_preds, average="weighted"))
        results.append(
            {
                "model": name,
                "accuracy": round(acc, 4),
                "macro_f1": round(mf1, 4),
                "weighted_f1": round(wf1, 4),
            }
        )
        if mf1 > best_f1:
            best_f1 = mf1
            best_name = name
            best_oof_preds = oof_preds

    # Fit best model on full dataset
    final_model = clone(candidates[best_name])
    final_model.fit(texts, labels)
    joblib.dump({"model": final_model, "labels": INTENT_LABELS, "labels_cn": INTENT_CN}, ARTIFACTS_DIR / "intent_model.joblib")

    # Plot comparison bar + confusion matrix
    cm = confusion_matrix(labels, best_oof_preds)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1.05, 1.15]})

    # Left: model comparison
    m_names = [r["model"].replace("TF-IDF + ", "") for r in results]
    accs = [r["accuracy"] for r in results]
    f1s = [r["macro_f1"] for r in results]
    x = np.arange(len(m_names))
    w = 0.35
    axes[0].bar(x - w / 2, accs, w, label="Accuracy", color="#3b82f6", alpha=0.9)
    axes[0].bar(x + w / 2, f1s, w, label="Macro-F1", color="#f43f5e", alpha=0.9)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(m_names, rotation=15, ha="right", fontsize=9)
    axes[0].set_ylim(0.5, 1.05)
    axes[0].set_ylabel("5-Fold CV Score")
    axes[0].set_title("Query Intent Classification Benchmark (N=220)", fontweight="bold")
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)
    axes[0].legend(frameon=False)
    for i, (a, f_val) in enumerate(zip(accs, f1s)):
        axes[0].text(i - w / 2, a + 0.012, f"{a:.3f}", ha="center", fontsize=8)
        axes[0].text(i + w / 2, f_val + 0.012, f"{f_val:.3f}", ha="center", fontsize=8)

    # Right: Confusion Matrix
    im = axes[1].imshow(cm, cmap="Blues")
    cn_ticks = [INTENT_CN[k] for k in INTENT_LABELS]
    axes[1].set_xticks(range(len(cn_ticks)))
    axes[1].set_yticks(range(len(cn_ticks)))
    axes[1].set_xticklabels(cn_ticks, rotation=20, ha="right", fontsize=9)
    axes[1].set_yticklabels(cn_ticks, fontsize=9)
    axes[1].set_xlabel("Predicted Intent")
    axes[1].set_ylabel("True Intent")
    axes[1].set_title(f"OOF Confusion Matrix ({best_name})", fontweight="bold")
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            axes[1].text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "#1e293b",
                fontweight="bold",
            )
    fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fig1_intent_confusion_matrix.png", dpi=180)
    plt.close(fig)

    return {
        "dataset_size": len(rows),
        "best_model": best_name,
        "benchmark": results,
        "confusion_matrix": cm.tolist(),
    }


def _eval_cv_binary(
    clf_template: Any,
    X: np.ndarray,
    y: np.ndarray,
    cv_splits: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[dict[str, float], np.ndarray]:
    oof_prob = np.zeros(len(y), dtype=float)
    for tr_idx, va_idx in cv_splits:
        m = clone(clf_template)
        m.fit(X[tr_idx], y[tr_idx])
        oof_prob[va_idx] = m.predict_proba(X[va_idx])[:, 1]
    oof_pred = (oof_prob >= 0.5).astype(int)
    metrics = {
        "roc_auc": round(float(roc_auc_score(y, oof_prob)), 4),
        "pr_auc": round(float(average_precision_score(y, oof_prob)), 4),
        "accuracy": round(float(accuracy_score(y, oof_pred)), 4),
        "f1": round(float(f1_score(y, oof_pred)), 4),
        "brier": round(float(brier_score_loss(y, oof_prob)), 4),
    }
    return metrics, oof_prob


def train_and_eval_admission_predictor() -> dict[str, Any]:
    df = pd.read_csv(DATA_DIR / "roster_samples.csv")
    comp = df[df["has_negative_labels"] == 1].copy().reset_index(drop=True)

    X = comp[ADMISSION_FEATURES].astype(float).values
    y = comp["label"].astype(int).values
    groups = comp["school_id"].values

    skf = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(X, y))
    gkf = list(GroupKFold(n_splits=5).split(X, y, groups=groups))

    models = {
        "LogisticRegression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1500, random_state=42)),
            ]
        ),
        "RandomForest (Calibrated)": CalibratedClassifierCV(
            RandomForestClassifier(
                n_estimators=260, max_depth=6, min_samples_leaf=8, random_state=42
            ),
            cv=3,
            method="isotonic",
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=160,
            max_depth=4,
            learning_rate=0.05,
            min_samples_leaf=20,
            l2_regularization=2.0,
            random_state=42,
        ),
    }

    strat_results = []
    group_results = []
    group_oof_probs: dict[str, np.ndarray] = {}

    for name, template in models.items():
        s_met, _ = _eval_cv_binary(template, X, y, skf)
        g_met, g_prob = _eval_cv_binary(template, X, y, gkf)
        strat_results.append({"model": name, **s_met})
        group_results.append({"model": name, **g_met})
        group_oof_probs[name] = g_prob

    # Select best generalizing model by GroupKFold ROC-AUC (tie-broken by lower Brier score)
    best_row = max(group_results, key=lambda r: (r["roc_auc"], -r["brier"]))
    best_name = best_row["model"]
    final_model = clone(models[best_name])
    final_model.fit(X, y)

    # Permutation importance across GroupKFold splits
    imp_list = []
    for tr_idx, va_idx in gkf:
        m = clone(models[best_name])
        m.fit(X[tr_idx], y[tr_idx])
        perm = permutation_importance(
            m, X[va_idx], y[va_idx], scoring="roc_auc", n_repeats=15, random_state=42
        )
        imp_list.append(perm.importances_mean)
    imp_arr = np.mean(imp_list, axis=0)
    imp_std = np.std(imp_list, axis=0)
    imp_pairs = sorted(
        [
            {
                "feature": f,
                "feature_cn": FEATURE_CN.get(f, f),
                "importance_mean": round(float(m_v), 4),
                "importance_std": round(float(s_v), 4),
            }
            for f, m_v, s_v in zip(ADMISSION_FEATURES, imp_arr, imp_std)
        ],
        key=lambda d: d["importance_mean"],
        reverse=True,
    )

    joblib.dump(
        {
            "model": final_model,
            "model_name": best_name,
            "features": ADMISSION_FEATURES,
            "feature_cn": FEATURE_CN,
            "training_rows": len(comp),
            "schools_count": int(comp["school_id"].nunique()),
            "positive_rate": round(float(y.mean()), 4),
        },
        ARTIFACTS_DIR / "admission_model.joblib",
    )

    # Plot Fig 2: ROC + Calibration under GroupKFold
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4))
    palette = {
        "LogisticRegression": "#2563eb",
        "RandomForest (Calibrated)": "#10b981",
        "HistGradientBoosting": "#f43f5e",
    }
    for row in group_results:
        name = row["model"]
        prob = group_oof_probs[name]
        fpr, tpr, _ = roc_curve(y, prob)
        axes[0].plot(
            fpr,
            tpr,
            lw=2.2,
            color=palette[name],
            label=f"{name} (AUC={row['roc_auc']:.3f})",
        )
        frac_pos, mean_pred = calibration_curve(y, prob, n_bins=8, strategy="quantile")
        axes[1].plot(
            mean_pred,
            frac_pos,
            "s-",
            lw=2.0,
            color=palette[name],
            label=f"{name} (Brier={row['brier']:.3f})",
        )

    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.4)
    axes[0].set_title("5-Fold GroupKFold ROC Curves (Unseen Schools)", fontweight="bold")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].grid(alpha=0.3, linestyle="--")
    axes[0].legend(loc="lower right", frameon=False, fontsize=9)

    axes[1].plot([0, 1], [0, 1], "k--", alpha=0.4, label="Perfect Calibration")
    axes[1].set_title("Probability Calibration Curve (Reliability)", fontweight="bold")
    axes[1].set_xlabel("Mean Predicted Admission Probability")
    axes[1].set_ylabel("Observed Admission Fraction")
    axes[1].grid(alpha=0.3, linestyle="--")
    axes[1].legend(loc="upper left", frameon=False, fontsize=9)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fig2_admission_roc_calibration.png", dpi=180)
    plt.close(fig)

    # Plot Fig 3: Feature Importance
    top_imp = imp_pairs[:10][::-1]
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    y_pos = np.arange(len(top_imp))
    vals = [d["importance_mean"] for d in top_imp]
    errs = [d["importance_std"] for d in top_imp]
    labels_cn = [d["feature_cn"] for d in top_imp]
    colors = ["#f43f5e" if v >= 0.02 else "#64748b" for v in vals]
    ax.barh(y_pos, vals, xerr=errs, color=colors, alpha=0.9, capsize=3)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels_cn, fontsize=10)
    ax.set_xlabel("Permutation ROC-AUC Drop (GroupKFold Validation)")
    ax.set_title(f"Top Feature Importances ({best_name})", fontweight="bold")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fig3_admission_feature_importance.png", dpi=180)
    plt.close(fig)

    return {
        "dataset_rows": len(comp),
        "schools_used": int(comp["school_id"].nunique()),
        "positive_rate": round(float(y.mean()), 4),
        "best_group_model": best_name,
        "stratified_cv": strat_results,
        "group_cv": group_results,
        "feature_importance": imp_pairs,
    }


def train_and_eval_school_clustering() -> dict[str, Any]:
    schools = json.loads((DATA_DIR / "schools.json").read_text(encoding="utf-8"))
    valid_schools = [s for s in schools if s.get("stats2026") is not None]

    # Build numeric + text SVD matrix
    diffs = [s["difficultyScore"] for s in valid_schools if s.get("difficultyScore") is not None]
    med_diff = float(np.median(diffs)) if diffs else 85.0

    num_rows = []
    meta_rows = []
    style_texts = []
    for s in valid_schools:
        st = s["stats2026"]
        adm_min = st.get("admittedMinTotal") or st.get("minTotal") or 370.0
        avg_tot = st.get("avgTotal") or adm_min
        re_min = st.get("minTotal") or adm_min
        adm_rate = s.get("cohortAdmittedRate")
        if adm_rate is None:
            adm_rate = 0.82
        ratio = float(np.clip(s.get("reexamRatioNum") or 1.25, 1.15, 1.50))
        pw = s.get("prelimWeightNum") or 0.60
        diff = float(s["difficultyScore"]) if s.get("difficultyScore") is not None else med_diff
        is_396 = 1.0 if s.get("mathType") == "396" else 0.0
        # Emphasize score threshold, admission rate, and exam difficulty; downweight noisy ratio outliers
        num_rows.append([re_min, adm_min, avg_tot, adm_rate, diff, pw * 0.6, ratio * 0.5])
        meta_rows.append([re_min, adm_min, avg_tot, adm_rate, ratio, pw, diff, is_396])
        style_texts.append((s.get("styleSummary") or s.get("prelimBooks") or "").strip())

    X_num = StandardScaler().fit_transform(np.array(num_rows, dtype=float))
    # Rescale the last 2 structural columns so score threshold + admission rate + difficulty lead the partition
    X_num[:, -2:] *= 0.55
    vec = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(2, 3), min_df=2, max_features=800
    )
    tfidf_mat = vec.fit_transform(style_texts)
    svd = TruncatedSVD(n_components=3, random_state=42)
    X_txt = StandardScaler().fit_transform(svd.fit_transform(tfidf_mat))
    # Combine continuous admissions features (1.0) with lightweight style SVD (0.20)
    X_comb = np.hstack([X_num, X_txt * 0.20])

    k_scores = []
    for k in range(2, 8):
        km = KMeans(n_clusters=k, n_init=30, random_state=42)
        lbls = km.fit_predict(X_comb)
        counts = np.bincount(lbls)
        sil = float(silhouette_score(X_comb, lbls))
        k_scores.append(
            {
                "k": k,
                "silhouette": round(sil, 4),
                "min_cluster_size": int(counts.min()),
                "inertia": round(float(km.inertia_), 2),
            }
        )

    # Select optimal K in [3, 5] maximizing silhouette while avoiding tiny outlier clusters (min_size >= 4)
    balanced_cands = [r for r in k_scores if 3 <= r["k"] <= 5 and r["min_cluster_size"] >= 4]
    if not balanced_cands:
        balanced_cands = [r for r in k_scores if 3 <= r["k"] <= 5 and r["min_cluster_size"] >= 3]
    if not balanced_cands:
        balanced_cands = [r for r in k_scores if 3 <= r["k"] <= 5]
    best_k_rec = max(balanced_cands, key=lambda r: r["silhouette"])
    best_k = best_k_rec["k"]

    km_final = KMeans(n_clusters=best_k, n_init=30, random_state=42)
    cluster_ids = km_final.fit_predict(X_comb)
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X_comb)

    # Build cluster summaries & auto-label personas dynamically from centroid stats
    raw_arr = np.array(meta_rows, dtype=float)
    cluster_meta = {}
    for cid in range(best_k):
        mask = cluster_ids == cid
        members = [valid_schools[i] for i in range(len(valid_schools)) if mask[i]]
        mean_adm_min = float(np.mean(raw_arr[mask, 1]))
        mean_rate = float(np.mean(raw_arr[mask, 3]))
        mean_diff = float(np.mean(raw_arr[mask, 6]))
        pct_396 = float(np.mean(raw_arr[mask, 7]))
        cluster_meta[cid] = {
            "cluster_id": int(cid),
            "count": int(mask.sum()),
            "mean_admitted_min": round(mean_adm_min, 1),
            "mean_admitted_rate": round(mean_rate, 3),
            "mean_difficulty": round(mean_diff, 1),
            "pct_396": round(pct_396, 2),
            "members": [m["displayName"] for m in members],
        }

    # Assign descriptive Chinese labels deterministically without collisions
    sorted_by_score = sorted(cluster_meta.values(), key=lambda d: d["mean_admitted_min"], reverse=True)
    used_names = set()
    for rank_idx, meta in enumerate(sorted_by_score):
        if meta["pct_396"] >= 0.45:
            lbl = "396联考与特色考核档"
        elif rank_idx == 0:
            lbl = "顶尖高门槛神仙竞争档"
        elif meta["mean_admitted_rate"] < 0.72:
            lbl = "高复试淘汰强筛选档"
        elif rank_idx == len(sorted_by_score) - 1:
            lbl = "稳健高性价比上岸档"
        else:
            lbl = "热门985中坚主力档"
        if lbl in used_names:
            lbl = f"{lbl}（T{rank_idx + 1}）"
        used_names.add(lbl)
        meta["persona_label"] = lbl

    clustered_schools = []
    for idx, s in enumerate(valid_schools):
        cid = int(cluster_ids[idx])
        clustered_schools.append(
            {
                "id": s["id"],
                "displayName": s["displayName"],
                "schoolName": s["schoolName"],
                "region": s["region"],
                "mathType": s["mathType"],
                "admittedMinTotal": s["stats2026"].get("admittedMinTotal") or s["stats2026"].get("minTotal"),
                "cohortAdmittedRate": s.get("cohortAdmittedRate"),
                "difficultyScore": s.get("difficultyScore"),
                "cluster_id": cid,
                "persona_label": cluster_meta[cid]["persona_label"],
                "pca_x": round(float(coords[idx, 0]), 4),
                "pca_y": round(float(coords[idx, 1]), 4),
            }
        )

    out_json = {
        "best_k": best_k,
        "pca_explained_variance": [round(float(v), 4) for v in pca.explained_variance_ratio_],
        "k_selection": k_scores,
        "clusters": list(cluster_meta.values()),
        "schools": clustered_schools,
    }
    (ARTIFACTS_DIR / "school_clusters.json").write_text(
        json.dumps(out_json, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # Plot Fig 4: Silhouette Curve + 2D PCA Cluster Map
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.8), gridspec_kw={"width_ratios": [0.9, 1.4]})
    ks = [r["k"] for r in k_scores]
    sils = [r["silhouette"] for r in k_scores]
    axes[0].plot(ks, sils, "o-", color="#f43f5e", lw=2.3, markersize=7)
    axes[0].axvline(best_k, color="#2563eb", linestyle="--", alpha=0.7, label=f"Selected K={best_k}")
    axes[0].set_title("K-Means Cluster Selection (Silhouette Score)", fontweight="bold")
    axes[0].set_xlabel("Number of Clusters (K)")
    axes[0].set_ylabel("Silhouette Score")
    axes[0].grid(alpha=0.35, linestyle="--")
    axes[0].legend(frameon=False)

    cluster_colors = ["#f43f5e", "#2563eb", "#10b981", "#f59e0b", "#8b5cf6"]
    for cid, meta in cluster_meta.items():
        pts = [x for x in clustered_schools if x["cluster_id"] == cid]
        xs = [p["pca_x"] for p in pts]
        ys = [p["pca_y"] for p in pts]
        col = cluster_colors[cid % len(cluster_colors)]
        axes[1].scatter(
            xs,
            ys,
            s=75,
            color=col,
            alpha=0.88,
            edgecolors="white",
            linewidth=0.8,
            label=f"C{cid}: {meta['persona_label']} ({meta['count']})",
        )
        for p in pts:
            short = p["schoolName"].replace("大学", "").replace("中国", "中")
            if "·" in p["displayName"]:
                dept_s = p["displayName"].split("·")[1].strip()[:3]
                short = f"{short}·{dept_s}"
            axes[1].annotate(
                short,
                (p["pca_x"], p["pca_y"]),
                fontsize=7.2,
                alpha=0.82,
                xytext=(4, 3),
                textcoords="offset points",
            )

    var_tot = sum(pca.explained_variance_ratio_) * 100
    axes[1].set_title(f"985 Applied Stat Persona Clustering (PCA 2D, {var_tot:.1f}% Var)", fontweight="bold")
    axes[1].set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)")
    axes[1].set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)")
    axes[1].grid(alpha=0.3, linestyle="--")
    axes[1].legend(loc="best", fontsize=8.2, frameon=True, facecolor="white", framealpha=0.85)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fig4_school_clusters.png", dpi=180)
    plt.close(fig)

    return out_json


def run_all_ml_training() -> dict[str, Any]:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    intent_res = train_and_eval_intent_classifier()
    adm_res = train_and_eval_admission_predictor()
    clust_res = train_and_eval_school_clustering()

    summary = {
        "intent_classification": intent_res,
        "admission_prediction": adm_res,
        "school_clustering": {
            "best_k": clust_res["best_k"],
            "pca_explained_variance": clust_res["pca_explained_variance"],
            "k_selection": clust_res["k_selection"],
            "clusters": clust_res["clusters"],
        },
    }
    (OUTPUTS_DIR / "ml_metrics.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


if __name__ == "__main__":
    res = run_all_ml_training()
    print(json.dumps(res, ensure_ascii=False, indent=2))
