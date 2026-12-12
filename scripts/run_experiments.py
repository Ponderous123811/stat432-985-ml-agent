"""Run Hybrid-RAG Retrieval Ablation & End-to-End Agent Smoke Evaluation."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ML_AGENT_DIR = Path(__file__).resolve().parents[1]
if str(ML_AGENT_DIR) not in sys.path:
    sys.path.insert(0, str(ML_AGENT_DIR))

from src.agent import run_agent  # noqa: E402
from src.hybrid_rag import HybridRetriever  # noqa: E402

DATA_DIR = ML_AGENT_DIR / "data"
OUTPUTS_DIR = ML_AGENT_DIR / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"


def _naive_tokenize(text: str) -> list[str]:
    import jieba, re
    cleaned = re.sub(r"[\\$\{\}\(\)\[\],，。！？；：\s]+", " ", text)
    return [w.lower() for w in jieba.lcut(cleaned) if w.strip()]


def eval_retrieval_ablation() -> dict[str, Any]:
    from rank_bm25 import BM25Okapi

    eval_items = [
        json.loads(line)
        for line in (DATA_DIR / "eval_qa.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    retriever = HybridRetriever()
    naive_bm25 = BM25Okapi([_naive_tokenize(t) for t in retriever.corpus_texts])

    modes = [
        ("dense_lsa", "Dense Semantic (LSA 192d)"),
        ("naive_bm25", "Naive BM25 (No Formula Tok)"),
        ("bm25", "Formula-Aware BM25"),
        ("hybrid_rrf", "Formula-Aware Hybrid RRF"),
    ]

    summary_rows = []
    by_category: dict[str, dict[str, Any]] = {}

    for mode_key, mode_label in modes:
        r1_list, r3_list, r5_list, mrr_list, ndcg5_list = [], [], [], [], []
        cat_buckets: dict[str, list[float]] = {}

        for item in eval_items:
            rel_set = set(item["relevant_chunk_ids"])
            if mode_key == "naive_bm25":
                sc = naive_bm25.get_scores(_naive_tokenize(item["query"]))
                order = np.argsort(-sc)[:10]
                hit_ids = [retriever.chunks[int(i)]["chunk_id"] for i in order]
            else:
                hits = retriever.search(item["query"], top_k=10, mode=mode_key)
                hit_ids = [h["chunk_id"] for h in hits]

            r1 = 1.0 if any(cid in rel_set for cid in hit_ids[:1]) else 0.0
            r3 = 1.0 if any(cid in rel_set for cid in hit_ids[:3]) else 0.0
            r5 = 1.0 if any(cid in rel_set for cid in hit_ids[:5]) else 0.0

            mrr = 0.0
            for rank, cid in enumerate(hit_ids, 1):
                if cid in rel_set:
                    mrr = 1.0 / rank
                    break

            dcg = 0.0
            for rank, cid in enumerate(hit_ids[:5], 1):
                if cid in rel_set:
                    dcg += 1.0 / np.log2(rank + 1)
            ideal = sum(1.0 / np.log2(i + 1) for i in range(1, min(len(rel_set), 5) + 1))
            ndcg5 = dcg / ideal if ideal > 0 else 0.0

            r1_list.append(r1)
            r3_list.append(r3)
            r5_list.append(r5)
            mrr_list.append(mrr)
            ndcg5_list.append(ndcg5)

            cat_buckets.setdefault(item["category"], []).append(r5)

        summary_rows.append(
            {
                "mode": mode_key,
                "label": mode_label,
                "recall_at_1": round(float(np.mean(r1_list)), 4),
                "recall_at_3": round(float(np.mean(r3_list)), 4),
                "recall_at_5": round(float(np.mean(r5_list)), 4),
                "mrr_at_10": round(float(np.mean(mrr_list)), 4),
                "ndcg_at_5": round(float(np.mean(ndcg5_list)), 4),
            }
        )
        by_category[mode_key] = {k: round(float(np.mean(v)), 4) for k, v in cat_buckets.items()}

    # Plot Fig 5: RAG Retrieval Ablation
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), gridspec_kw={"width_ratios": [1.25, 1.0]})

    labels = [
        r["label"]
        .replace("Dense Semantic (LSA 192d)", "Dense LSA\n(192d)")
        .replace("Naive BM25 (No Formula Tok)", "Naive BM25\n(No Formula Tok)")
        .replace("Formula-Aware BM25", "Formula BM25\n(Ours)")
        .replace("Formula-Aware Hybrid RRF", "Hybrid RRF\n(BM25+LSA)")
        for r in summary_rows
    ]
    x = np.arange(len(labels))
    w = 0.25
    r1_v = [r["recall_at_1"] for r in summary_rows]
    r5_v = [r["recall_at_5"] for r in summary_rows]
    mrr_v = [r["mrr_at_10"] for r in summary_rows]

    axes[0].bar(x - w, r1_v, w, label="Recall@1", color="#94a3b8")
    axes[0].bar(x, r5_v, w, label="Recall@5", color="#2563eb")
    axes[0].bar(x + w, mrr_v, w, label="MRR@10", color="#f43f5e")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=8.8)
    axes[0].set_ylim(0, 1.12)
    axes[0].set_ylabel("Retrieval Metric")
    axes[0].set_title(f"RAG Retrieval Ablation on N={len(eval_items)} Benchmark Queries", fontweight="bold")
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)
    axes[0].legend(frameon=False)
    for i in range(len(x)):
        axes[0].text(x[i] - w, r1_v[i] + 0.015, f"{r1_v[i]:.2f}", ha="center", fontsize=7.8)
        axes[0].text(x[i], r5_v[i] + 0.015, f"{r5_v[i]:.2f}", ha="center", fontsize=7.8)
        axes[0].text(x[i] + w, mrr_v[i] + 0.015, f"{mrr_v[i]:.2f}", ha="center", fontsize=7.8)

    # Right: Category Recall@5 breakdown comparing BM25 vs Dense LSA vs Hybrid RRF
    cats = ["school_profile", "style_strategy", "exam_problem"]
    cat_cn = ["院校档案", "风格策略", "26 LaTeX真题"]
    cx = np.arange(len(cats))
    cw = 0.25
    for idx, (m_key, m_name, col) in enumerate(
        [
            ("dense_lsa", "Dense LSA", "#94a3b8"),
            ("naive_bm25", "Naive BM25", "#f59e0b"),
            ("bm25", "Formula BM25", "#10b981"),
            ("hybrid_rrf", "Hybrid RRF", "#f43f5e"),
        ]
    ):
        vals = [by_category[m_key].get(c, 0.0) for c in cats]
        axes[1].bar(cx + (idx - 1.5) * (cw * 0.8), vals, cw * 0.8, label=m_name, color=col)
        for j, v in enumerate(vals):
            axes[1].text(cx[j] + (idx - 1.5) * (cw * 0.8), v + 0.015, f"{v:.2f}", ha="center", fontsize=7.5)

    axes[1].set_xticks(cx)
    axes[1].set_xticklabels(cat_cn, fontsize=9.5)
    axes[1].set_ylim(0, 1.12)
    axes[1].set_ylabel("Recall@5")
    axes[1].set_title("Recall@5 Breakdown by Query Type", fontweight="bold")
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)
    axes[1].legend(frameon=False)

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fig5_rag_ablation.png", dpi=180)
    plt.close(fig)

    out = {
        "eval_queries_count": len(eval_items),
        "retrieval_ablation": summary_rows,
        "recall_at_5_by_category": by_category,
    }
    (OUTPUTS_DIR / "rag_metrics.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return out


def run_agent_offline_smoke() -> list[dict[str, Any]]:
    smoke_queries = [
        "2026年应用统计专硕国家线是多少？",
        "初试395分数学135报复旦大学大数据学院稳吗？",
        "找出清华大学2026年432真题里考贝叶斯后验估计的题目",
        "华东师范大学有2026年432真题吗？备考风格是什么？",
        "跟吉林大学难度相近的985平替院校有哪些？",
    ]
    results = []
    for q in smoke_queries:
        res = run_agent(q, use_llm=False)
        results.append(
            {
                "query": q,
                "intent": res["intent"],
                "tools_called": [t["tool"] for t in res["traces"]],
                "tool_summaries": [t["summary"] for t in res["traces"]],
                "answer_preview": res["answer"][:240],
            }
        )
    (OUTPUTS_DIR / "agent_smoke_results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return results


if __name__ == "__main__":
    rag_res = eval_retrieval_ablation()
    smoke_res = run_agent_offline_smoke()
    print("=== RAG Ablation ===")
    print(json.dumps(rag_res["retrieval_ablation"], ensure_ascii=False, indent=2))
    print("=== Agent Smoke ===")
    for item in smoke_res:
        print(f"- {item['query']} -> intent={item['intent']['intent']} | tools={item['tools_called']}")
