"""Formula-aware Chinese + LaTeX Hybrid RAG Retriever (BM25 + Dense LSA + TF-IDF + RRF)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import jieba
import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

DATA_DIR = Path(__file__).resolve().parents[1] / "data"

DOMAIN_TERMS = [
    "应用统计", "数理统计", "概率论", "极大似然估计", "矩估计", "无偏估计", "有效估计",
    "充分统计量", "因子分解定理", "置信区间", "假设检验", "拒绝域", "功效函数", "显著性水平",
    "方差分析", "回归分析", "多元线性回归", "最小二乘", "加权最小二乘", "异方差", "时间序列",
    "宽平稳", "自回归", "指数分布", "帕累托分布", "正态分布", "卡方分布", "均匀分布",
    "贝叶斯估计", "先验分布", "后验分布", "特征函数", "极限分布", "中心极限定理", "大数定律",
    "抽样分布", "系统抽样", "分层抽样", "整群抽样", "随机抽样", "主成分分析", "因子分析",
    "拟录取", "复试名单", "复试比例", "淘汰率", "国家线", "初复试", "参考书目", "真题风格",
    "茆诗松", "贾俊平", "应坚刚", "韦来生", "陈希孺", "李贤平", "何晓群", "王燕", "金勇进",
    "王松桂", "盛骤", "陈家鼎", "经金学院", "数统学院", "大数据学院", "统计学院",
]

for _term in DOMAIN_TERMS:
    jieba.add_word(_term)

LATEX_TOKEN_RE = re.compile(
    r"\\[a-zA-Z]+|[A-Za-z]+(?:_[A-Za-z0-9\{\}]+)?(?:\^[A-Za-z0-9\{\}]+)?|\d+(?:\.\d+)?"
)


def formula_aware_tokenize(text: str) -> list[str]:
    """Tokenize Chinese text while preserving LaTeX commands, math symbols, and numbers."""
    if not text:
        return []
    math_tokens = [m.lower() for m in LATEX_TOKEN_RE.findall(text)]
    # Remove punctuation/whitespace for jieba word segmentation
    cleaned = re.sub(r"[\\$\{\}\(\)\[\],，。！？；：、“”‘’\s\|]+", " ", text)
    zh_tokens = [t.strip().lower() for t in jieba.lcut_for_search(cleaned) if t.strip()]
    # Add short Chinese character bigrams for robustness on unseen school abbreviations
    zh_chars = re.sub(r"[^\u4e00-\u9fff]", "", text)
    bigrams = [zh_chars[i : i + 2] for i in range(max(len(zh_chars) - 1, 0))]
    return zh_tokens + math_tokens + bigrams


def whitespace_analyzer(text: str) -> list[str]:
    return formula_aware_tokenize(text)


class HybridRetriever:
    """Multi-signal retriever supporting BM25, Dense LSA, Sparse TF-IDF, and RRF fusion."""

    def __init__(self, chunks_path: Path | None = None, lsa_dim: int = 192):
        path = chunks_path or (DATA_DIR / "rag_chunks.jsonl")
        self.chunks: list[dict[str, Any]] = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.corpus_texts = [f"{c['title']}\n{c['text']}" for c in self.chunks]
        self.tokenized_corpus = [formula_aware_tokenize(t) for t in self.corpus_texts]

        # 1. BM25Okapi index
        self.bm25 = BM25Okapi(self.tokenized_corpus, k1=1.5, b=0.75)

        # 2. Sparse TF-IDF (formula-aware word + char_wb)
        self.tfidf = TfidfVectorizer(
            tokenizer=formula_aware_tokenize,
            token_pattern=None,
            lowercase=False,
            sublinear_tf=True,
            max_features=12000,
        )
        self.tfidf_matrix = self.tfidf.fit_transform(self.corpus_texts)

        # 3. Dense Semantic LSA index (TruncatedSVD over TF-IDF)
        n_comp = min(lsa_dim, max(2, self.tfidf_matrix.shape[1] - 1), len(self.chunks) - 1)
        self.svd = TruncatedSVD(n_components=n_comp, random_state=42)
        dense_raw = self.svd.fit_transform(self.tfidf_matrix)
        self.dense_matrix = normalize(dense_raw, norm="l2")

        # Lookup sets for school alias detection in queries
        self.school_names = sorted(
            {c["school_name"] for c in self.chunks if c.get("school_name") and c["school_name"] != "全国国家线"},
            key=len,
            reverse=True,
        )

    def _filter_indices(
        self,
        school_filter: str | None = None,
        chunk_types: list[str] | None = None,
    ) -> list[int]:
        valid = []
        sf = school_filter.strip() if school_filter else ""
        for idx, c in enumerate(self.chunks):
            if chunk_types and c["chunk_type"] not in chunk_types:
                continue
            if sf:
                hay = f"{c.get('school_name', '')} {c.get('display_name', '')} {c.get('title', '')}"
                if sf not in hay:
                    continue
            valid.append(idx)
        return valid

    def score_all(self, query: str) -> dict[str, np.ndarray]:
        q_tokens = formula_aware_tokenize(query)
        bm25_scores = np.asarray(self.bm25.get_scores(q_tokens), dtype=float)

        q_tfidf = self.tfidf.transform([query])
        tfidf_scores = (self.tfidf_matrix @ q_tfidf.T).toarray().ravel()

        q_dense = normalize(self.svd.transform(q_tfidf), norm="l2")
        dense_scores = (self.dense_matrix @ q_dense.T).ravel()

        return {
            "bm25": bm25_scores,
            "tfidf": tfidf_scores,
            "dense_lsa": dense_scores,
        }

    def search(
        self,
        query: str,
        top_k: int = 5,
        mode: str = "hybrid_rrf",
        school_filter: str | None = None,
        chunk_types: list[str] | None = None,
        rrf_k: int = 40,
    ) -> list[dict[str, Any]]:
        """Retrieve top_k chunks using mode in {'bm25', 'dense_lsa', 'tfidf', 'hybrid_rrf'}."""
        valid_indices = self._filter_indices(school_filter=school_filter, chunk_types=chunk_types)
        if not valid_indices and school_filter:
            # Fallback to unfiltered if exact filter returns empty
            valid_indices = self._filter_indices(school_filter=None, chunk_types=chunk_types)

        scores_map = self.score_all(query)
        n = len(self.chunks)
        valid_mask = np.zeros(n, dtype=bool)
        valid_mask[valid_indices] = True

        # Detect explicit school mentions in query for mild entity alignment boost in hybrid mode
        mentioned_schools = [s for s in self.school_names if s in query]

        if mode in {"bm25", "dense_lsa", "tfidf"}:
            raw_scores = scores_map[mode].copy()
            raw_scores[~valid_mask] = -1e9
            order = np.argsort(-raw_scores)[:top_k]
            final_scores = raw_scores
        elif mode == "hybrid_rrf":
            # Weighted Reciprocal Rank Fusion over Formula-Aware BM25 + Dense LSA
            # Keeps exact LaTeX/entity precision of BM25 while incorporating LSA semantic signals.
            weights = {"bm25": 2.4, "dense_lsa": 0.5, "tfidf": 0.2}
            rrf_scores = np.zeros(n, dtype=float)
            for name, w in weights.items():
                s = scores_map[name].copy()
                s[~valid_mask] = -1e9
                ranked = np.argsort(-s)
                for rank_pos, doc_idx in enumerate(ranked):
                    if not valid_mask[doc_idx]:
                        break
                    rrf_scores[doc_idx] += w / (15 + rank_pos + 1)

            rrf_scores[~valid_mask] = -1e9
            order = np.argsort(-rrf_scores)[:top_k]
            final_scores = rrf_scores
        else:
            raise ValueError(f"Unknown retrieval mode: {mode}")

        results = []
        for rank, idx in enumerate(order, 1):
            if final_scores[idx] < -1e8:
                continue
            ch = self.chunks[int(idx)]
            results.append(
                {
                    "rank": rank,
                    "chunk_id": ch["chunk_id"],
                    "chunk_type": ch["chunk_type"],
                    "school_id": ch["school_id"],
                    "display_name": ch["display_name"],
                    "title": ch["title"],
                    "score": round(float(final_scores[idx]), 5),
                    "bm25_score": round(float(scores_map["bm25"][idx]), 4),
                    "dense_score": round(float(scores_map["dense_lsa"][idx]), 4),
                    "text": ch["text"],
                }
            )
        return results
