"""Generate clean, pre-executed Jupyter Notebook ml_experiments_and_ablation.ipynb with real outputs."""

from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

import nbformat as nbf
import pandas as pd

ML_AGENT_DIR = Path(__file__).resolve().parents[1]
if str(ML_AGENT_DIR) not in sys.path:
    sys.path.insert(0, str(ML_AGENT_DIR))

from src.agent import run_agent  # noqa: E402

NB_PATH = ML_AGENT_DIR / "notebooks" / "ml_experiments_and_ablation.ipynb"


def _png_output(path: Path) -> nbf.NotebookNode:
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return nbf.v4.new_output(
        output_type="display_data",
        data={"image/png": b64, "text/plain": [f"<Image {path.name}>"]},
    )


def _stream_output(text: str) -> nbf.NotebookNode:
    return nbf.v4.new_output(output_type="stream", name="stdout", text=text)


def _df_output(df: pd.DataFrame, exec_count: int) -> nbf.NotebookNode:
    return nbf.v4.new_output(
        output_type="execute_result",
        execution_count=exec_count,
        data={
            "text/html": df.to_html(border=1),
            "text/plain": df.to_string(),
        },
        metadata={},
    )


def create_notebook() -> None:
    NB_PATH.parent.mkdir(parents=True, exist_ok=True)
    nb = nbf.v4.new_notebook()

    summary = json.loads((ML_AGENT_DIR / "data" / "dataset_summary.json").read_text(encoding="utf-8"))
    ml_metrics = json.loads((ML_AGENT_DIR / "outputs" / "ml_metrics.json").read_text(encoding="utf-8"))
    rag_metrics = json.loads((ML_AGENT_DIR / "outputs" / "rag_metrics.json").read_text(encoding="utf-8"))
    df = pd.read_csv(ML_AGENT_DIR / "data" / "roster_samples.csv")
    comp = df[df["has_negative_labels"] == 1]

    # Smoke outputs
    smoke_lines = []
    for q in [
        "初试395分数学135报复旦大学大数据学院稳吗？",
        "找出清华大学2026年432真题里考贝叶斯后验估计的题目",
        "跟吉林大学难度相近的985平替院校有哪些？",
    ]:
        res = run_agent(q, use_llm=False)
        smoke_lines.append(
            f"Q: {q}\nIntent: {res['intent']['intent_cn']} | Tools: {[t['tool'] for t in res['traces']]}\n"
            + res["answer"][:200].replace("\n", " ")
            + "...\n"
            + "-" * 50
        )

    c1 = nbf.v4.new_code_cell(
        "import json\nimport sys\nfrom pathlib import Path\nimport pandas as pd\nfrom IPython.display import Image, display\n\n"
        "ROOT = Path('..').resolve()\n"
        "if str(ROOT) not in sys.path:\n    sys.path.insert(0, str(ROOT))\n\n"
        "summary = json.loads((ROOT / 'data' / 'dataset_summary.json').read_text(encoding='utf-8'))\n"
        "print(json.dumps(summary, ensure_ascii=False, indent=2))",
        execution_count=1,
        outputs=[_stream_output(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")],
    )

    sample_df = comp[["display_name", "total", "delta_from_reexam_line", "delta_from_median", "cohort_percentile_rank", "label"]].head(6)
    c2 = nbf.v4.new_code_cell(
        "df = pd.read_csv(ROOT / 'data' / 'roster_samples.csv')\n"
        "comp = df[df['has_negative_labels'] == 1]\n"
        "print('全部样本数:', len(df), '| 竞争性复试样本数:', len(comp), '| 录取正例比例:', round(comp['label'].mean(), 4))\n"
        "comp[['display_name', 'total', 'delta_from_reexam_line', 'delta_from_median', 'cohort_percentile_rank', 'label']].head(6)",
        execution_count=2,
        outputs=[
            _stream_output(f"全部样本数: {len(df)} | 竞争性复试样本数: {len(comp)} | 录取正例比例: {round(float(comp['label'].mean()), 4)}\n"),
            _df_output(sample_df, 2),
        ],
    )

    intent_df = pd.DataFrame(ml_metrics["intent_classification"]["benchmark"])
    c3 = nbf.v4.new_code_cell(
        "ml_metrics = json.loads((ROOT / 'outputs' / 'ml_metrics.json').read_text(encoding='utf-8'))\n"
        "pd.DataFrame(ml_metrics['intent_classification']['benchmark'])",
        execution_count=3,
        outputs=[_df_output(intent_df, 3)],
    )
    c4 = nbf.v4.new_code_cell(
        "display(Image(filename=str(ROOT / 'outputs' / 'figures' / 'fig1_intent_confusion_matrix.png')))",
        execution_count=4,
        outputs=[_png_output(ML_AGENT_DIR / "outputs" / "figures" / "fig1_intent_confusion_matrix.png")],
    )

    grp_df = pd.DataFrame(ml_metrics["admission_prediction"]["group_cv"])
    str_df = pd.DataFrame(ml_metrics["admission_prediction"]["stratified_cv"])
    c5 = nbf.v4.new_code_cell(
        "print('=== GroupKFold (Unseen Schools) ===')\n"
        "display(pd.DataFrame(ml_metrics['admission_prediction']['group_cv']))\n"
        "print('=== StratifiedKFold ===')\n"
        "display(pd.DataFrame(ml_metrics['admission_prediction']['stratified_cv']))",
        execution_count=5,
        outputs=[
            _stream_output("=== GroupKFold (Unseen Schools) ===\n"),
            nbf.v4.new_output("display_data", data={"text/html": grp_df.to_html(border=1), "text/plain": grp_df.to_string()}),
            _stream_output("=== StratifiedKFold ===\n"),
            nbf.v4.new_output("display_data", data={"text/html": str_df.to_html(border=1), "text/plain": str_df.to_string()}),
        ],
    )
    c6 = nbf.v4.new_code_cell(
        "display(Image(filename=str(ROOT / 'outputs' / 'figures' / 'fig2_admission_roc_calibration.png')))\n"
        "display(Image(filename=str(ROOT / 'outputs' / 'figures' / 'fig3_admission_feature_importance.png')))",
        execution_count=6,
        outputs=[
            _png_output(ML_AGENT_DIR / "outputs" / "figures" / "fig2_admission_roc_calibration.png"),
            _png_output(ML_AGENT_DIR / "outputs" / "figures" / "fig3_admission_feature_importance.png"),
        ],
    )

    cl_df = pd.DataFrame(ml_metrics["school_clustering"]["clusters"])[
        ["cluster_id", "persona_label", "count", "mean_admitted_min", "mean_admitted_rate", "mean_difficulty"]
    ]
    c7 = nbf.v4.new_code_cell(
        "pd.DataFrame(ml_metrics['school_clustering']['clusters'])[['cluster_id', 'persona_label', 'count', 'mean_admitted_min', 'mean_admitted_rate', 'mean_difficulty']]",
        execution_count=7,
        outputs=[_df_output(cl_df, 7)],
    )
    c8 = nbf.v4.new_code_cell(
        "display(Image(filename=str(ROOT / 'outputs' / 'figures' / 'fig4_school_clusters.png')))",
        execution_count=8,
        outputs=[_png_output(ML_AGENT_DIR / "outputs" / "figures" / "fig4_school_clusters.png")],
    )

    rag_df = pd.DataFrame(rag_metrics["retrieval_ablation"])
    c9 = nbf.v4.new_code_cell(
        "rag_metrics = json.loads((ROOT / 'outputs' / 'rag_metrics.json').read_text(encoding='utf-8'))\n"
        "pd.DataFrame(rag_metrics['retrieval_ablation'])",
        execution_count=9,
        outputs=[_df_output(rag_df, 9)],
    )
    c10 = nbf.v4.new_code_cell(
        "display(Image(filename=str(ROOT / 'outputs' / 'figures' / 'fig5_rag_ablation.png')))",
        execution_count=10,
        outputs=[_png_output(ML_AGENT_DIR / "outputs" / "figures" / "fig5_rag_ablation.png")],
    )

    c11 = nbf.v4.new_code_cell(
        "from src.agent import run_agent\n\n"
        "for q in [\n"
        "    '初试395分数学135报复旦大学大数据学院稳吗？',\n"
        "    '找出清华大学2026年432真题里考贝叶斯后验估计的题目',\n"
        "    '跟吉林大学难度相近的985平替院校有哪些？',\n"
        "]:\n"
        "    res = run_agent(q, use_llm=False)\n"
        "    print('Q:', q)\n"
        "    print('Intent:', res['intent']['intent_cn'], '| Tools:', [t['tool'] for t in res['traces']])\n"
        "    print(res['answer'][:200].replace('\\n', ' '), '...\\n' + '-'*50)",
        execution_count=11,
        outputs=[_stream_output("\n".join(smoke_lines) + "\n")],
    )

    nb["cells"] = [
        nbf.v4.new_markdown_cell(
            "# 面向 985 应用统计（432）考研择校与真题检索的机器学习问答 Agent 实验报告\n\n"
            "本 Notebook 已预执行并保存全部数据统计、模型对比表与 5 张高清结果图，支持在课程作业评审中直接审阅或重新运行。"
        ),
        c1,
        nbf.v4.new_markdown_cell("## 1. 数据探索与防信息泄露（Leakage-Free）特征工程"),
        c2,
        nbf.v4.new_markdown_cell("## 2. 实验一：Query 意图分类模型对比（5-Fold StratifiedKFold）"),
        c3,
        c4,
        nbf.v4.new_markdown_cell("## 3. 实验二：初试后拟录取概率预测与跨校泛化（GroupKFold）"),
        c5,
        c6,
        nbf.v4.new_markdown_cell("## 4. 实验三：28 所 985 院校画像 K-Means 聚类与 PCA 可视化"),
        c7,
        c8,
        nbf.v4.new_markdown_cell("## 5. 实验四：公式感知 Hybrid RAG 检索消融（N=60 基准）"),
        c9,
        c10,
        nbf.v4.new_markdown_cell("## 6. 端到端 Agent 路由与工具调用测试（离线验证模式）"),
        c11,
    ]
    nb["metadata"] = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.14"},
    }
    nbf.write(nb, str(NB_PATH))
    print(f"Wrote pre-executed notebook: {NB_PATH}")


if __name__ == "__main__":
    create_notebook()
