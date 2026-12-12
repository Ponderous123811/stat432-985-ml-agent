"""Automated verification suite using AppTest + ML/Agent checks."""

from __future__ import annotations

import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

ML_AGENT_DIR = Path(__file__).resolve().parents[1]
if str(ML_AGENT_DIR) not in sys.path:
    sys.path.insert(0, str(ML_AGENT_DIR))

from src.agent import run_agent  # noqa: E402
from src.tools import predict_admission_prob, search_exams_and_strategies  # noqa: E402


def test_ml_and_rag_tools() -> None:
    pred = predict_admission_prob("复旦大学 · 大数据学院", 395, 135, 128)
    assert pred["found"] is True
    p0 = pred["predictions"][0]
    assert 0.0 <= p0["predicted_admission_prob"] <= 1.0
    assert p0["passed_2026_reexam_line"] is True

    missing_exam = search_exams_and_strategies("贝叶斯", school_name="华东师范大学", scope="exams")
    assert missing_exam["notice"] is not None

    res = run_agent("395分考复旦大数据稳吗？", use_llm=False)
    assert res["intent"]["intent"] == "school_recommend_predict"
    assert res["traces"] and res["answer"]


def test_streamlit_pages_with_apptest() -> None:
    app_path = str(ML_AGENT_DIR / "app.py")

    # 1. Default page: QA Agent
    at = AppTest.from_file(app_path, default_timeout=20).run()
    assert not at.exception, f"QA Agent raised: {at.exception}"

    # Submit a chat question in offline mode
    at.chat_input(key="qa_chat_input").set_value("2026年应用统计专硕国家线是多少？").run(timeout=20)
    assert not at.exception, f"Chat submit raised: {at.exception}"
    assert len(at.chat_message) >= 2

    # 2. Predictor & Clustering Dashboard page
    at.switch_page("app_pages/predictor_dashboard.py").run(timeout=20)
    assert not at.exception, f"Predictor Dashboard raised: {at.exception}"
    assert len(at.metric) == 4
    assert len(at.echarts_chart) >= 1

    # 3. ML Experiments page across all 4 sections
    at.switch_page("app_pages/ml_experiments.py").run(timeout=20)
    assert not at.exception, f"ML Experiments raised: {at.exception}"
    for sec in [
        "1. 意图分类路由",
        "2. 录取概率预测与校准",
        "3. 院校画像聚类",
        "4. 公式感知 RAG 消融",
    ]:
        at.get("segmented_control")[0].set_value(sec).run(timeout=20)
        assert not at.exception, f"Section {sec} raised: {at.exception}"


if __name__ == "__main__":
    test_ml_and_rag_tools()
    test_streamlit_pages_with_apptest()
    print("ALL TESTS PASSED!")
