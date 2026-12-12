# 985 应用统计（432）智能问答 Agent（机器学习课程大作业）

基于 **28 所 985 高校（43 个方向）2026 复试/拟录取名单、历年分数线趋势及 23 套 2026 年 432 LaTeX 真题** 构建的机器学习 + Hybrid RAG + DeepSeek Tool-Calling 问答系统。

- **在线 Web 体验地址**：https://ponderous123811-stat432-985-ml-agent-app-96ruur.streamlit.app/

## 目录结构

```text
ml_agent/
├── app.py                              # Streamlit 多页面主入口
├── app_pages/
│   ├── qa_agent.py                     # 智能问答 Agent 对话界面（含工具链与 ECharts 图表）
│   ├── predictor_dashboard.py          # 432 录取概率预测器与 985 院校画像聚类看板
│   └── ml_experiments.py               # ML 交叉验证、校准曲线与 RAG 消融实验看板
├── src/
│   ├── build_dataset.py                # 从 dist/*.js 无损构建 JSON/CSV/JSONL 数据集
│   ├── data_benchmarks.py              # 生成 220 条意图数据集与 60 条 RAG 基准集
│   ├── ml_models.py                    # 训练意图分类、录取预测（含 GroupKFold）与 K-Means 聚类
│   ├── hybrid_rag.py                   # 公式感知 BM25 + Dense LSA + Hybrid RRF 检索器
│   ├── tools.py                        # 5 个 Agent 工具及 OpenAI/DeepSeek Function Schema
│   └── agent.py                        # ML 前置路由 + DeepSeek Tool-Calling + 离线降级引擎
├── scripts/
│   ├── run_experiments.py              # 运行 RAG 消融实验与 Agent 离线冒烟测试
│   ├── build_notebook.py               # 生成含运行输出与图表的实验 Notebook
├── notebooks/
│   └── ml_experiments_and_ablation.ipynb # 预执行可复现 Jupyter Notebook
├── tests/
│   └── test_app_and_pipeline.py        # 自动化端到端验证（工具层 + Streamlit AppTest）
├── data/                               # 已构建的结构化数据、标注集与 434 条 RAG 分块
├── artifacts/                          # 保存的 .joblib 模型与聚类结果
├── outputs/                            # 实验指标 JSON 与 5 张高分辨率结果图
├── REPORT.md                           # 课程大作业完整实验报告
├── requirements.txt
└── .env.example
```

## 快速运行（独立提交包内可直接运行）

> 本作业包已内置完整清洗后的 `data/`、`artifacts/` 与 `outputs/`，无需依赖原上游项目即可独立复现全部实验、测试与 Web 演示。

```powershell
# 1. 创建/激活环境并安装依赖
pip install -r requirements.txt

# 2. （可选）配置 DeepSeek API Key，也可直接在网页左侧边栏输入；不配则自动走本地离线引擎
Copy-Item .env.example .env

# 3. 复现 ML 模型训练、RAG 消融实验与自动化测试
$env:PYTHONPATH="."
python src/ml_models.py
python scripts/run_experiments.py
python tests/test_app_and_pipeline.py

# 4. 启动 Streamlit 多页面交互 Web 应用
streamlit run app.py
```

注：`src/build_dataset.py` 仅用于在有原始前端构建产物（`dist/`）时重新抽取数据；正常评测直接基于 `data/` 运行即可。
