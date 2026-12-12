# 项目文件说明文档（`ml_agent` / `985_stat432_ml_agent`）

本文件详细说明本机器学习课程大作业目录中**每一个文件夹与文件的作用、输入输出及运行关系**，方便本地二次开发、助教批阅与答辩演示。

---

## 一、目录结构总览

```text
ml_agent/
├── app.py                              # Streamlit 多页面 Web 应用总入口
├── .streamlit/config.toml              # 界面视觉主题与亮/暗模式配色配置
├── .env.example                        # DeepSeek API Key 环境变量模板
├── requirements.txt                    # Python 第三方依赖清单
├── README.md                           # 快速安装与启动运行指南
├── REPORT.md                           # 机器学习课程大作业完整实验报告
├── FILE_GUIDE.md                       # 本文件：项目全量文件用途说明书
│
├── app_pages/                          # Web 前端 3 大功能子页面
│   ├── qa_agent.py                     # 页面 1：智能问答 Agent 对话台
│   ├── predictor_dashboard.py          # 页面 2：432 录取概率预测 & 院校聚类看板
│   └── ml_experiments.py               # 页面 3：交叉验证与 RAG 消融实验看板
│
├── src/                                # 核心数据、机器学习、检索与 Agent 后端模块
│   ├── __init__.py                     # Python 包初始化标识
│   ├── build_dataset.py                # 原始前端 JS 数据清洗与结构化抽取脚本
│   ├── data_benchmarks.py              # 意图分类训练集与 RAG 评测基准生成脚本
│   ├── ml_models.py                    # 三大机器学习模型训练、跨校验证与绘图引擎
│   ├── hybrid_rag.py                   # 公式感知混合检索引擎（BM25 + LSA + RRF）
│   ├── tools.py                        # 供 Agent 调用的 5 个核心业务与 ML 工具
│   └── agent.py                        # ML 意图路由 + DeepSeek Tool-Calling + 离线引擎
│
├── scripts/                            # 实验批量评测与 Notebook 自动构建脚本
│   ├── run_experiments.py              # 运行 RAG 消融实验与 Agent 端到端冒烟测试
│   └── build_notebook.py               # 自动生成并预执行实验复现 Notebook
│
├── tests/                              # 自动化回归测试
│   └── test_app_and_pipeline.py        # 工具边界、离线 Agent 与 3 大前端页面自动化测试
│
├── notebooks/                          # 交互式实验报告笔记本
│   └── ml_experiments_and_ablation.ipynb
│
├── paper/                              # 学术论文版报告源码与 PDF 成品
│   ├── main.tex                        # 标准 XeLaTeX 学术论文源码（Overleaf 可直接编译）
│   └── report_paper.pdf                # 7 页排版完成的学术论文 PDF
│
├── data/                               # 清洗后的结构化数据与评测基准集（共 8 个文件）
├── artifacts/                          # 训练好的序列化模型与聚类结果（共 3 个文件）
└── outputs/                            # 评估指标 JSON 与 5 张高分辨率论文级图表
```

---

## 二、根目录文件（运行入口、文档与配置）

| 文件路径 | 作用说明 |
| :--- | :--- |
| `app.py` | **Web 应用主入口**：初始化多页面导航、会话状态管理、左侧边栏（DeepSeek API Key 输入、模型切换 `deepseek-chat` / `deepseek-reasoner`、离线/在线开关及历史会话管理）。运行 `streamlit run app.py` 即启动整个系统。 |
| `.streamlit/config.toml` | **UI 主题配置**：定义 Streamlit 圆角、边距以及浅色/深色（`theme.light` / `theme.dark`）主色调、侧边栏配色。 |
| `.env.example` | **环境变量模板**：演示如何配置 `DEEPSEEK_API_KEY`、`DEEPSEEK_BASE_URL` 与 `DEEPSEEK_MODEL`。本地使用时可复制为 `.env`；作业提交包中故意不含真实 `.env`，防止密钥泄露。 |
| `requirements.txt` | **依赖库清单**：列出运行全部模块所需的包及最低版本要求（`scikit-learn>=1.6`、`streamlit>=1.57`、`jieba`、`rank-bm25`、`openai` 等）。 |
| `README.md` | **快速上手文档**：提供环境安装、模型重训与 Streamlit 启动命令。 |
| `REPORT.md` | **大作业正式实验报告**：涵盖问题背景、防信息泄露审计、数学建模、4 组对比消融实验表格、误差分析及 5 张结果图引用。 |
| `FILE_GUIDE.md` | **文件说明文档**（即本文件）：逐一解释文件夹下所有文件的职责。 |

---

## 三、前端子页面（`app_pages/`）

| 文件路径 | 作用说明 |
| :--- | :--- |
| `app_pages/qa_agent.py` | **页面 1 —— 智能问答 Agent**：提供预设快捷提问、流式/多轮对话展示，可折叠查看后端的 **ML 意图分类置信度分布** 与 **每一步工具调用的参数和原始 JSON 返回**，并在预测概率时自动绘制 ECharts 柱状对比图。 |
| `app_pages/predictor_dashboard.py` | **页面 2 —— 432 录取概率预测 & 985 聚类看板**：支持选择 985 院校方向并输入初试总分、数学、432 专业课分数，实时计算校准后拟录取概率、同校队列分位与同类平替推荐；下方展示 K-Means ($K=3$) 的 ECharts PCA 散点分布与三大梯队成员清单。 |
| `app_pages/ml_experiments.py` | **页面 3 —— 机器学习实验与消融看板**：通过分段切换控件展示 4 个模块的可视化指标与高分辨率图像（意图分类、跨校逻辑回归 vs 树模型、院校画像聚类、Formula-Aware RAG 消融）。 |

---

## 四、核心后端代码（`src/`）

| 文件路径 | 作用说明 |
| :--- | :--- |
| `src/__init__.py` | Python 包标识文件，使 `src.*` 可被跨模块正常导入。 |
| `src/build_dataset.py` | **上游数据抽取器**：调用 Node.js 安全解析原小红书小工具产物 `dist/schools-data.js` 与 `dist/exams-latex.js`，清洗导出 `data/` 下的核心数据（提交包内 `data/` 已预生成完毕，正常跑作业无需再依赖 `dist/`）。 |
| `src/data_benchmarks.py` | **评测集生成器**：构造 220 条四分类查询数据集 `intent_dataset.jsonl` 与 60 条带有标准答案分块 ID 的 `eval_qa.jsonl`，用于量化评测路由分类器与 RAG 检索器。 |
| `src/ml_models.py` | **核心机器学习训练引擎**：负责训练并评估三大模块——① 四分类 `TF-IDF + Calibrated LinearSVC` 意图路由器；② 基于无泄露复试前特征的 14 维拟录取预测器（对比 `LogisticRegression`、`Calibrated RandomForest`、`HistGradientBoosting`，执行 5-Fold `StratifiedKFold` 与跨校 `GroupKFold`）；③ 基于 7 维录取特征 + `styleSummary` SVD 文本潜向量的 `K-Means + PCA` 聚类；同时自动导出模型与前 4 张实验图。 |
| `src/hybrid_rag.py` | **公式感知混合检索引擎**：实现 `formula_aware_tokenize`（保留 `\theta`、`U(a,b)` 等 LaTeX 数学词元 + 注入 60 余个 432 统计学专有名词 + `jieba` 分词），支持 `dense_lsa`、`naive_bm25`、`bm25` 与多路倒数排名融合 `hybrid_rrf` 检索。 |
| `src/tools.py` | **Agent 工具箱与 Schema 定义**：封装 5 个严格查库/算模型工具——`query_school_info`（查国家线/分数线/参考书）、`compare_schools`（多校 PK）、`predict_admission_prob`（调用逻辑回归预测概率与分位）、`recommend_similar_schools`（基于聚类/分数的冲稳保与平替推荐）、`search_exams_and_strategies`（Hybrid RRF 检索 26 真题与备考风格，带缺失真题防幻觉提示），同时提供 DeepSeek/OpenAI Function-Calling JSON Schema。 |
| `src/agent.py` | **Agent 编排中枢**：先调用本地 `Calibrated LinearSVC` 获取用户意图与置信度；若配置了 DeepSeek API Key 且启用在线模式，则将意图先验和系统提示词注入 DeepSeek 多轮 Tool-Calling 循环；否则走零幻觉确定性本地 ML + RAG 离线推理管线，并记录完整执行轨迹 `traces`。 |

---

## 五、脚本、测试与 Notebook（`scripts/`、`tests/`、`notebooks/`）

| 文件路径 | 作用说明 |
| :--- | :--- |
| `scripts/run_experiments.py` | **消融与冒烟测试脚本**：在 60 条 Golden QA 基准上对比 `Dense LSA`、`Naive BM25`、`Formula-Aware BM25` 与 `Hybrid RRF` 的 Recall@K / MRR@10 / nDCG@5，生成第 5 张消融图并保存 `rag_metrics.json`；同时对 5 个典型问题运行离线 Agent 端到端测试。 |
| `scripts/build_notebook.py` | **Notebook 自动构建脚本**：读取最新数据集、指标 JSON、5 张图表及实时 Agent 轨迹，生成带完整运行输出（可直接预览图表与表格，无需从头跑）的 `.ipynb` 文件。 |
| `notebooks/ml_experiments_and_ablation.ipynb` | **预执行 Jupyter Notebook**：面向教师/评阅人的交互式实验记录本，按实验顺序展示数据审计、三类 ML 模型验证、RAG 消融和 Agent 案例。 |
| `paper/main.tex` | **XeLaTeX 学术论文源码**：基于 `ctexart` 中文论文排版规范编写，含三线表、公式编号、5 张高清结果图引用与参考文献，上传 Overleaf（XeLaTeX）或本地 TeX Live 即可直接编译。 |
| `paper/report_paper.pdf` | **7 页学术论文 PDF 成品**：与 `main.tex` 内容完全一致、公式与图表渲染完备的可直接提交版 PDF 报告。 |
| `tests/test_app_and_pipeline.py` | **自动化测试套件**：验证预测工具数值合法性、缺真题学校的防幻觉提示、离线 Agent 路由正确性，并使用 Streamlit 官方 `AppTest` 模拟测试全部 3 个 Web 页面与 4 个实验切换标签无任何报错。 |

---

## 六、数据资产（`data/`）

| 文件路径 | 内容与规模 |
| :--- | :--- |
| `data/dataset_summary.json` | 数据集总体审计摘要（43 个方向、38 个含 26 真题方向、23 套独立真题、1,509 条总名单、1,345 条 30 校竞争性名单、434 条知识分块）。 |
| `data/schools.json` | 28 所 985 高校共 43 个应用统计（432）招生方向的完整档案（复试/拟录取统计、初复试权重、参考书目、学费学制、备考风格总结）。 |
| `data/exams.json` | 23 套 2026 年 432 统计学回忆版 LaTeX 真题原文、分题型模块与分值结构。 |
| `data/national_lines.json` | 2019–2026 年应用统计专硕（025200）A 区与 B 区国家线及单科线。 |
| `data/roster_samples.csv` | 1,509 条 2026 年候选人脱敏复试/拟录取成绩明细（含总分、单科分及是否拟录取二值标签）。 |
| `data/rag_chunks.jsonl` | 434 条切分完毕的知识检索块（1 条国家线 + 43 条院校档案 + 41 条风格策略 + 349 道 2026 真题小题）。 |
| `data/intent_dataset.jsonl` | 220 条四分类自然语言提问语料及人工/规则核验标签（各 55 条均衡分布）。 |
| `data/eval_qa.jsonl` | 60 条 RAG 评测查询集，每条标注了期望命中的标准 `chunk_id` 与所属类别。 |

---

## 七、模型产物与实验输出（`artifacts/`、`outputs/`）

| 文件路径 | 作用说明 |
| :--- | :--- |
| `artifacts/intent_model.joblib` | 训练好的四分类意图路由器模型包（`FeatureUnion TF-IDF + Calibrated LinearSVC` 及标签映射字典）。 |
| `artifacts/admission_model.joblib` | 选定的最优跨校泛化拟录取概率预测模型包（`StandardScaler + LogisticRegression` 及 14 维特征名列表）。 |
| `artifacts/school_clusters.json` | 无监督 `K-Means`（$K=3$）与 `PCA` 降维结果，包含 42 个有效方向的簇标签、二维坐标及三大梯队画像统计。 |
| `outputs/ml_metrics.json` | 意图分类 4 模型对比、混淆矩阵、录取预测 5-Fold `StratifiedKFold` & `GroupKFold` 全指标、排列特征重要性及聚类轮廓系数。 |
| `outputs/rag_metrics.json` | 4 种检索方案在 60 条评测集上的 Recall@1/3/5、MRR@10、nDCG@5 与分题型召回明细。 |
| `outputs/agent_smoke_results.json` | 5 条典型测试问题在离线 Agent 下的意图概率分布、调用工具链与回复预览。 |
| `outputs/figures/fig1_intent_confusion_matrix.png` | **图 1**：4 种意图分类方法指标对比与 `Calibrated LinearSVC` 混淆矩阵。 |
| `outputs/figures/fig2_admission_roc_calibration.png` | **图 2**：跨校 `GroupKFold` 下三类模型的 ROC 曲线与概率可靠性校准曲线。 |
| `outputs/figures/fig3_admission_feature_importance.png` | **图 3**：`GroupKFold` 排列特征重要性（Permutation Importance）排序图。 |
| `outputs/figures/fig4_school_clusters.png` | **图 4**：`K-Means` 轮廓系数扫描与 `PCA` 二维院校梯队散点图。 |
| `outputs/figures/fig5_rag_ablation.png` | **图 5**：4 种 RAG 方案检索指标对比消融柱状图。 |
