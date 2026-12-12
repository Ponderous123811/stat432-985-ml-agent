# 机器学习课程大作业实验报告

**题目**：面向 985 应用统计（432）考研择校与真题检索的多模块机器学习问答 Agent 系统设计与消融分析  
**关键词**：机器学习路由；跨校泛化预测；概率校准；无监督聚类；公式感知 Hybrid RAG；Tool-Calling Agent

---

## 摘要

应用统计专业硕士（025200）考研择校涉及多所高校差异化的初复试规则、复试淘汰风险评估及含大量 LaTeX 数学表达式的专业课真题检索。传统通用大语言模型（LLM）在垂直院校分数线、复试名单分布与最新回忆版真题上缺乏时效数据，易产生参数幻觉。本大作业基于 28 所 985 高校（43 个院系/方向）2026 年复试/拟录取真实名单、2019–2026 年国家线及 23 套（覆盖 38 个方向）2026 年 432 统计学 LaTeX 真题，构建了一套“本地机器学习决策引擎 + 公式感知混合检索 + 大模型工具调用（ReAct）”协同的智能问答 Agent 系统，并支持零 API Key 离线降级复现。

实验表明：（1）在 220 条四分类查询基准上，融合多粒度字符/词特征与数学词元的 `TF-IDF + Calibrated LinearSVC` 意图分类器达到 **78.18% 准确率与 0.7798 Macro-F1**，较启发式规则基线（0.6639）提升 **+0.1159**；（2）在严格剔除仅公布拟录取名单院校的 30 所竞争性复试队列（$N=1,345$）上，采用无信息泄露的复试前相对位次特征，**正则化逻辑回归（Logistic Regression）在按院校分组留一的 5-Fold `GroupKFold` 跨校泛化测试中取得最高 `ROC-AUC = 0.8543`、`PR-AUC = 0.9587` 及最低 `Brier Score = 0.1227`**，明显优于在跨校场景下轻微过拟合的树模型；（3）无监督 `K-Means` 结合 `PCA`（累计方差解释率 `70.48%`）将 42 个有效方向稳定划分为三大考研梯队画像；（4）在 60 条标准检索消融基准上，保留 LaTeX 数学原子词元与领域词典的 `Formula-Aware BM25` 将 `Recall@5` 提升至 **`93.33%`**、`MRR@10` 提升至 **`0.8556`**，`Hybrid RRF` 兼顾概念语义召回与公式精准匹配。系统现已部署为公开可访问的 Streamlit Cloud 在线 Web 应用（体验地址：https://ponderous123811-stat432-985-ml-agent-app-96ruur.streamlit.app/ ）。

---

## 一、研究背景与系统总体架构

### 1.1 问题痛点分析
1. **结构化择校复杂度高**：同一高校不同院系差异显著（例如复旦大学 4 个院系均考数三但复试权重与分数线不同；中国人民大学统计学院与统计与大数据研究院同卷不同线；山东大学初试考 396 经济类联考）。
2. **复试淘汰风险难以仅凭复试线判断**：过初试复试线不代表拟录取（如重庆大学 2026 年复试录取率仅 `60.7%`，而部分院系一志愿进复试全录）。仅依赖分数线做阈值判断缺乏概率 calibrated 解释。
3. **专业课真题富含数学公式符号**：普通中文分词器会将 `\theta`、`\chi^2`、`\bar{X}^2`、`U(\theta, 2\theta)` 切碎或剥离反斜杠，导致真题检索召回下降。

### 1.2 系统架构设计
系统分为四层（见代码目录 [ml_agent](file:///e:/小红书小工具开发/ml_agent)）：
- **数据层**（`src/build_dataset.py`）：无损抽取 `43` 个 985 方向结构化档案、`1,509` 条候选人名单记录与 `434` 条混合知识块（`1` 条历年国家线 + `43` 条院校档案 + `41` 条命题风格与备考策略 + `349` 道 2026 LaTeX 真题分块）。
- **机器学习模型层**（`src/ml_models.py`）：包含**监督意图分类路由器**、**跨校泛化拟录取概率预测器**、**无监督院校画像聚类器**。
- **工具与混合检索层**（`src/hybrid_rag.py`、`src/tools.py`）：封装 `query_school_info`、`compare_schools`、`predict_admission_prob`、`recommend_similar_schools` 与 `search_exams_and_strategies` 五个工具。
- **Agent 编排与交互前端层**（`src/agent.py`、`app.py`、`app_pages/`）：先由本地 ML 路由器输出意图置信度，再驱动 DeepSeek Tool-Calling 多轮推理或离线确定性管道，并通过 Streamlit 多页面系统可视化展示思考链路、ECharts 图表与实验评测结果。

---

## 二、数据工程与防信息泄露（Leakage-Free）审计

### 2.1 选择偏差控制（Selection Bias Control）
在全量 `1,509` 条考生名单中（另有 `2` 条 `waitlist` 递补记录已显式过滤），对各院校正负标签分布进行审计发现：
- **30 所竞争性复试院校**（共 `1,345` 条样本，正例 `admitted` 占比 **`79.26%`**）：同时公开了进入复试但最终被淘汰（`not_admitted`）的考生样本，能真实刻画复试淘汰边界。
- **13 个非对照方向**（164 条样本）：包含仅公布最终“拟录取名单”的院校（如西交数统、川大数学、西工大）或全员录取名单以及无名单方向（国防科大）。若直接纳入训练，模型会把所有低分或特定学校特征错误映射为 `100%` 录取。

因此，**拟录取概率预测模型严格在 30 所竞争性复试队列（$N=1,345$）上训练与验证**，并在推理期对仅公开拟录取名单的院校附加提示标注。

### 2.2 复试前可观测特征工程
严格禁用复试结束后的事后统计量（如 `admittedMinTotal`、`admittedMedianTotal`），仅利用复试开始前已知的初试分数分布与招生规则构建 14 维特征向量 $\mathbf{x} \in \mathbb{R}^{14}$：

| 特征类别 | 特征名 | 定义与物理意义 |
| :--- | :--- | :--- |
| 分数边界差值 | `delta_from_reexam_line`, `delta_from_median`, `delta_from_avg`, `delta_from_max` | 考生初试总分与该校复试线、中位分、均分及最高分之差 |
| 相对分位位置 | `norm_position_in_cohort`, `cohort_percentile_rank` | 总分在 $[S_{\min}, S_{\max}]$ 区间归一化位置及初试队列分位百分比 |
| 院校竞争结构 | `reexam_ratio_num`, `prelim_weight_num`, `cohort_count` | 复试差额比例、初试成绩折算权重与进复试人数规模 |
| 考试科目属性 | `is_math3`, `is_eng1` | 数三 / 396、英语一 / 英语二二值标识 |
| 单科偏差 | `has_subscores`, `math_diff_from_avg`, `stat432_diff_from_avg` | 数学及 432 专业课超出院校均分之差（无明细时缺失指示符置 0） |

---

## 三、核心算法模型设计与数学建模

### 3.1 监督多分类：Query 意图路由（Calibrated LinearSVC）
为将用户自然语言精准路由到对应工具组，构建包含四类意图（信息查询 `fact_lookup`、择校推荐/概率预测 `school_recommend_predict`、26真题检索 `exam_search`、风格与备考策略 `prep_strategy`）共 220 条多样化评测语料。

特征工程采用 `FeatureUnion` 联合两路 TF-IDF 表示：
1. **数学词元与汉字短语路**：通过正则 `(?:\\[a-zA-Z]+|[A-Za-z0-9_]+|[\u4e00-\u9fff]{1,2})` 保留完整 LaTeX 命令与英文字母缩写，并提取 1–2 元序列；
2. **字符级子串路**：`char_wb` $(2,4)$-gram 增强对口语缩写（如“复旦大数据”“432 概率”“稳不稳”）的鲁棒性。

基分类器采用线性支持向量机（`LinearSVC`），优化带 $L_2$ 正则的平方合页损失，并通过 3 折内部 **Platt Scaling（Sigmoid 概率校准）** 输出置信概率分布 $P(y=c \mid q)$，用于触发后端工具策略与前端透明展示。

### 3.2 监督二分类：拟录取概率预测与跨校泛化校准
比较三类代表性表格分类器：
- **正则化逻辑回归**（`StandardScaler + LogisticRegression`）：$\hat{p}(y=1|\mathbf{x}) = \sigma(\mathbf{w}^\top \mathbf{x} + b)$，具备天然对数几率校准特性；
- **概率校准随机森林**（`CalibratedClassifierCV(RandomForestClassifier, method='isotonic')`）：260 棵最大深度 6 的决策树配合保序回归校准；
- **直方图梯度提升树**（`HistGradientBoostingClassifier`）：基于直方图分箱与二阶梯度残差拟合非线性交互边界。

评估体系同时设计 **5-Fold StratifiedKFold** 与更严苛的 **5-Fold GroupKFold（以 `school_id` 分组）**，以验证模型迁移至“训练集从未见过的新高校”时的概率预测可靠性（使用 `ROC-AUC`、`PR-AUC` 与 `Brier Score` $=\frac{1}{N}\sum_{i=1}^N (\hat{p}_i - y_i)^2$ 联合评价）。

### 3.3 无监督学习：985 院校画像聚类（K-Means + PCA）
针对 42 个拥有 2026 年招生统计的 985 方向，融合标准化的 7 维录取结构特征（复试线、拟录取最低分、均分、复试录取率、真题难度分、降权后的初试权重及截尾复试比）与 `styleSummary` 字符 TF-IDF 的 3 维 `TruncatedSVD` 文本潜向量（权重 `0.20`）。在 $K \in [2, 7]$ 范围内扫描轮廓系数（Silhouette Score）并施加最小簇规模 $\ge 4$ 约束防止孤立点畸变，最终选定 $K=3$ 并通过 PCA 投影实现可交互平替推荐。

### 3.4 公式感知 Hybrid RAG（Formula-Aware BM25 + Dense LSA + RRF）
针对 434 条知识分块设计专用分词器 `formula_aware_tokenize`：
1. 利用正则 `\\[a-zA-Z]+|[A-Za-z]+(?:_[A-Za-z0-9\{\}]+)?(?:\^[A-Za-z0-9\{\}]+)?|\d+(?:\.\d+)?` 抽取完整数学与 LaTeX 符号词元；
2. 注入 60 余个统计学考研专业词（如“极大似然估计”“充分统计量”“宽平稳”“茆诗松”）后执行 `jieba.lcut_for_search`；
3. 补充中文相邻二字切片（Bigrams）提升未登录院系简称抗噪能力。

检索阶段并行计算 `BM25Okapi` 稀疏得分与 `192` 维 L2 归一化 `TruncatedSVD (LSA)` 稠密余弦相似度，并通过加权倒数排名融合（Reciprocal Rank Fusion）：
$$\text{Score}_{\text{RRF}}(d \mid q) = \sum_{m \in \{\text{BM25}, \text{LSA}, \text{TFIDF}\}} \frac{w_m}{k + \text{rank}_m(d)}, \quad k=15$$

---

## 四、完整实验结果与消融分析

### 4.1 实验一：Query 意图分类对比结果

| 模型方案 | Accuracy | Macro-F1 | Weighted-F1 | 相对规则基线提升（Macro-F1） |
| :--- | :---: | :---: | :---: | :---: |
| Rule-Based Heuristic（启发式规则） | 0.6864 | 0.6639 | 0.6639 | — |
| TF-IDF + MultinomialNB | 0.7455 | 0.7423 | 0.7423 | +0.0784 |
| TF-IDF + LogisticRegression | 0.7773 | 0.7750 | 0.7750 | +0.1111 |
| **TF-IDF + Calibrated LinearSVC** | **0.7818** | **0.7798** | **0.7798** | **+0.1159** |

从混淆矩阵（图 1）可见，「26真题检索」召回高达 `54/55`，「风格与备考策略」达到 `45/55`；误分主要集中于 `fact_lookup` 与 `school_recommend_predict` 之间的边界句（如“哪所学校分数最低”兼有事实查询与选校属性），在实际 Agent 中通过将意图置信度注入 DeepSeek Function-Calling 上下文实现多工具自适应补全。

![图1 意图分类对比与混淆矩阵](outputs/figures/fig1_intent_confusion_matrix.png)

---

### 4.2 实验二：拟录取概率预测（StratifiedKFold vs GroupKFold 跨校验证）

| 验证策略 | 模型 | ROC-AUC | PR-AUC | Accuracy | F1 | Brier Score ($\downarrow$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| StratifiedKFold | LogisticRegression | **0.8678** | **0.9624** | 0.8357 | 0.9001 | 0.1143 |
| StratifiedKFold | RandomForest (Calibrated) | 0.8632 | 0.9587 | 0.8112 | 0.8918 | 0.1183 |
| StratifiedKFold | HistGradientBoosting | 0.8650 | 0.9575 | **0.8401** | **0.9018** | **0.1129** |
| **GroupKFold (跨校)** | **LogisticRegression** | **0.8543** | **0.9587** | **0.8171** | **0.8886** | **0.1227** |
| GroupKFold (跨校) | RandomForest (Calibrated) | 0.8222 | 0.9435 | 0.7888 | 0.8800 | 0.1301 |
| GroupKFold (跨校) | HistGradientBoosting | 0.8262 | 0.9455 | 0.8082 | 0.8827 | 0.1299 |

**实验洞见与误差分析**：
1. **模型选择依据**：在允许同校混分的 `StratifiedKFold` 中，`HistGradientBoosting` 准确率与 Brier 略胜；但在严格跨校的 `GroupKFold` 中，树模型 ROC-AUC 下滑近 `0.04`，而 **`LogisticRegression` 仅微降 `0.0135` 并稳居跨校 AUC（`0.8543`）与校准精度（`Brier=0.1227`）第一**。说明领域相对位置特征已线性化关键决策超平面，过度复杂的树分裂反而容易记忆特定院校复试人数的局部台阶噪声。
2. **排列特征重要性**：图 3 表明，考生总分相对该校复试中位分的差距（`delta_from_median`）贡献最高（AUC 下降 `0.1137`），其次为队列分位与区间归一化位置。

![图2 GroupKFold ROC 与校准曲线](outputs/figures/fig2_admission_roc_calibration.png)
![图3 排列特征重要性分析](outputs/figures/fig3_admission_feature_importance.png)

---

### 4.3 实验三：985 院校无监督聚类结果

$K=3$ 聚类在 PCA 二维平面上累计解释 `70.48%` 总方差（PC1=`50.31%`，PC2=`20.17%`）：
- **Cluster 0（稳健高性价比上岸档，11 个方向）**：均拟录取最低分 `354.2`，均录取率 `88.2%`（代表：东北大学、山东大学部分院系、人大统计与大数据研究院、武汉大学等）。
- **Cluster 1（热门 985 中坚主力档，21 个方向）**：均拟录取最低分 `386.2`，均录取率 `89.3%`（代表：复旦大学四院系、上海交通大学、华东师范大学、厦门大学、中南大学、四川大学数学学院等）。
- **Cluster 2（顶尖高门槛/强筛选竞争档，10 个方向）**：均拟录取最低分 `392.1`，均复试录取率仅 `67.0%`，真题平均难度 `88.9`（代表：清华大学、中国人民大学统计学院、南京大学、中国科学技术大学、中山大学数学学院、重庆大学等）。

![图4 K-Means 轮廓系数与 PCA 散点分布](outputs/figures/fig4_school_clusters.png)

---

### 4.4 实验四：Formula-Aware Hybrid RAG 消融实验（$N=60$ 基准）

| 检索方案 | Recall@1 | Recall@3 | Recall@5 | MRR@10 | nDCG@5 | 风格策略类 Recall@5 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Dense Semantic (LSA 192d) | 0.5500 | 0.6667 | 0.7167 | 0.6263 | 0.6357 | 0.5000 |
| Naive BM25 (无公式优化) | 0.7333 | 0.9000 | 0.9000 | 0.8157 | 0.8341 | 0.8333 |
| **Formula-Aware BM25** | **0.7833** | **0.9333** | **0.9333** | **0.8556** | **0.8758** | **1.0000** |
| **Formula-Aware Hybrid RRF** | 0.7167 | 0.9167 | **0.9333** | 0.8153 | 0.8457 | **1.0000** |

**消融分析**：
- 引入数学符号词元与领域专业词典后，相较传统 Naive BM25，`Formula-Aware BM25` 在 **Recall@1 上净提升 `+5.0%`**，在 **MRR@10 上净提升 `+3.99%`**，在「风格策略」类长文本检索中达到 **`100%` Recall@5**；
- `Hybrid RRF` 保持了相同的 **`93.33%` Recall@5** 上限，为近义改写问句提供了稠密语义补充。

![图5 RAG 检索消融柱状图](outputs/figures/fig5_rag_ablation.png)

---

## 五、局限性与未来改进方向

1. **复试面试特征缺失**：由于公开名单通常仅提供初试各科分数（极少高校如华东师大、川大、重大额外公布复试成绩），初试同分段的复试逆袭（如科研经历、英语口语表现）属于未观测隐变量，解释了为何跨校 AUC 上限稳定在 `0.85`–`0.87` 区间而非 `0.98+`。
2. **稠密检索升级空间**：受课程离线可复现约束，当前稠密路采用轻量级 192 维 LSA；后续若引入开源中文嵌入模型（如 `BGE-M3`）配合公式交叉编码器重排（Cross-Encoder Rerank），有望进一步拉高 `Recall@1` 与 `MRR`。
3. **动态多届校准**：目前仅以 2026 年候选人分布为主体训练集，后续可接入 2023–2025 年历年考生样本，引入年份难度偏移因子缓解“大小年”波动。

---

## 六、工程验证与复现指南

- **自动化测试通过**：[test_app_and_pipeline.py](file:///e:/小红书小工具开发/ml_agent/tests/test_app_and_pipeline.py) 覆盖工具层防幻觉边界、离线 Agent 调度及 Streamlit 全部 3 个子页面（`AppTest` + 实机浏览器渲染测试均零异常）。
- **一键复现实验**：
```powershell
pip install -r ml_agent/requirements.txt
$env:PYTHONPATH="ml_agent"
python ml_agent/src/ml_models.py
python ml_agent/scripts/run_experiments.py
streamlit run ml_agent/app.py
```
