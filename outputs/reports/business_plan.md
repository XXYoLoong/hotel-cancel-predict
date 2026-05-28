# 酒店订单取消风险智能预测平台 — 商业计划书

**项目名称**：HotelCancel AI  
**文档版本**：V2.0（程序自动生成）  
**编制日期**：2026年05月  
**说明**：指标来自 `model_metrics.json`，图表来自 `outputs/figures/`，测试集路径见 3.8 节。

---

## 执行摘要（Executive Summary）

**HotelCancel AI** 面向酒店订单取消风险预测，基于 Kaggle 公开数据集 **Hotel Booking Demand** 完成端到端技术验证。数据经清洗与特征工程后，按 **7:3 分层抽样** 划分为训练集与**独立测试集**；测试集共 **35,763** 条，落盘于 `data/processed/test.csv`（详见第三章 3.8 节）。

主模型 **LightGBMClassifier** 在测试集上：ROC-AUC **0.9523**、F1 **0.8358**、Recall **0.8754**，显著优于 LogisticRegression 基准（AUC 0.9016）。系统支持一键运行、十图自动生成、单条订单风险评分与 Word 报告导出。

**商业要点**：将取消损失转化为可量化概率，支撑挽留、超售、排班与渠道管理；保守情景下中型酒店月增收可达十万元级。


---

## 一、问题背景

酒店订单取消导致空房、RevPAR 下滑与人力浪费。在线预订普及后，「先订后住、临期取消」成为收益管理核心难题。本项目将「是否取消」建模为二分类问题，输出**取消概率**与**风险等级**，支撑数据驱动运营。

---

## 二、痛点分析

| 痛点 | 后果 | 数据侧证据 |
|------|------|-----------|
| 取消不可预见 | 临期空房 | 取消率约 37%（图 01） |
| 超售粗放 | 投诉或空置 | 需订单级概率（图 07–09） |
| 渠道差异大 | 资源错配 | 渠道取消率差异（图 05） |
| 政策僵化 | 误伤/漏管 | 押金类型差异（图 06） |

---

## 三、数据集准备与训练/测试划分

### 3.1 数据来源

| 资源 | 链接 |
|------|------|
| Kaggle 数据集 | https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand |
| 原始论文 | https://www.sciencedirect.com/science/article/pii/S2352340918315191 |
| 本地原始文件 | `data/raw/hotel_bookings.csv` |

### 3.2 数据规模

- 原始样本：约 119,390 行 × 32 列  
- 清洗后：删除入住人数为 0 等异常记录，保留有效预订  
- 目标字段：`is_canceled`（0=未取消，1=已取消）

### 3.3 清洗与特征工程要点

- 删除泄露字段：`reservation_status`、`reservation_status_date`  
- 删除 PII：name、email、credit_card 等  
- 工程特征：total_stays、total_guests、booking_behavior_score 等 10+ 项  

### 3.8 训练集与测试集：文件位置、划分方法与用途

本项目所有模型指标均在**独立测试集**上计算，训练集仅用于拟合。

| 项目 | 训练集 | 测试集 |
|------|--------|--------|
| 磁盘路径 | data/processed/train.csv | data/processed/test.csv |
| 样本量 | 83,447 条 | 35,763 条 |
| 特征列数 | 39 列（含目标列） | 39 列 |
| 已取消样本 | 30,939 条 | 13,260 条 |
| 取消率 | 37.08% | 37.08% |
| 用途 | 模型训练、特征编码拟合 | 最终评估、混淆矩阵与 ROC/PR 图 |

**划分代码**（src/preprocess.py，random_state=42，可复现）：

```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y,
)
train_df.to_csv("data/processed/train.csv", index=False)
test_df.to_csv("data/processed/test.csv", index=False)
```

**加载测试集示例**：

```python
import pandas as pd
test_df = pd.read_csv("data/processed/test.csv")
print(test_df.shape)  # (35763, 列数)
print(test_df["is_canceled"].mean())  # 约 0.3708
```

**指标来源**：主模型测试集 AUC 0.9523、F1 0.8358，见 outputs/reports/model_metrics.json。


### 3.9 数据质量报告

自动生成：`outputs/reports/missing_value_report.csv`、`data_profile_report.csv`。


---

## 四、模型训练与测试集验证

### 4.1 模型选型

| 模型 | 角色 | 文档 |
|------|------|------|
| LightGBM | 主模型 | https://lightgbm.readthedocs.io/ |
| Logistic Regression | 基准 | https://scikit-learn.org/stable/ |

### 4.2 训练与评估范围说明

- **训练集**：仅用于 `fit()` 与预处理器 `fit`，路径见 3.8 节  
- **测试集**：**35,763** 条，**从未参与训练**，所有下表指标与图 07–10 均在此集上计算  

### 4.3 测试集性能（真实运行结果）

| 指标 | 基准 LogisticRegression | 主模型 LightGBMClassifier |
|------|---------------------------|---------------------------|
| Accuracy | 0.8139 | **0.8725** |
| Precision | 0.7292 | **0.7997** |
| Recall | 0.7921 | **0.8754** |
| F1 | 0.7594 | **0.8358** |
| ROC-AUC | 0.9016 | **0.9523** |

> 数据来源：`outputs/reports/model_metrics.json`；分类报告：`classification_report.txt`。

### 4.4 单条预测与风险分层

概率区间：0–0.30 低风险；0.30–0.70 中风险；0.70–1.00 高风险。实现见 `src/predict.py`。


---

## 七、可视化深度解读（十图逐张分析）

本章说明 outputs/figures 目录下 10 张自动生成的图表。每张图按「业务含义 → 源码位置 → 完整绘图代码 → 图表 → 数据解读」展开。图 01–06 为探索性分析（全量清洗数据）；图 07–10 为测试集上的模型评估图。

图表文件目录：E:/OneDrive/Desktop/课堂作业·总/zyf/酒店订单退订预测模型/outputs/figures（导出 Word 时已嵌入 PNG）。

### 7.1 图01 — 订单取消标签分布

**图表类型**：探索性分析（全量清洗数据）
**业务含义**：订单取消标签分布，用于识别取消风险或验证模型效果。
**源码位置**：src/evaluate.py 中的 plot_eda_figures 函数（约第 83-94 行）

**绘图代码（项目真实源码摘要）**：

```python
fig, ax = plt.subplots(figsize=(8, 5))
counts = df[TARGET].value_counts().sort_index()
labels = ["未取消 (0)", "已取消 (1)"]
ax.bar(labels, counts.values, color=["#4CAF50", "#F44336"])
ax.set_title("订单取消标签分布")
ax.set_ylabel("订单数量")
plt.savefig(FIGURES_DIR / "01_label_distribution.png", dpi=FIGURE_DPI)
```

![图01 订单取消标签分布](../figures/01_label_distribution.png)

图01 订单取消标签分布

**数据与业务解读**：

全量清洗后样本共 119,210 条，其中已取消 44,199 条（37.08%），未取消 75,011 条。类别中度不平衡，建模时需关注 Recall、F1 与 AUC。

---

### 7.2 图02 — 不同酒店类型取消率

**图表类型**：探索性分析（全量清洗数据）
**业务含义**：不同酒店类型取消率，用于识别取消风险或验证模型效果。
**源码位置**：src/evaluate.py 中的 plot_eda_figures 函数（约第 96-107 行）

**绘图代码（项目真实源码摘要）**：

```python
cancel_rate = df.groupby("hotel")[TARGET].mean().reset_index()
cancel_rate.columns = ["hotel", "cancel_rate"]
fig, ax = plt.subplots(figsize=(8, 5))
sns.barplot(data=cancel_rate, x="hotel", y="cancel_rate", hue="hotel", ax=ax, palette="Set2", legend=False)
ax.set_title("不同酒店类型取消率")
plt.savefig(FIGURES_DIR / "02_hotel_type_cancel_rate.png", dpi=FIGURE_DPI)
```

![图02 不同酒店类型取消率](../figures/02_hotel_type_cancel_rate.png)

图02 不同酒店类型取消率

**数据与业务解读**：

- City Hotel：取消率 41.79%

- Resort Hotel：取消率 27.77%

度假酒店行程弹性更大，取消率通常高于城市商务酒店。

---

### 7.3 图03 — 提前预订天数分布

**图表类型**：探索性分析（全量清洗数据）
**业务含义**：提前预订天数分布，用于识别取消风险或验证模型效果。
**源码位置**：src/evaluate.py 中的 plot_eda_figures 函数（约第 109-121 行）

**绘图代码（项目真实源码摘要）**：

```python
fig, ax = plt.subplots(figsize=(10, 5))
for label, name, color in [(0, "未取消", "#4CAF50"), (1, "已取消", "#F44336")]:
    subset = df[df[TARGET] == label]["lead_time"]
    ax.hist(subset, bins=50, alpha=0.6, label=name, color=color, density=True)
ax.set_title("提前预订天数 (lead_time) 分布")
ax.legend()
plt.savefig(FIGURES_DIR / "03_lead_time_distribution.png", dpi=FIGURE_DPI)
```

![图03 提前预订天数分布](../figures/03_lead_time_distribution.png)

图03 提前预订天数分布

**数据与业务解读**：

未取消订单 lead_time 中位数 45 天，已取消订单 113 天；取消样本在极早预订长尾更突出。

---

### 7.4 图04 — 入住月份取消率

**图表类型**：探索性分析（全量清洗数据）
**业务含义**：入住月份取消率，用于识别取消风险或验证模型效果。
**源码位置**：src/evaluate.py 中的 plot_eda_figures 函数（约第 123-133 行）

**绘图代码（项目真实源码摘要）**：

```python
month_rate = df.groupby("arrival_month_num")[TARGET].mean().reset_index()
fig, ax = plt.subplots(figsize=(10, 5))
sns.barplot(data=month_rate, x="arrival_month_num", y=TARGET, hue="arrival_month_num", ax=ax, palette="Blues_d", legend=False)
ax.set_title("不同入住月份取消率")
plt.savefig(FIGURES_DIR / "04_month_cancel_rate.png", dpi=FIGURE_DPI)
```

![图04 入住月份取消率](../figures/04_month_cancel_rate.png)

图04 入住月份取消率

**数据与业务解读**：

取消率最高月份：6 月（41.49%）；最低：1 月（30.50%）。

---

### 7.5 图05 — 市场渠道取消率

**图表类型**：探索性分析（全量清洗数据）
**业务含义**：市场渠道取消率，用于识别取消风险或验证模型效果。
**源码位置**：src/evaluate.py 中的 plot_eda_figures 函数（约第 135-150 行）

**绘图代码（项目真实源码摘要）**：

```python
seg_rate = (
    df.groupby("market_segment")[TARGET]
    .mean()
    .sort_values(ascending=False)
    .reset_index()
)
fig, ax = plt.subplots(figsize=(10, 6))
sns.barplot(data=seg_rate, x="market_segment", y=TARGET, hue="market_segment", ax=ax, palette="muted", legend=False)
ax.set_title("不同市场渠道 (market_segment) 取消率")
plt.savefig(FIGURES_DIR / "05_market_segment_cancel_rate.png", dpi=FIGURE_DPI)
```

![图05 市场渠道取消率](../figures/05_market_segment_cancel_rate.png)

图05 市场渠道取消率

**数据与业务解读**：

- Undefined：100.00%

- Groups：61.11%

- Online TA：36.76%

团体/在线代理等渠道波动大，适合渠道考核与佣金谈判。

---

### 7.6 图06 — 押金类型取消率

**图表类型**：探索性分析（全量清洗数据）
**业务含义**：押金类型取消率，用于识别取消风险或验证模型效果。
**源码位置**：src/evaluate.py 中的 plot_eda_figures 函数（约第 152-161 行）

**绘图代码（项目真实源码摘要）**：

```python
dep_rate = df.groupby("deposit_type")[TARGET].mean().reset_index()
fig, ax = plt.subplots(figsize=(8, 5))
sns.barplot(data=dep_rate, x="deposit_type", y=TARGET, hue="deposit_type", ax=ax, palette="Oranges", legend=False)
ax.set_title("不同押金类型 (deposit_type) 取消率")
plt.savefig(FIGURES_DIR / "06_deposit_type_cancel_rate.png", dpi=FIGURE_DPI)
```

![图06 押金类型取消率](../figures/06_deposit_type_cancel_rate.png)

图06 押金类型取消率

**数据与业务解读**：

- Non Refund：99.36%

- No Deposit：28.40%

- Refundable：22.22%

押金政策与取消风险强相关，可指导退改与促销设计。

---

### 7.7 图07 — 混淆矩阵（测试集）

**图表类型**：测试集评估
**业务含义**：混淆矩阵（测试集），用于识别取消风险或验证模型效果。
**源码位置**：src/evaluate.py 中的 plot_eval_figures 函数（约第 174-187 行）

**绘图代码（项目真实源码摘要）**：

```python
cm = confusion_matrix(y_test, y_pred)
fig, ax = plt.subplots(figsize=(7, 6))
sns.heatmap(
    cm, annot=True, fmt="d", cmap="Blues", ax=ax,
    xticklabels=["预测未取消", "预测已取消"],
    yticklabels=["实际未取消", "实际已取消"],
)
ax.set_title("混淆矩阵")
plt.savefig(FIGURES_DIR / "07_confusion_matrix.png", dpi=FIGURE_DPI)
```

![图07 混淆矩阵（测试集）](../figures/07_confusion_matrix.png)

图07 混淆矩阵（测试集）

**数据与业务解读**：

评估数据：独立测试集 35,763 条（文件 data/processed/test.csv），与训练集完全隔离。

在独立测试集上绘制。对角线数值越大越好；FN 为漏判取消，FP 为误报取消。测试集 Accuracy 0.8725，需结合业务成本选择阈值。

---

### 7.8 图08 — ROC 曲线（测试集）

**图表类型**：测试集评估
**业务含义**：ROC 曲线（测试集），用于识别取消风险或验证模型效果。
**源码位置**：src/evaluate.py 中的 plot_eval_figures 函数（约第 189-201 行）

**绘图代码（项目真实源码摘要）**：

```python
fpr, tpr, _ = roc_curve(y_test, y_prob)
auc_val = roc_auc_score(y_test, y_prob)
fig, ax = plt.subplots(figsize=(7, 6))
ax.plot(fpr, tpr, label=f"ROC (AUC={auc_val:.4f})")
ax.plot([0, 1], [0, 1], "k--", label="随机猜测")
ax.set_title("ROC 曲线")
plt.savefig(FIGURES_DIR / "08_roc_curve.png", dpi=FIGURE_DPI)
```

![图08 ROC 曲线（测试集）](../figures/08_roc_curve.png)

图08 ROC 曲线（测试集）

**数据与业务解读**：

评估数据：独立测试集 35,763 条（文件 data/processed/test.csv），与训练集完全隔离。

ROC-AUC 0.9523，曲线明显优于随机线，适合作为回访名单排序依据。

---

### 7.9 图09 — Precision-Recall 曲线（测试集）

**图表类型**：测试集评估
**业务含义**：Precision-Recall 曲线（测试集），用于识别取消风险或验证模型效果。
**源码位置**：src/evaluate.py 中的 plot_eval_figures 函数（约第 203-212 行）

**绘图代码（项目真实源码摘要）**：

```python
precision, recall, _ = precision_recall_curve(y_test, y_prob)
fig, ax = plt.subplots(figsize=(7, 6))
ax.plot(recall, precision)
ax.set_title("Precision-Recall 曲线")
plt.savefig(FIGURES_DIR / "09_precision_recall_curve.png", dpi=FIGURE_DPI)
```

![图09 Precision-Recall 曲线（测试集）](../figures/09_precision_recall_curve.png)

图09 Precision-Recall 曲线（测试集）

**数据与业务解读**：

评估数据：独立测试集 35,763 条（文件 data/processed/test.csv），与训练集完全隔离。

不平衡场景下 PR 曲线更关键；当前 Precision 0.7997、Recall 0.8754，可据挽留成本调整阈值。

---

### 7.10 图10 — Top20 特征重要性

**图表类型**：测试集评估
**业务含义**：Top20 特征重要性，用于识别取消风险或验证模型效果。
**源码位置**：src/evaluate.py 中的 plot_eval_figures 函数（约第 214-228 行）

**绘图代码（项目真实源码摘要）**：

```python
importances = _get_feature_importance(model, feature_names)
names, vals = importances
fig, ax = plt.subplots(figsize=(10, 8))
y_pos = np.arange(len(names))
ax.barh(y_pos, vals, color="#2196F3")
ax.set_yticklabels(names, fontsize=8)
ax.set_title("Top 20 特征重要性")
plt.savefig(FIGURES_DIR / "10_feature_importance.png", dpi=FIGURE_DPI)
```

![图10 Top20 特征重要性](../figures/10_feature_importance.png)

图10 Top20 特征重要性

**数据与业务解读**：

评估数据：独立测试集 35,763 条（文件 data/processed/test.csv），与训练集完全隔离。

展示 LightGBM 分裂增益最高的 20 个特征，通常 lead_time、deposit_type、market_segment 等排名靠前，与 EDA 结论一致。

---


---

## 五、总体方案与场景应用

### 5.1 系统架构

数据层（预订/标签）→ 特征层（工程特征+编码）→ 模型层（LightGBM 评分）→ 决策层（风险等级/挽留/超售）→ 应用层（PMS/CRM）。

### 5.2 典型场景

1. **客户挽留**：对高风险订单 T-3 天短信/电话确认  
2. **合理超售**：按取消概率加总动态设定超售间数  
3. **渠道管理**：按 market_segment 取消率优化佣金与库存  
4. **排班与采购**：按预计入住率安排人力与物资  

---

## 六、竞争优势与创新点

- **可复现**：`random_state=42`，一键 `run_all.py`  
- **合规**：无 PII、无标签泄露  
- **可解释**：十图 + 特征重要性 + 本章逐图代码解读  
- **可降级**：LightGBM → XGBoost → RandomForest  

---

## 八、效果测算与盈利模式

以月均 5000 单、ADR 500 元、取消率 37% 估算，月潜在损失约 138 万元；若预测+挽留挽回 10%，月增收约 **13.9 万元**。盈利模式：SaaS 订阅、项目制交付、效果分成。

---

## 九、风险及对策

| 风险 | 对策 |
|------|------|
| 数据漂移 | PSI 监控、定期重训 |
| 误报打扰客户 | 阈值可调、仅 Top 风险回访 |
| 合规 | 最小必要特征、审计日志 |

---

## 十、实施路线图（摘要）

| 阶段 | 时间 | 目标 |
|------|------|------|
| POC | 0–3 月 | 3 家试点酒店 |
| MVP | 3–12 月 | API 接入 PMS |
| 规模化 | 12–36 月 | 300 家酒店 |

---

## 十一、结论

本项目以公开数据完成可验证的取消预测 POC，测试集指标与图表均可复现。建议下一步：试点酒店历史数据回测 → API 集成 → 运营 A/B 验证 ROI。

---

## 十二、附录

| 文件 | 说明 |
|------|------|
| `data/processed/test.csv` | **独立测试集** |
| `outputs/reports/model_metrics.json` | 指标 |
| `outputs/figures/*.png` | 十张图表 |
| `outputs/reports/business_plan.docx` | 本计划书 Word 版（含嵌入图片） |
| `outputs/logs/running_log.txt` | 运行日志 |

**复现命令**：`python run_all.py` 或双击 `启动项目.bat`。

