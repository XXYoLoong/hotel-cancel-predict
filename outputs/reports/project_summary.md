# 酒店订单取消风险预测 — 项目总结报告



## 1. 项目背景



酒店订单取消会造成房源空置、收益损失和人员调度浪费。通过机器学习对预订订单进行取消风险预测，

酒店可提前采取客户挽留、合理超售、排班优化等措施，降低经营损失。



## 2. 数据说明



本项目使用 Kaggle 公开数据集 [Hotel Booking Demand](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand)，

原始数据包含城市酒店（City Hotel）与度假酒店（Resort Hotel）两类，

时间范围为 2015 年 7 月至 2017 年 8 月，合计约 119,390 条记录。



- 数据文件：`E:\OneDrive\Desktop\课堂作业·总\zyf\酒店订单退订预测模型\data\raw\hotel_bookings.csv`

- 目标字段：`is_canceled`（0=未取消，1=已取消）



## 3. 数据处理



- **异常值**：删除入住总人数为 0 的样本（adults + children + babies == 0）

- **缺失值**：children 填 0；country 填 Unknown；agent 填 0；删除 company 列

- **数据泄露**：删除 reservation_status、reservation_status_date

- **隐私字段**：若存在 name、email、phone_number、credit_card 等列则删除



## 4. 特征工程



构造了以下工程特征：



| 特征 | 含义 |

|------|------|

| total_stays | 总入住晚数 |

| total_guests | 总入住人数 |

| has_children | 是否携带儿童/婴儿 |

| has_previous_cancellation | 是否有历史取消 |

| has_special_request | 是否有特殊需求 |

| room_changed | 预订房型与实际房型是否不同 |

| is_family | 是否家庭型订单 |

| arrival_month_num | 入住月份数值 |

| is_peak_season | 是否旺季（7-8月） |

| booking_behavior_score | 历史取消倾向分数 |



## 5. 模型训练与测试集



- **基准模型**：LogisticRegression（含 StandardScaler）

- **主模型**：LightGBMClassifier（类型：lightgbm）



- 划分方式：`train_test_split(test_size=0.3, stratify=y, random_state=42)`



### 5.1 训练集与测试集：文件位置、划分方法与用途

本项目所有模型指标（Accuracy、F1、AUC 等）均在**独立测试集**上计算，训练集仅用于拟合参数，严禁混用。

| 项目 | 训练集 | 测试集 |
|------|--------|--------|
| **磁盘路径** | `data/processed/train.csv` | `data/processed/test.csv` |
| **样本量** | **83,447** 条 | **35,763** 条 |
| **特征列数** | 39 列（含目标列） | 39 列 |
| **已取消样本** | 30,939 条 | 13,260 条 |
| **取消率** | 37.08% | 37.08% |
| **用途** | 模型训练、特征编码拟合 | 最终评估、混淆矩阵/ROC/PR 图 |

**划分代码**（`src/preprocess.py`，与课堂作业一致、可复现）：

```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.3,           # 70% 训练 / 30% 测试
    random_state=42,
    stratify=y,              # 分层抽样，保持取消率一致
)
train_df.to_csv("train.csv", index=False)
test_df.to_csv("test.csv", index=False)
```

**如何在 Python 中加载测试集**：

```python
import pandas as pd
test_df = pd.read_csv("data/processed/test.csv")
print(test_df.shape)          # (35763, …)
print(test_df["is_canceled"].mean())  # 约 0.3708
```

**与商业指标的关系**：下文第四、七章所有「测试集性能」图表与表格，均来自上述 `35,763` 条样本；主模型 LightGBM 测试集 AUC **0.9523**、F1 **0.8358**（来源：`outputs/reports/model_metrics.json`）。




### 5.2 测试集性能（均在独立测试集上评估）



#### 基准模型（LogisticRegression）



| 指标 | 数值 |

|------|------|

| Accuracy | 0.8139 |

| Precision | 0.7292 |

| Recall | 0.7921 |

| F1 | 0.7594 |

| AUC | 0.9016 |



#### 主模型（LightGBMClassifier）



| 指标 | 数值 |

|------|------|

| Accuracy | 0.8725 |

| Precision | 0.7997 |

| Recall | 0.8754 |

| F1 | 0.8358 |

| AUC | 0.9523 |



主模型在 AUC 与 F1 上优于基准模型，

说明梯度提升树能更好捕捉非线性特征关系。



## 7. 可视化分析

以下 10 张图由 `src/evaluate.py` 在 `python run_all.py` 中自动生成。每张图包含：**业务含义 → 绘图代码 → 图片 → 数据解读**。图 07–10 的评估数据来自独立测试集 `test.csv`（N=35763）。

图表源目录：`E:\OneDrive\Desktop\课堂作业·总\zyf\酒店订单退订预测模型\outputs\figures`（导出 Word 时将嵌入对应 PNG）。

### 7.1 图01 — 订单取消标签分布

**图表类型**：探索性分析（全量清洗数据）  
**业务问题**：订单取消标签分布反映的风险维度，用于支撑取消预测与运营策略。  
**实现位置**：`src/evaluate.py → plot_eda_figures()`

**核心绘图代码**：

```python
counts = df[TARGET].value_counts().sort_index()
labels = ["未取消 (0)", "已取消 (1)"]
ax.bar(labels, counts.values, color=["#4CAF50", "#F44336"])
```

![图01 订单取消标签分布](../figures/01_label_distribution.png)

*图01 订单取消标签分布*

**数据与业务解读**：

全量清洗后样本共 **119,210** 条，其中已取消 **44,199** 条（**37.08%**），未取消 **75,011** 条。类别中度不平衡，建模时需关注 Recall/F1/AUC，不宜仅看 Accuracy。

---

### 7.2 图02 — 不同酒店类型取消率

**图表类型**：探索性分析（全量清洗数据）  
**业务问题**：不同酒店类型取消率反映的风险维度，用于支撑取消预测与运营策略。  
**实现位置**：`src/evaluate.py → plot_eda_figures()`

**核心绘图代码**：

```python
cancel_rate = df.groupby("hotel")[TARGET].mean().reset_index()
sns.barplot(data=cancel_rate, x="hotel", y="cancel_rate", ...)
```

![图02 不同酒店类型取消率](../figures/02_hotel_type_cancel_rate.png)

*图02 不同酒店类型取消率*

**数据与业务解读**：

- **City Hotel**：取消率 **41.79%**

- **Resort Hotel**：取消率 **27.77%**

度假酒店行程弹性更大，取消率通常高于城市商务酒店；产品运营应区分两类酒店的退改与押金策略。

---

### 7.3 图03 — 提前预订天数分布

**图表类型**：探索性分析（全量清洗数据）  
**业务问题**：提前预订天数分布反映的风险维度，用于支撑取消预测与运营策略。  
**实现位置**：`src/evaluate.py → plot_eda_figures()`

**核心绘图代码**：

```python
for label, name in [(0, "未取消"), (1, "已取消")]:
    subset = df[df[TARGET] == label]["lead_time"]
    ax.hist(subset, bins=50, alpha=0.6, label=name, density=True)
```

![图03 提前预订天数分布](../figures/03_lead_time_distribution.png)

*图03 提前预订天数分布*

**数据与业务解读**：

未取消订单 lead_time 中位数 **45** 天，已取消订单 **113** 天。取消样本在「极早预订」长尾更突出，是模型中的重要非线性特征。

---

### 7.4 图04 — 入住月份取消率

**图表类型**：探索性分析（全量清洗数据）  
**业务问题**：入住月份取消率反映的风险维度，用于支撑取消预测与运营策略。  
**实现位置**：`src/evaluate.py → plot_eda_figures()`

**核心绘图代码**：

```python
month_rate = df.groupby("arrival_month_num")[TARGET].mean().reset_index()
sns.barplot(data=month_rate, x="arrival_month_num", y=TARGET, ...)
```

![图04 入住月份取消率](../figures/04_month_cancel_rate.png)

*图04 入住月份取消率*

**数据与业务解读**：

取消率最高月份：**6** 月（41.49%）；最低：**1** 月（30.50%）。收益管理应按月份动态调整超售系数与促销力度。

---

### 7.5 图05 — 市场渠道取消率

**图表类型**：探索性分析（全量清洗数据）  
**业务问题**：市场渠道取消率反映的风险维度，用于支撑取消预测与运营策略。  
**实现位置**：`src/evaluate.py → plot_eda_figures()`

**核心绘图代码**：

```python
seg_rate = df.groupby("market_segment")[TARGET].mean().sort_values(ascending=False)
```

![图05 市场渠道取消率](../figures/05_market_segment_cancel_rate.png)

*图05 市场渠道取消率*

**数据与业务解读**：

- **Undefined**：**100.00%**

- **Groups**：**61.11%**

- **Online TA**：**36.76%**

团体/在线代理等渠道波动大，适合作为渠道考核与佣金谈判的数据依据。

---

### 7.6 图06 — 押金类型取消率

**图表类型**：探索性分析（全量清洗数据）  
**业务问题**：押金类型取消率反映的风险维度，用于支撑取消预测与运营策略。  
**实现位置**：`src/evaluate.py → plot_eda_figures()`

**核心绘图代码**：

```python
dep_rate = df.groupby("deposit_type")[TARGET].mean().reset_index()
sns.barplot(data=dep_rate, x="deposit_type", y=TARGET, ...)
```

![图06 押金类型取消率](../figures/06_deposit_type_cancel_rate.png)

*图06 押金类型取消率*

**数据与业务解读**：

- **Non Refund**：**99.36%**

- **No Deposit**：**28.40%**

- **Refundable**：**22.22%**

押金政策与取消风险强相关，可指导「无押金促销」与「不可退特价」的差异化设计。

---

### 7.7 图07 — 混淆矩阵（测试集）

**图表类型**：测试集评估  
**业务问题**：混淆矩阵（测试集）反映的风险维度，用于支撑取消预测与运营策略。  
**实现位置**：`src/evaluate.py → plot_eval_figures()`

**核心绘图代码**：

```python
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ...)
```

![图07 混淆矩阵（测试集）](../figures/07_confusion_matrix.png)

*图07 混淆矩阵（测试集）*

**数据与业务解读**：

**评估范围**：本图基于测试集 **35,763** 条（`data/processed/test.csv`），与训练集完全隔离，用于衡量泛化能力。

该图在**独立测试集**（见第三章 3.8 节）上绘制，横轴为模型预测、纵轴为真实标签。对角线附近数值越大越好；右下角假阴性（FN）代表漏判的真实取消，左上角假阳性（FP）代表误报取消。主模型测试集 Accuracy **0.8725**，需在挽留成本与空房成本之间权衡阈值。

---

### 7.8 图08 — ROC 曲线（测试集）

**图表类型**：测试集评估  
**业务问题**：ROC 曲线（测试集）反映的风险维度，用于支撑取消预测与运营策略。  
**实现位置**：`src/evaluate.py → plot_eval_figures()`

**核心绘图代码**：

```python
fpr, tpr, _ = roc_curve(y_test, y_prob)
auc_val = roc_auc_score(y_test, y_prob)
ax.plot(fpr, tpr, label=f"ROC (AUC={auc_val:.4f})")
```

![图08 ROC 曲线（测试集）](../figures/08_roc_curve.png)

*图08 ROC 曲线（测试集）*

**数据与业务解读**：

**评估范围**：本图基于测试集 **35,763** 条（`data/processed/test.csv`），与训练集完全隔离，用于衡量泛化能力。

ROC-AUC **0.9523**（测试集），曲线明显优于随机对角线，说明模型对取消/未取消的排序能力很强，适合作为「优先回访名单」的排序依据。

---

### 7.9 图09 — Precision-Recall 曲线（测试集）

**图表类型**：测试集评估  
**业务问题**：Precision-Recall 曲线（测试集）反映的风险维度，用于支撑取消预测与运营策略。  
**实现位置**：`src/evaluate.py → plot_eval_figures()`

**核心绘图代码**：

```python
precision, recall, _ = precision_recall_curve(y_test, y_prob)
ax.plot(recall, precision)
```

![图09 Precision-Recall 曲线（测试集）](../figures/09_precision_recall_curve.png)

*图09 Precision-Recall 曲线（测试集）*

**数据与业务解读**：

**评估范围**：本图基于测试集 **35,763** 条（`data/processed/test.csv`），与训练集完全隔离，用于衡量泛化能力。

在不平衡样本下，PR 曲线比 Accuracy 更能反映对「已取消」类的识别能力。结合 Precision **0.7997** 与 Recall **0.8754**，可在业务上选择更激进或更保守的判定阈值。

---

### 7.10 图10 — Top20 特征重要性

**图表类型**：测试集评估  
**业务问题**：Top20 特征重要性反映的风险维度，用于支撑取消预测与运营策略。  
**实现位置**：`src/evaluate.py → plot_eval_figures()`

**核心绘图代码**：

```python
importances = model.feature_importances_
idx = np.argsort(imp)[::-1][:20]
ax.barh(y_pos, vals, ...)
```

![图10 Top20 特征重要性](../figures/10_feature_importance.png)

*图10 Top20 特征重要性*

**数据与业务解读**：

**评估范围**：本图基于测试集 **35,763** 条（`data/processed/test.csv`），与训练集完全隔离，用于衡量泛化能力。

展示 LightGBM 分裂增益最高的 20 个特征（One-Hot 后维度）。通常 lead_time、deposit_type、market_segment、previous_cancellations 等排名靠前，与 EDA 结论一致，便于向业务方解释「模型在看什么」。

---




## 8. 业务应用



- **客户挽留**：对高风险订单发送确认短信或人工回访

- **合理超售**：结合取消概率优化超售策略

- **排班优化**：根据预计入住人数安排人力与物资

- **资源准备**：按预测入住率准备客房与餐饮



## 9. 项目总结



本项目完成了从数据读取、质量检查、清洗、特征工程、双模型训练、评估、

可视化到单条预测部署模拟的完整机器学习流程。所有指标来自真实运行结果，

测试集文件为 `E:\OneDrive\Desktop\课堂作业·总\zyf\酒店订单退订预测模型\data\processed\test.csv`，训练集为 `E:\OneDrive\Desktop\课堂作业·总\zyf\酒店订单退订预测模型\data\processed\train.csv`。

日志与中间数据均已留痕，满足课堂作业可复现、可展示、可解释的要求。



商业计划书（含 Word 导出）：`outputs/reports/business_plan.md`、`business_plan.docx`



---

*报告由程序自动生成，指标来源：model_metrics.json*

