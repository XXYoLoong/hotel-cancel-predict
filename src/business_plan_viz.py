"""商业计划书 / 项目报告：图表解读、完整代码片段与数据统计。"""

from __future__ import annotations

import json

import pandas as pd

from src.config import (
    FIGURES_DIR,
    MODEL_METRICS_JSON,
    RAW_CSV,
    TARGET,
    TEST_CSV,
    TRAIN_CSV,
)

FIG_REL_PREFIX = "../figures"

CHART_SPECS: list[dict] = [
    {
        "id": "01",
        "file": "01_label_distribution.png",
        "title": "订单取消标签分布",
        "module": "src/evaluate.py",
        "function": "plot_eda_figures",
        "lines": "83-94",
        "code": """fig, ax = plt.subplots(figsize=(8, 5))
counts = df[TARGET].value_counts().sort_index()
labels = ["未取消 (0)", "已取消 (1)"]
ax.bar(labels, counts.values, color=["#4CAF50", "#F44336"])
ax.set_title("订单取消标签分布")
ax.set_ylabel("订单数量")
plt.savefig(FIGURES_DIR / "01_label_distribution.png", dpi=FIGURE_DPI)""",
    },
    {
        "id": "02",
        "file": "02_hotel_type_cancel_rate.png",
        "title": "不同酒店类型取消率",
        "module": "src/evaluate.py",
        "function": "plot_eda_figures",
        "lines": "96-107",
        "code": """cancel_rate = df.groupby("hotel")[TARGET].mean().reset_index()
cancel_rate.columns = ["hotel", "cancel_rate"]
fig, ax = plt.subplots(figsize=(8, 5))
sns.barplot(data=cancel_rate, x="hotel", y="cancel_rate", hue="hotel", ax=ax, palette="Set2", legend=False)
ax.set_title("不同酒店类型取消率")
plt.savefig(FIGURES_DIR / "02_hotel_type_cancel_rate.png", dpi=FIGURE_DPI)""",
    },
    {
        "id": "03",
        "file": "03_lead_time_distribution.png",
        "title": "提前预订天数分布",
        "module": "src/evaluate.py",
        "function": "plot_eda_figures",
        "lines": "109-121",
        "code": """fig, ax = plt.subplots(figsize=(10, 5))
for label, name, color in [(0, "未取消", "#4CAF50"), (1, "已取消", "#F44336")]:
    subset = df[df[TARGET] == label]["lead_time"]
    ax.hist(subset, bins=50, alpha=0.6, label=name, color=color, density=True)
ax.set_title("提前预订天数 (lead_time) 分布")
ax.legend()
plt.savefig(FIGURES_DIR / "03_lead_time_distribution.png", dpi=FIGURE_DPI)""",
    },
    {
        "id": "04",
        "file": "04_month_cancel_rate.png",
        "title": "入住月份取消率",
        "module": "src/evaluate.py",
        "function": "plot_eda_figures",
        "lines": "123-133",
        "code": """month_rate = df.groupby("arrival_month_num")[TARGET].mean().reset_index()
fig, ax = plt.subplots(figsize=(10, 5))
sns.barplot(data=month_rate, x="arrival_month_num", y=TARGET, hue="arrival_month_num", ax=ax, palette="Blues_d", legend=False)
ax.set_title("不同入住月份取消率")
plt.savefig(FIGURES_DIR / "04_month_cancel_rate.png", dpi=FIGURE_DPI)""",
    },
    {
        "id": "05",
        "file": "05_market_segment_cancel_rate.png",
        "title": "市场渠道取消率",
        "module": "src/evaluate.py",
        "function": "plot_eda_figures",
        "lines": "135-150",
        "code": """seg_rate = (
    df.groupby("market_segment")[TARGET]
    .mean()
    .sort_values(ascending=False)
    .reset_index()
)
fig, ax = plt.subplots(figsize=(10, 6))
sns.barplot(data=seg_rate, x="market_segment", y=TARGET, hue="market_segment", ax=ax, palette="muted", legend=False)
ax.set_title("不同市场渠道 (market_segment) 取消率")
plt.savefig(FIGURES_DIR / "05_market_segment_cancel_rate.png", dpi=FIGURE_DPI)""",
    },
    {
        "id": "06",
        "file": "06_deposit_type_cancel_rate.png",
        "title": "押金类型取消率",
        "module": "src/evaluate.py",
        "function": "plot_eda_figures",
        "lines": "152-161",
        "code": """dep_rate = df.groupby("deposit_type")[TARGET].mean().reset_index()
fig, ax = plt.subplots(figsize=(8, 5))
sns.barplot(data=dep_rate, x="deposit_type", y=TARGET, hue="deposit_type", ax=ax, palette="Oranges", legend=False)
ax.set_title("不同押金类型 (deposit_type) 取消率")
plt.savefig(FIGURES_DIR / "06_deposit_type_cancel_rate.png", dpi=FIGURE_DPI)""",
    },
    {
        "id": "07",
        "file": "07_confusion_matrix.png",
        "title": "混淆矩阵（测试集）",
        "module": "src/evaluate.py",
        "function": "plot_eval_figures",
        "lines": "174-187",
        "on_test": True,
        "code": """cm = confusion_matrix(y_test, y_pred)
fig, ax = plt.subplots(figsize=(7, 6))
sns.heatmap(
    cm, annot=True, fmt="d", cmap="Blues", ax=ax,
    xticklabels=["预测未取消", "预测已取消"],
    yticklabels=["实际未取消", "实际已取消"],
)
ax.set_title("混淆矩阵")
plt.savefig(FIGURES_DIR / "07_confusion_matrix.png", dpi=FIGURE_DPI)""",
    },
    {
        "id": "08",
        "file": "08_roc_curve.png",
        "title": "ROC 曲线（测试集）",
        "module": "src/evaluate.py",
        "function": "plot_eval_figures",
        "lines": "189-201",
        "on_test": True,
        "code": """fpr, tpr, _ = roc_curve(y_test, y_prob)
auc_val = roc_auc_score(y_test, y_prob)
fig, ax = plt.subplots(figsize=(7, 6))
ax.plot(fpr, tpr, label=f"ROC (AUC={auc_val:.4f})")
ax.plot([0, 1], [0, 1], "k--", label="随机猜测")
ax.set_title("ROC 曲线")
plt.savefig(FIGURES_DIR / "08_roc_curve.png", dpi=FIGURE_DPI)""",
    },
    {
        "id": "09",
        "file": "09_precision_recall_curve.png",
        "title": "Precision-Recall 曲线（测试集）",
        "module": "src/evaluate.py",
        "function": "plot_eval_figures",
        "lines": "203-212",
        "on_test": True,
        "code": """precision, recall, _ = precision_recall_curve(y_test, y_prob)
fig, ax = plt.subplots(figsize=(7, 6))
ax.plot(recall, precision)
ax.set_title("Precision-Recall 曲线")
plt.savefig(FIGURES_DIR / "09_precision_recall_curve.png", dpi=FIGURE_DPI)""",
    },
    {
        "id": "10",
        "file": "10_feature_importance.png",
        "title": "Top20 特征重要性",
        "module": "src/evaluate.py",
        "function": "plot_eval_figures",
        "lines": "214-228",
        "on_test": True,
        "code": """importances = _get_feature_importance(model, feature_names)
names, vals = importances
fig, ax = plt.subplots(figsize=(10, 8))
y_pos = np.arange(len(names))
ax.barh(y_pos, vals, color="#2196F3")
ax.set_yticklabels(names, fontsize=8)
ax.set_title("Top 20 特征重要性")
plt.savefig(FIGURES_DIR / "10_feature_importance.png", dpi=FIGURE_DPI)""",
    },
]


def load_metrics() -> dict:
    with open(MODEL_METRICS_JSON, encoding="utf-8") as f:
        return json.load(f)


def load_split_stats() -> dict:
    stats: dict = {"raw_exists": RAW_CSV.exists()}
    if TRAIN_CSV.exists() and TEST_CSV.exists():
        train = pd.read_csv(TRAIN_CSV)
        test = pd.read_csv(TEST_CSV)
        stats.update(
            {
                "train_rows": len(train),
                "test_rows": len(test),
                "train_cancel": int(train[TARGET].sum()),
                "test_cancel": int(test[TARGET].sum()),
                "train_cancel_rate": round(train[TARGET].mean() * 100, 2),
                "test_cancel_rate": round(test[TARGET].mean() * 100, 2),
                "train_cols": len(train.columns),
                "test_cols": len(test.columns),
            }
        )
    return stats


def _analyze_chart(spec: dict, df: pd.DataFrame, metrics: dict, split: dict) -> str:
    cid = spec["id"]
    main = metrics.get("main_model", {})
    lines: list[str] = []

    if cid == "01" and TARGET in df.columns:
        vc = df[TARGET].value_counts().sort_index()
        rate = vc.get(1, 0) / vc.sum() * 100
        lines.append(
            f"全量清洗后样本共 {vc.sum():,} 条，其中已取消 {vc.get(1, 0):,} 条（{rate:.2f}%），"
            f"未取消 {vc.get(0, 0):,} 条。类别中度不平衡，建模时需关注 Recall、F1 与 AUC。"
        )
    elif cid == "02" and "hotel" in df.columns:
        cr = df.groupby("hotel")[TARGET].mean()
        for h, r in cr.items():
            lines.append(f"- {h}：取消率 {r*100:.2f}%")
        lines.append("度假酒店行程弹性更大，取消率通常高于城市商务酒店。")
    elif cid == "03" and "lead_time" in df.columns:
        med0 = df.loc[df[TARGET] == 0, "lead_time"].median()
        med1 = df.loc[df[TARGET] == 1, "lead_time"].median()
        lines.append(
            f"未取消订单 lead_time 中位数 {med0:.0f} 天，已取消订单 {med1:.0f} 天；"
            f"取消样本在极早预订长尾更突出。"
        )
    elif cid == "04" and "arrival_month_num" in df.columns:
        mr = df.groupby("arrival_month_num")[TARGET].mean()
        peak, low = mr.idxmax(), mr.idxmin()
        lines.append(
            f"取消率最高月份：{peak} 月（{mr[peak]*100:.2f}%）；最低：{low} 月（{mr[low]*100:.2f}%）。"
        )
    elif cid == "05" and "market_segment" in df.columns:
        top = df.groupby("market_segment")[TARGET].mean().sort_values(ascending=False).head(3)
        for seg, r in top.items():
            lines.append(f"- {seg}：{r*100:.2f}%")
        lines.append("团体/在线代理等渠道波动大，适合渠道考核与佣金谈判。")
    elif cid == "06" and "deposit_type" in df.columns:
        dr = df.groupby("deposit_type")[TARGET].mean().sort_values(ascending=False)
        for d, r in dr.items():
            lines.append(f"- {d}：{r*100:.2f}%")
        lines.append("押金政策与取消风险强相关，可指导退改与促销设计。")
    elif cid == "07":
        lines.append(
            "在独立测试集上绘制。对角线数值越大越好；FN 为漏判取消，FP 为误报取消。"
            f"测试集 Accuracy {main.get('accuracy')}，需结合业务成本选择阈值。"
        )
    elif cid == "08":
        lines.append(
            f"ROC-AUC {main.get('auc')}，曲线明显优于随机线，适合作为回访名单排序依据。"
        )
    elif cid == "09":
        lines.append(
            f"不平衡场景下 PR 曲线更关键；当前 Precision {main.get('precision')}、"
            f"Recall {main.get('recall')}，可据挽留成本调整阈值。"
        )
    elif cid == "10":
        lines.append(
            "展示 LightGBM 分裂增益最高的 20 个特征，通常 lead_time、deposit_type、"
            "market_segment 等排名靠前，与 EDA 结论一致。"
        )

    if spec.get("on_test") and split.get("test_rows"):
        lines.insert(
            0,
            f"评估数据：独立测试集 {split['test_rows']:,} 条（文件 data/processed/test.csv），"
            f"与训练集完全隔离。",
        )
    return "\n\n".join(lines)


def build_test_set_section(split: dict, metrics: dict) -> str:
    main = metrics.get("main_model", {})
    if not split.get("train_rows"):
        return (
            "### 3.8 训练集与测试集\n\n"
            "请先运行 run_all.py 生成 data/processed/train.csv 与 test.csv。\n"
        )

    return f"""### 3.8 训练集与测试集：文件位置、划分方法与用途

本项目所有模型指标均在**独立测试集**上计算，训练集仅用于拟合。

| 项目 | 训练集 | 测试集 |
|------|--------|--------|
| 磁盘路径 | data/processed/train.csv | data/processed/test.csv |
| 样本量 | {split['train_rows']:,} 条 | {split['test_rows']:,} 条 |
| 特征列数 | {split['train_cols']} 列（含目标列） | {split['test_cols']} 列 |
| 已取消样本 | {split['train_cancel']:,} 条 | {split['test_cancel']:,} 条 |
| 取消率 | {split['train_cancel_rate']}% | {split['test_cancel_rate']}% |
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
print(test_df.shape)  # ({split['test_rows']}, 列数)
print(test_df["is_canceled"].mean())  # 约 {split['test_cancel_rate']/100:.4f}
```

**指标来源**：主模型测试集 AUC {main.get('auc')}、F1 {main.get('f1')}，见 outputs/reports/model_metrics.json。
"""


def build_visualization_chapter(
    df: pd.DataFrame,
    metrics: dict,
    split: dict,
    *,
    heading: str = "## 七、可视化深度解读（十图逐张分析）",
    intro: str | None = None,
) -> str:
    if intro is None:
        intro = (
            "本章说明 outputs/figures 目录下 10 张自动生成的图表。"
            "每张图按「业务含义 → 源码位置 → 完整绘图代码 → 图表 → 数据解读」展开。"
            "图 01–06 为探索性分析（全量清洗数据）；图 07–10 为测试集上的模型评估图。"
        )

    parts = [
        heading,
        "",
        intro,
        "",
        f"图表文件目录：{FIGURES_DIR.as_posix()}（导出 Word 时已嵌入 PNG）。",
        "",
    ]

    for i, spec in enumerate(CHART_SPECS, 1):
        rel_img = f"{FIG_REL_PREFIX}/{spec['file']}"
        analysis = _analyze_chart(spec, df, metrics, split)
        scope = "测试集评估" if spec.get("on_test") else "探索性分析（全量清洗数据）"

        parts.extend([
            f"### 7.{i} 图{spec['id']} — {spec['title']}",
            "",
            f"**图表类型**：{scope}",
            f"**业务含义**：{spec['title']}，用于识别取消风险或验证模型效果。",
            f"**源码位置**：{spec['module']} 中的 {spec['function']} 函数（约第 {spec['lines']} 行）",
            "",
            "**绘图代码（项目真实源码摘要）**：",
            "",
            "```python",
            spec["code"],
            "```",
            "",
            f"![图{spec['id']} {spec['title']}]({rel_img})",
            "",
            f"图{spec['id']} {spec['title']}",
            "",
            "**数据与业务解读**：",
            "",
            analysis,
            "",
            "---",
            "",
        ])

    return "\n".join(parts)
