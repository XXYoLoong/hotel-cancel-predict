"""模型评估、指标输出与可视化图表。"""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src.config import (
    CLASSIFICATION_REPORT_TXT,
    FIGURES_DIR,
    MODEL_METRICS_JSON,
    TARGET,
)
from src.utils_logger import log

# 中文字体
plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

FIGURE_DPI = 150


def compute_metrics(y_true, y_pred, y_prob) -> dict:
    """计算分类指标。"""
    return {
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
        "recall": round(recall_score(y_true, y_pred, zero_division=0), 4),
        "f1": round(f1_score(y_true, y_pred, zero_division=0), 4),
        "auc": round(roc_auc_score(y_true, y_prob), 4),
    }


def save_metrics(baseline_name: str, baseline_metrics: dict,
                 main_name: str, main_metrics: dict) -> dict:
    """保存 model_metrics.json。"""
    metrics = {
        "baseline_model": {"model_name": baseline_name, **baseline_metrics},
        "main_model": {"model_name": main_name, **main_metrics},
    }
    MODEL_METRICS_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(MODEL_METRICS_JSON, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    log(f"评价指标已保存：{MODEL_METRICS_JSON}")
    log(
        f"主模型 {main_name}：Accuracy={main_metrics['accuracy']}, "
        f"Precision={main_metrics['precision']}, Recall={main_metrics['recall']}, "
        f"F1={main_metrics['f1']}, AUC={main_metrics['auc']}"
    )
    return metrics


def save_classification_report(y_true, y_pred, model_name: str) -> None:
    """保存分类报告文本。"""
    report = classification_report(y_true, y_pred, target_names=["未取消", "已取消"])
    content = f"模型：{model_name}\n\n{report}"
    with open(CLASSIFICATION_REPORT_TXT, "w", encoding="utf-8") as f:
        f.write(content)
    log(f"分类报告已保存：{CLASSIFICATION_REPORT_TXT}")


# ---------- EDA 图表 01-06 ----------

def plot_eda_figures(df: pd.DataFrame) -> None:
    """生成探索性分析图表 01-06。"""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # 01 标签分布
    fig, ax = plt.subplots(figsize=(8, 5))
    counts = df[TARGET].value_counts().sort_index()
    labels = ["未取消 (0)", "已取消 (1)"]
    ax.bar(labels, counts.values, color=["#4CAF50", "#F44336"])
    ax.set_title("订单取消标签分布")
    ax.set_ylabel("订单数量")
    for i, v in enumerate(counts.values):
        ax.text(i, v + 500, str(v), ha="center")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "01_label_distribution.png", dpi=FIGURE_DPI)
    plt.close()

    # 02 酒店类型取消率
    if "hotel" in df.columns:
        cancel_rate = df.groupby("hotel")[TARGET].mean().reset_index()
        cancel_rate.columns = ["hotel", "cancel_rate"]
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.barplot(data=cancel_rate, x="hotel", y="cancel_rate", hue="hotel", ax=ax, palette="Set2", legend=False)
        ax.set_title("不同酒店类型取消率")
        ax.set_ylabel("取消率")
        ax.set_xlabel("酒店类型")
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / "02_hotel_type_cancel_rate.png", dpi=FIGURE_DPI)
        plt.close()

    # 03 提前预订天数分布
    if "lead_time" in df.columns:
        fig, ax = plt.subplots(figsize=(10, 5))
        for label, name, color in [(0, "未取消", "#4CAF50"), (1, "已取消", "#F44336")]:
            subset = df[df[TARGET] == label]["lead_time"]
            ax.hist(subset, bins=50, alpha=0.6, label=name, color=color, density=True)
        ax.set_title("提前预订天数 (lead_time) 分布")
        ax.set_xlabel("lead_time (天)")
        ax.set_ylabel("密度")
        ax.legend()
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / "03_lead_time_distribution.png", dpi=FIGURE_DPI)
        plt.close()

    # 04 月份取消率
    if "arrival_month_num" in df.columns:
        month_rate = df.groupby("arrival_month_num")[TARGET].mean().reset_index()
        fig, ax = plt.subplots(figsize=(10, 5))
        sns.barplot(data=month_rate, x="arrival_month_num", y=TARGET, hue="arrival_month_num", ax=ax, palette="Blues_d", legend=False)
        ax.set_title("不同入住月份取消率")
        ax.set_xlabel("月份")
        ax.set_ylabel("取消率")
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / "04_month_cancel_rate.png", dpi=FIGURE_DPI)
        plt.close()

    # 05 市场渠道取消率
    if "market_segment" in df.columns:
        seg_rate = (
            df.groupby("market_segment")[TARGET]
            .mean()
            .sort_values(ascending=False)
            .reset_index()
        )
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.barplot(data=seg_rate, x="market_segment", y=TARGET, hue="market_segment", ax=ax, palette="muted", legend=False)
        ax.set_title("不同市场渠道 (market_segment) 取消率")
        ax.set_ylabel("取消率")
        plt.xticks(rotation=45, ha="right")
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / "05_market_segment_cancel_rate.png", dpi=FIGURE_DPI)
        plt.close()

    # 06 押金类型取消率
    if "deposit_type" in df.columns:
        dep_rate = df.groupby("deposit_type")[TARGET].mean().reset_index()
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.barplot(data=dep_rate, x="deposit_type", y=TARGET, hue="deposit_type", ax=ax, palette="Oranges", legend=False)
        ax.set_title("不同押金类型 (deposit_type) 取消率")
        ax.set_ylabel("取消率")
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / "06_deposit_type_cancel_rate.png", dpi=FIGURE_DPI)
        plt.close()

    log(f"EDA 图表 01-06 已保存至：{FIGURES_DIR}")


# ---------- 评估图表 07-10 ----------

def plot_eval_figures(
    y_test, y_pred, y_prob, model, feature_names: list[str] | None = None,
) -> None:
    """生成模型评估图表 07-10。"""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # 07 混淆矩阵
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues", ax=ax,
        xticklabels=["预测未取消", "预测已取消"],
        yticklabels=["实际未取消", "实际已取消"],
    )
    ax.set_title("混淆矩阵")
    ax.set_ylabel("实际")
    ax.set_xlabel("预测")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "07_confusion_matrix.png", dpi=FIGURE_DPI)
    plt.close()

    # 08 ROC 曲线
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    auc_val = roc_auc_score(y_test, y_prob)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(fpr, tpr, label=f"ROC (AUC={auc_val:.4f})")
    ax.plot([0, 1], [0, 1], "k--", label="随机猜测")
    ax.set_xlabel("假正率 (FPR)")
    ax.set_ylabel("真正率 (TPR)")
    ax.set_title("ROC 曲线")
    ax.legend()
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "08_roc_curve.png", dpi=FIGURE_DPI)
    plt.close()

    # 09 PR 曲线
    precision, recall, _ = precision_recall_curve(y_test, y_prob)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(recall, precision)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall 曲线")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "09_precision_recall_curve.png", dpi=FIGURE_DPI)
    plt.close()

    # 10 特征重要性 Top20
    importances = _get_feature_importance(model, feature_names)
    if importances is not None:
        fig, ax = plt.subplots(figsize=(10, 8))
        names, vals = importances
        y_pos = np.arange(len(names))
        ax.barh(y_pos, vals, color="#2196F3")
        ax.set_yticks(y_pos)
        ax.set_yticklabels(names, fontsize=8)
        ax.invert_yaxis()
        ax.set_title("Top 20 特征重要性")
        ax.set_xlabel("重要性")
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / "10_feature_importance.png", dpi=FIGURE_DPI)
        plt.close()

    log(f"评估图表 07-10 已保存至：{FIGURES_DIR}")


def _get_feature_importance(model, feature_names: list[str] | None):
    """提取树模型特征重要性。"""
    if not hasattr(model, "feature_importances_"):
        return None
    imp = model.feature_importances_
    if feature_names and len(feature_names) == len(imp):
        names = feature_names
    else:
        names = [f"feature_{i}" for i in range(len(imp))]
    idx = np.argsort(imp)[::-1][:20]
    return [names[i] for i in idx], imp[idx]


def evaluate_models(
    baseline_pipeline, main_model, main_model_name: str,
    X_train_t, y_train, X_test_t, y_test,
    feature_names: list[str] | None = None,
) -> dict:
    """
    评估基准模型与主模型，保存指标与分类报告。

    Returns:
        metrics 字典。
    """
    # 基准模型
    y_pred_base = baseline_pipeline.predict(X_test_t)
    y_prob_base = baseline_pipeline.predict_proba(X_test_t)[:, 1]
    baseline_metrics = compute_metrics(y_test, y_pred_base, y_prob_base)

    # 主模型
    y_pred_main = main_model.predict(X_test_t)
    y_prob_main = main_model.predict_proba(X_test_t)[:, 1]
    main_metrics = compute_metrics(y_test, y_pred_main, y_prob_main)

    metrics = save_metrics(
        "LogisticRegression", baseline_metrics,
        main_model_name, main_metrics,
    )
    save_classification_report(y_test, y_pred_main, main_model_name)
    plot_eval_figures(y_test, y_pred_main, y_prob_main, main_model, feature_names)

    log(
        f"基准模型 LogisticRegression：Accuracy={baseline_metrics['accuracy']}, "
        f"AUC={baseline_metrics['auc']}"
    )
    return metrics
