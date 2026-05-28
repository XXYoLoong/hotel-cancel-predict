#!/usr/bin/env python
"""Generate English scientific figures for the business plan."""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from src.config import FIGURES_DIR, LOG_FILE, MODEL_METRICS_JSON, RAW_CSV, TARGET
from src.preprocess import clean_data, engineer_features, load_and_preprocess
from src.train import train_baseline, train_main_model
from src.utils_logger import setup_logger

OUT_DIR = FIGURES_DIR / "business_plan_en"
DPI = 160

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.unicode_minus": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.titlesize": 13,
        "axes.labelsize": 11,
    }
)
sns.set_theme(style="whitegrid", font="DejaVu Sans", palette="deep")


def _save(fig, name: str) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / name
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_eda_en(df: pd.DataFrame) -> list[Path]:
    paths = []

    counts = df[TARGET].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(["Not Canceled (0)", "Canceled (1)"], counts.values, color=["#2E7D32", "#C62828"])
    ax.set_title("Booking Cancellation Label Distribution")
    ax.set_ylabel("Number of Bookings")
    for i, v in enumerate(counts.values):
        ax.text(i, v + 400, f"{v:,}", ha="center", fontsize=10)
    paths.append(_save(fig, "01_label_distribution_en.png"))

    cancel_rate = df.groupby("hotel")[TARGET].mean().reset_index()
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(data=cancel_rate, x="hotel", y=TARGET, ax=ax, hue="hotel", legend=False, palette="Set2")
    ax.set_title("Cancellation Rate by Hotel Type")
    ax.set_ylabel("Cancellation Rate")
    ax.set_xlabel("Hotel Type")
    paths.append(_save(fig, "02_hotel_type_cancel_rate_en.png"))

    fig, ax = plt.subplots(figsize=(10, 5))
    for label, name, color in [(0, "Not Canceled", "#2E7D32"), (1, "Canceled", "#C62828")]:
        subset = df.loc[df[TARGET] == label, "lead_time"]
        ax.hist(subset, bins=50, alpha=0.55, label=name, color=color, density=True)
    ax.set_title("Lead Time Distribution by Cancellation Status")
    ax.set_xlabel("Lead Time (days)")
    ax.set_ylabel("Density")
    ax.legend()
    paths.append(_save(fig, "03_lead_time_distribution_en.png"))

    if "arrival_month_num" in df.columns:
        month_rate = df.groupby("arrival_month_num")[TARGET].mean().reset_index()
        fig, ax = plt.subplots(figsize=(10, 5))
        sns.barplot(data=month_rate, x="arrival_month_num", y=TARGET, ax=ax, hue="arrival_month_num", legend=False)
        ax.set_title("Cancellation Rate by Arrival Month")
        ax.set_xlabel("Month")
        ax.set_ylabel("Cancellation Rate")
        paths.append(_save(fig, "04_month_cancel_rate_en.png"))

    numeric_cols = [
        "lead_time", "stays_in_weekend_nights", "stays_in_week_nights",
        "adults", "children", "babies", "previous_cancellations",
        "previous_bookings_not_canceled", "booking_changes", "adr",
        "required_car_parking_spaces", "total_of_special_requests",
        "total_stays", "total_guests", TARGET,
    ]
    avail = [c for c in numeric_cols if c in df.columns]
    corr = df[avail].corr()
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(
        corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0, ax=ax,
        square=True, linewidths=0.4, cbar_kws={"label": "Pearson Correlation"},
    )
    ax.set_title("Feature Correlation Heatmap (Key Variables)")
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    paths.append(_save(fig, "05_correlation_heatmap_en.png"))

    cancel_by_seg = (
        df.groupby("market_segment")[TARGET]
        .mean()
        .sort_values(ascending=False)
        .reset_index()
    )
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(data=cancel_by_seg, x="market_segment", y=TARGET, ax=ax, hue="market_segment", legend=False)
    ax.set_title("Cancellation Rate by Market Segment")
    ax.set_ylabel("Cancellation Rate")
    plt.xticks(rotation=40, ha="right")
    paths.append(_save(fig, "06_market_segment_cancel_rate_en.png"))

    return paths


def plot_eval_en(y_test, y_pred, y_prob, model, feature_names, metrics: dict) -> list[Path]:
    paths = []

    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues", ax=ax,
        xticklabels=["Pred: Not Canceled", "Pred: Canceled"],
        yticklabels=["Actual: Not Canceled", "Actual: Canceled"],
    )
    ax.set_title("Confusion Matrix — LightGBM (Test Set)")
    ax.set_ylabel("Actual Class")
    ax.set_xlabel("Predicted Class")
    paths.append(_save(fig, "07_confusion_matrix_en.png"))

    fpr, tpr, _ = roc_curve(y_test, y_prob)
    auc_val = roc_auc_score(y_test, y_prob)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(fpr, tpr, lw=2, label=f"LightGBM (AUC = {auc_val:.4f})")
    ax.plot([0, 1], [0, 1], "k--", label="Random Classifier")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve — Cancellation Risk Model")
    ax.legend(loc="lower right")
    paths.append(_save(fig, "08_roc_curve_en.png"))

    precision, recall, _ = precision_recall_curve(y_test, y_prob)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(recall, precision, lw=2, color="#1565C0")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curve — LightGBM")
    paths.append(_save(fig, "09_precision_recall_curve_en.png"))

    if hasattr(model, "feature_importances_"):
        imp = model.feature_importances_
        names = feature_names if feature_names and len(feature_names) == len(imp) else [f"f{i}" for i in range(len(imp))]
        idx = np.argsort(imp)[::-1][:20]
        top_names = [names[i] for i in idx]
        top_vals = imp[idx]
        fig, ax = plt.subplots(figsize=(10, 8))
        y_pos = np.arange(len(top_names))
        ax.barh(y_pos, top_vals, color="#1976D2")
        ax.set_yticks(y_pos)
        ax.set_yticklabels(top_names, fontsize=8)
        ax.invert_yaxis()
        ax.set_title("Top 20 Feature Importance — LightGBM")
        ax.set_xlabel("Importance Score")
        paths.append(_save(fig, "10_feature_importance_en.png"))

    labels = ["Accuracy", "Precision", "Recall", "F1", "AUC"]
    base_vals = [metrics["baseline_model"][k.lower() if k != "AUC" else "auc"] for k in labels]
    main_vals = [metrics["main_model"][k.lower() if k != "AUC" else "auc"] for k in labels]
    x = np.arange(len(labels))
    width = 0.35
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(x - width / 2, base_vals, width, label="Logistic Regression", color="#78909C")
    ax.bar(x + width / 2, main_vals, width, label="LightGBM", color="#1565C0")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Model Performance Comparison (Test Set)")
    ax.legend()
    for i, (b, m) in enumerate(zip(base_vals, main_vals)):
        ax.text(i - width / 2, b + 0.02, f"{b:.3f}", ha="center", fontsize=8)
        ax.text(i + width / 2, m + 0.02, f"{m:.3f}", ha="center", fontsize=8)
    paths.append(_save(fig, "11_model_metrics_comparison_en.png"))

    return paths


def main() -> None:
    setup_logger(LOG_FILE)
    print("Loading and preprocessing data...")
    prep = load_and_preprocess()
    df_raw = pd.read_csv(RAW_CSV)
    df_clean, _ = clean_data(df_raw.copy())
    df_clean = engineer_features(df_clean)

    print("Training models...")
    baseline = train_baseline(prep["X_train_transformed"], prep["y_train"])
    main_model, main_name = train_main_model(prep["X_train_transformed"], prep["y_train"])

    X_test = prep["X_test_transformed"]
    y_test = prep["y_test"]
    y_pred = main_model.predict(X_test)
    y_prob = main_model.predict_proba(X_test)[:, 1]

    from src.evaluate import compute_metrics, save_metrics

    y_pred_base = baseline.predict(X_test)
    y_prob_base = baseline.predict_proba(X_test)[:, 1]
    metrics = save_metrics(
        "LogisticRegression",
        compute_metrics(y_test, y_pred_base, y_prob_base),
        main_name,
        compute_metrics(y_test, y_pred, y_prob),
    )

    print("Generating English figures...")
    eda_paths = plot_eda_en(df_clean)
    eval_paths = plot_eval_en(
        y_test, y_pred, y_prob, main_model, prep["feature_names"], metrics
    )
    all_paths = eda_paths + eval_paths

    manifest = {
        "figure_dir": str(OUT_DIR),
        "metrics": metrics,
        "figures": [str(p) for p in all_paths],
        "test_samples": int(len(y_test)),
        "cancel_rate": round(float(df_clean[TARGET].mean()), 4),
    }
    manifest_path = OUT_DIR / "figure_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Done. {len(all_paths)} figures saved to {OUT_DIR}")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
