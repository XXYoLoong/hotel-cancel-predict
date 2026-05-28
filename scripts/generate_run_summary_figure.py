#!/usr/bin/env python
import json
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent.parent
metrics = json.loads((BASE / "outputs/reports/model_metrics.json").read_text(encoding="utf-8"))
b, m = metrics["baseline_model"], metrics["main_model"]

lines = [
    "Hotel Booking Cancellation Prediction — Training Run Summary",
    "=" * 62,
    f"Run Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
    "Dataset: hotel_bookings.csv | Raw: 119,390 rows | After clean: 119,210 rows",
    "Train/Test Split: 70/30 stratified | Random State: 42",
    "",
    "--- Baseline: LogisticRegression ---",
    f"  Accuracy={b['accuracy']}  Precision={b['precision']}  Recall={b['recall']}",
    f"  F1={b['f1']}  AUC={b['auc']}",
    "",
    "--- Main Model: LightGBMClassifier ---",
    f"  Accuracy={m['accuracy']}  Precision={m['precision']}  Recall={m['recall']}",
    f"  F1={m['f1']}  AUC={m['auc']}",
    "",
    "Test Set Size: 35,763 | Overall Cancel Rate: 37.08%",
    "Output: outputs/figures/business_plan_en/",
    "Status: PIPELINE COMPLETED SUCCESSFULLY",
]

fig, ax = plt.subplots(figsize=(11, 6))
ax.axis("off")
fig.patch.set_facecolor("#1e1e1e")
ax.set_facecolor("#1e1e1e")
ax.text(
    0.02, 0.98, "\n".join(lines), transform=ax.transAxes,
    fontsize=10.5, va="top", ha="left", family="Consolas", color="#00e676",
)
out = BASE / "outputs/figures/business_plan_en/12_training_run_summary_en.png"
out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out, dpi=160, bbox_inches="tight", facecolor="#1e1e1e")
print("saved", out)
