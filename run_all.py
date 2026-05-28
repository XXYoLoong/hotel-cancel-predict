#!/usr/bin/env python
"""一键运行酒店订单取消预测完整流程。"""

import os
import sys
from pathlib import Path


def _configure_stdio_encoding() -> None:
    """Windows 控制台使用 UTF-8，避免中文输出乱码。"""
    if sys.platform != "win32":
        return
    os.environ.setdefault("PYTHONUTF8", "1")
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


_configure_stdio_encoding()

# 确保项目根在 path 中
BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from src.config import EXPORT_VIEW_DIR, FIGURES_DIR, LOG_FILE, MAIN_MODEL_FALLBACK_REASON
from src.export_view import sync_export_view
from src.data_check import run_data_check
from src.download_data import download_hotel_data
from src.evaluate import evaluate_models, plot_eda_figures
from src.generate_business_plan import generate_business_plan_and_docx
from src.generate_report import generate_project_summary
from src.predict import demo_order, format_prediction, predict_cancel_risk
from src.preprocess import load_and_preprocess
from src.train import save_main_model, train_baseline, train_main_model
from src.utils_logger import log, setup_logger


def main() -> None:
    """执行完整流水线。"""
    setup_logger(LOG_FILE)

    try:
        # 1. 下载数据
        download_hotel_data()

        # 2. 数据检查
        import pandas as pd
        from src.config import RAW_CSV
        df_raw = pd.read_csv(RAW_CSV)
        run_data_check(df_raw)

        # 3. 预处理
        prep = load_and_preprocess()
        df_clean = prep["df_clean"]
        X_train_t = prep["X_train_transformed"]
        X_test_t = prep["X_test_transformed"]
        y_train = prep["y_train"]
        y_test = prep["y_test"]
        feature_names = prep["feature_names"]

        # 4. EDA 图表
        plot_eda_figures(df_clean)
        log(f"图表保存路径：{FIGURES_DIR}")

        # 5. 训练模型
        baseline = train_baseline(X_train_t, y_train)
        main_model, main_name = train_main_model(X_train_t, y_train)
        save_main_model(main_model, main_name, X_train_t.shape[1])

        # 6. 评估
        evaluate_models(
            baseline, main_model, main_name,
            X_train_t, y_train, X_test_t, y_test,
            feature_names=feature_names,
        )

        # 7. 生成报告与商业计划书（含 Word）
        generate_project_summary()
        log("项目总结报告已生成")
        bp_md, bp_docx = generate_business_plan_and_docx()
        if bp_docx:
            log(f"商业计划书 Word：{bp_docx}")

        # 7.1 扁平复制图表与报告到根目录「成果汇总」
        sync_export_view()

        # 8. 单条预测演示
        demo = demo_order()
        result = predict_cancel_risk(demo)
        output = format_prediction(result)
        log("单条预测演示：\n" + output.replace("\n", " | "))

        if MAIN_MODEL_FALLBACK_REASON:
            log(f"模型替代说明：{MAIN_MODEL_FALLBACK_REASON}")

        log("项目全流程执行完成")
        print("\n" + "=" * 50)
        print("酒店订单取消预测 — 运行完成")
        print("=" * 50)
        print(output)
        print(f"\n便携查看（图表+报告）：{EXPORT_VIEW_DIR}")
        print(f"详细日志：{LOG_FILE}")
        print(f"原始输出：{FIGURES_DIR} 与 outputs/reports/")

    except Exception as e:
        log(f"运行失败：{e}")
        raise


if __name__ == "__main__":
    main()
