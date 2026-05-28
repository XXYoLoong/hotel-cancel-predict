"""数据质量检查与报告生成。"""

import json

import pandas as pd

from src.config import (
    DATA_PROFILE_REPORT,
    MISSING_VALUE_REPORT,
    RAW_CSV,
    TARGET,
)
from src.utils_logger import log


def run_data_check(df: pd.DataFrame | None = None) -> dict:
    """
    执行数据检查，生成 data_profile_report.csv 与 missing_value_report.csv。

    Returns:
        包含样本数、列数、异常样本数等摘要的字典。
    """
    if df is None:
        log(f"开始数据检查，读取：{RAW_CSV}")
        df = pd.read_csv(RAW_CSV)

    n_rows, n_cols = df.shape
    log(f"数据检查：{n_rows} 行，{n_cols} 列")

    # 缺失值报告
    missing = df.isnull().sum()
    missing_rate = (missing / len(df) * 100).round(4)
    missing_df = pd.DataFrame({
        "column": missing.index,
        "missing_count": missing.values,
        "missing_rate_pct": missing_rate.values,
        "dtype": df.dtypes.astype(str).values,
    })
    MISSING_VALUE_REPORT.parent.mkdir(parents=True, exist_ok=True)
    missing_df.to_csv(MISSING_VALUE_REPORT, index=False, encoding="utf-8-sig")
    log(f"缺失值报告已保存：{MISSING_VALUE_REPORT}")

    # 数据概况报告
    profile_rows = []
    profile_rows.append({
        "metric": "sample_count", "value": n_rows, "detail": "样本总数",
    })
    profile_rows.append({
        "metric": "feature_count", "value": n_cols, "detail": "字段总数",
    })
    profile_rows.append({
        "metric": "duplicate_rows",
        "value": int(df.duplicated().sum()),
        "detail": "重复行数量",
    })

    # 异常样本：入住人数为 0
    if all(c in df.columns for c in ["adults", "children", "babies"]):
        zero_guests = (df["adults"] + df["children"].fillna(0) + df["babies"]) == 0
        abnormal_count = int(zero_guests.sum())
    else:
        abnormal_count = 0
    profile_rows.append({
        "metric": "abnormal_zero_guests",
        "value": abnormal_count,
        "detail": "入住总人数为0的异常样本数",
    })

    # 目标分布
    if TARGET in df.columns:
        label_dist = df[TARGET].value_counts().to_dict()
        profile_rows.append({
            "metric": "label_distribution",
            "value": json.dumps(label_dist, ensure_ascii=False),
            "detail": f"{TARGET} 标签分布 (0=未取消, 1=已取消)",
        })
        log(f"目标字段：{TARGET}，分布：{label_dist}")

    # 各字段类型与缺失
    for col in df.columns:
        profile_rows.append({
            "metric": f"dtype_{col}",
            "value": str(df[col].dtype),
            "detail": f"字段 {col} 数据类型",
        })
        profile_rows.append({
            "metric": f"missing_{col}",
            "value": int(df[col].isnull().sum()),
            "detail": f"字段 {col} 缺失数量",
        })

    # 关键数值字段统计
    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    key_numeric = [
        c for c in ["lead_time", "adr", "adults", "children", "babies", TARGET]
        if c in numeric_cols
    ]
    if key_numeric:
        desc = df[key_numeric].describe().round(4)
        for stat in desc.index:
            for col in desc.columns:
                profile_rows.append({
                    "metric": f"stat_{col}_{stat}",
                    "value": desc.loc[stat, col],
                    "detail": f"{col} 的 {stat}",
                })

    profile_df = pd.DataFrame(profile_rows)
    profile_df.to_csv(DATA_PROFILE_REPORT, index=False, encoding="utf-8-sig")
    log(f"数据概况报告已保存：{DATA_PROFILE_REPORT}")

    summary = {
        "rows": n_rows,
        "cols": n_cols,
        "duplicate_rows": int(df.duplicated().sum()),
        "abnormal_zero_guests": abnormal_count,
        "label_distribution": label_dist if TARGET in df.columns else {},
    }
    return summary
