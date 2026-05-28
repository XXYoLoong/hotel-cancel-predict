"""数据清洗、特征工程、划分与预处理管道。"""

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder

from src.config import (
    DROP_COLS,
    FEATURE_COLS,
    FEATURE_COLUMNS_JSON,
    LEAK_COLS,
    MONTH_MAP,
    PII_COLS,
    PREPROCESSOR_PATH,
    PROCESSED_DIR,
    RAW_CSV,
    RANDOM_STATE,
    TARGET,
    TEST_CSV,
    TEST_SIZE,
    TRAIN_CSV,
)
from src.utils_logger import log


def _drop_columns(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """删除存在的列。"""
    existing = [c for c in cols if c in df.columns]
    if existing:
        df = df.drop(columns=existing)
    return df


def clean_data(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    按任务书规则清洗数据。

    Returns:
        清洗后的 DataFrame 与处理摘要。
    """
    summary = {}
    n_before = len(df)

    # 删除 PII 与泄露列
    df = _drop_columns(df, PII_COLS + LEAK_COLS + DROP_COLS)
    summary["dropped_cols"] = [c for c in PII_COLS + LEAK_COLS + DROP_COLS if c in df.columns]

    # 删除入住人数为 0
    df["children"] = df["children"].fillna(0)
    df["babies"] = df["babies"].fillna(0)
    zero_mask = (df["adults"] + df["children"] + df["babies"]) == 0
    n_zero = int(zero_mask.sum())
    df = df[~zero_mask].copy()
    summary["removed_zero_guests"] = n_zero

    # 缺失值处理
    df["children"] = df["children"].fillna(0)
    if "country" in df.columns:
        df["country"] = df["country"].fillna("Unknown")
    if "agent" in df.columns:
        df["agent"] = df["agent"].fillna(0)

    summary["rows_after_clean"] = len(df)
    summary["rows_removed"] = n_before - len(df)
    log(
        f"缺失值处理完成：children 使用 0 填充，country 使用 Unknown 填充，"
        f"agent 使用 0 填充，company 已删除"
    )
    log(f"异常样本处理完成：删除入住人数为 0 的记录 {n_zero} 条")

    return df, summary


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """构造 10 项工程特征。"""
    df = df.copy()
    df["total_stays"] = df["stays_in_weekend_nights"] + df["stays_in_week_nights"]
    df["total_guests"] = df["adults"] + df["children"] + df["babies"]
    df["has_children"] = ((df["children"] + df["babies"]) > 0).astype(int)
    df["has_previous_cancellation"] = (df["previous_cancellations"] > 0).astype(int)
    df["has_special_request"] = (df["total_of_special_requests"] > 0).astype(int)
    df["room_changed"] = (
        df["reserved_room_type"] != df["assigned_room_type"]
    ).astype(int)
    df["is_family"] = (
        (df["adults"] > 0) & ((df["children"] + df["babies"]) > 0)
    ).astype(int)
    df["arrival_month_num"] = df["arrival_date_month"].map(MONTH_MAP)
    df["is_peak_season"] = df["arrival_month_num"].isin([7, 8]).astype(int)
    df["booking_behavior_score"] = (
        df["previous_cancellations"] - df["previous_bookings_not_canceled"]
    )
    log("特征工程完成：total_stays, total_guests, has_children 等 10 项新特征")
    return df


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    """获取实际可用于建模的特征列。"""
    available = [c for c in FEATURE_COLS if c in df.columns]
    return available


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """构建 ColumnTransformer 预处理管道。"""
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()

    numeric_transformer = SimpleImputer(strategy="median")
    categorical_transformer = OneHotEncoder(handle_unknown="ignore", sparse_output=False)

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_cols),
            ("cat", categorical_transformer, categorical_cols),
        ],
        remainder="drop",
    )
    return preprocessor, numeric_cols, categorical_cols


def load_and_preprocess() -> dict:
    """
    完整预处理流程：读取、清洗、特征工程、划分、拟合预处理器。

    Returns:
        包含训练测试数据、预处理器、清洗后全量数据等的字典。
    """
    log(f"开始预处理，读取：{RAW_CSV}")
    df = pd.read_csv(RAW_CSV)
    log(f"原始数据规模：{df.shape[0]} 行，{df.shape[1]} 列")

    df, clean_summary = clean_data(df)
    df = engineer_features(df)

    feature_cols = get_feature_columns(df)
    if TARGET not in df.columns:
        raise ValueError(f"目标列 {TARGET} 不存在")

    X = df[feature_cols]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    log(f"训练集：{len(X_train)} 条，测试集：{len(X_test)} 条")

    # 保存划分后的 CSV（含目标列）
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    train_df = X_train.copy()
    train_df[TARGET] = y_train.values
    test_df = X_test.copy()
    test_df[TARGET] = y_test.values
    train_df.to_csv(TRAIN_CSV, index=False, encoding="utf-8-sig")
    test_df.to_csv(TEST_CSV, index=False, encoding="utf-8-sig")
    log(f"已保存训练集：{TRAIN_CSV}")
    log(f"已保存测试集：{TEST_CSV}")

    with open(FEATURE_COLUMNS_JSON, "w", encoding="utf-8") as f:
        json.dump({"feature_columns": feature_cols}, f, ensure_ascii=False, indent=2)

    preprocessor, numeric_cols, categorical_cols = build_preprocessor(X_train)
    preprocessor.fit(X_train)

    PREPROCESSOR_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(preprocessor, PREPROCESSOR_PATH)
    log(f"预处理器已保存：{PREPROCESSOR_PATH}")

    X_train_t = preprocessor.transform(X_train)
    X_test_t = preprocessor.transform(X_test)

    # 获取 OneHot 后的特征名
    feature_names = _get_feature_names(preprocessor, numeric_cols, categorical_cols)

    return {
        "df_clean": df,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "X_train_transformed": X_train_t,
        "X_test_transformed": X_test_t,
        "preprocessor": preprocessor,
        "feature_cols": feature_cols,
        "feature_names": feature_names,
        "clean_summary": clean_summary,
    }


def _get_feature_names(
    preprocessor: ColumnTransformer,
    numeric_cols: list[str],
    categorical_cols: list[str],
) -> list[str]:
    """获取变换后的特征名称。"""
    names = list(numeric_cols)
    cat_encoder = preprocessor.named_transformers_["cat"]
    if hasattr(cat_encoder, "get_feature_names_out"):
        cat_names = cat_encoder.get_feature_names_out(categorical_cols)
        names.extend(list(cat_names))
    return names
