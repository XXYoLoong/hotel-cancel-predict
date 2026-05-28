"""模型训练：逻辑回归基准 + LightGBM/XGBoost/RF 主模型。"""

import json
from datetime import datetime

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import (
    LGBM_PARAMS,
    MAIN_MODEL_FALLBACK_REASON,
    MAIN_MODEL_TYPE,
    MODEL_INFO_JSON,
    MODEL_PATH,
    RANDOM_STATE,
    XGB_PARAMS,
)
from src.utils_logger import log


def _create_main_model():
    """根据环境创建主模型。"""
    if MAIN_MODEL_TYPE == "lightgbm":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(**LGBM_PARAMS), "LightGBMClassifier"
    if MAIN_MODEL_TYPE == "xgboost":
        from xgboost import XGBClassifier
        params = {k: v for k, v in XGB_PARAMS.items() if k != "use_label_encoder"}
        return XGBClassifier(**params), "XGBClassifier"
    return (
        RandomForestClassifier(
            n_estimators=300,
            max_depth=12,
            random_state=RANDOM_STATE,
            class_weight="balanced",
            n_jobs=-1,
        ),
        "RandomForestClassifier",
    )


def train_baseline(X_train: np.ndarray, y_train: np.ndarray) -> Pipeline:
    """
    训练逻辑回归基准模型（含 StandardScaler）。

    Returns:
        已拟合的 Pipeline。
    """
    log("开始训练基准模型：LogisticRegression")
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
            max_iter=1000,
            random_state=RANDOM_STATE,
            class_weight="balanced",
        )),
    ])
    pipeline.fit(X_train, y_train)
    log("LogisticRegression 训练完成")
    return pipeline


def train_main_model(X_train: np.ndarray, y_train: np.ndarray) -> tuple[object, str]:
    """
    训练主模型（LightGBM / XGBoost / RandomForest）。

    Returns:
        (已拟合模型, 模型名称)
    """
    if MAIN_MODEL_FALLBACK_REASON:
        log(MAIN_MODEL_FALLBACK_REASON)

    model, model_name = _create_main_model()
    log(f"开始训练主模型：{model_name}")
    model.fit(X_train, y_train)
    log(f"{model_name} 训练完成")
    return model, model_name


def save_main_model(model, model_name: str, feature_count: int) -> None:
    """保存主模型与 model_info.json。"""
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    log(f"主模型已保存：{MODEL_PATH}")

    info = {
        "model_name": model_name,
        "model_type": MAIN_MODEL_TYPE,
        "fallback_reason": MAIN_MODEL_FALLBACK_REASON,
        "feature_count": feature_count,
        "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "params": (
            LGBM_PARAMS if MAIN_MODEL_TYPE == "lightgbm"
            else XGB_PARAMS if MAIN_MODEL_TYPE == "xgboost"
            else {"n_estimators": 300, "max_depth": 12}
        ),
    }
    with open(MODEL_INFO_JSON, "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)
    log(f"模型信息已保存：{MODEL_INFO_JSON}")
