"""单条订单取消风险预测。"""

import joblib

from src.config import MODEL_PATH, PREPROCESSOR_PATH, RISK_SUGGESTIONS, RISK_THRESHOLDS
from src.preprocess import get_feature_columns


def _get_risk_level(probability: float) -> str:
    """根据概率划分风险等级。"""
    if RISK_THRESHOLDS["low"][0] <= probability < RISK_THRESHOLDS["low"][1]:
        return "低风险"
    if RISK_THRESHOLDS["medium"][0] <= probability < RISK_THRESHOLDS["medium"][1]:
        return "中风险"
    return "高风险"


def predict_cancel_risk(
    order: dict,
    model_path=None,
    preprocessor_path=None,
) -> dict:
    """
    对单条订单预测取消概率与风险等级。

    Args:
        order: 订单特征字典（键名与原始/工程特征列一致）。
        model_path: 模型文件路径，默认使用 config.MODEL_PATH。
        preprocessor_path: 预处理器路径，默认使用 config.PREPROCESSOR_PATH。

    Returns:
        包含 probability, risk_level, suggestion, message 等字段的字典。
    """
    import pandas as pd

    model_path = model_path or MODEL_PATH
    preprocessor_path = preprocessor_path or PREPROCESSOR_PATH

    model = joblib.load(model_path)
    preprocessor = joblib.load(preprocessor_path)

    df = pd.DataFrame([order])
    feature_cols = get_feature_columns(df)
    # 补齐缺失列
    for col in feature_cols:
        if col not in df.columns:
            df[col] = 0
    X = df[feature_cols]
    X_t = preprocessor.transform(X)

    prob = float(model.predict_proba(X_t)[0, 1])
    risk_level = _get_risk_level(prob)
    suggestion = RISK_SUGGESTIONS[risk_level]

    if prob >= 0.5:
        message = "该订单存在取消风险"
    else:
        message = "该订单取消风险较低"

    result = {
        "probability": round(prob, 4),
        "risk_level": risk_level,
        "suggestion": suggestion,
        "message": message,
    }
    return result


def format_prediction(result: dict) -> str:
    """格式化预测输出文本。"""
    lines = [
        f"预测结果：{result['message']}",
        f"取消概率：{result['probability']:.4f}",
        f"风险等级：{result['risk_level']}",
        f"建议措施：{result['suggestion']}",
    ]
    return "\n".join(lines)


def demo_order() -> dict:
    """返回一条用于演示的示例订单。"""
    return {
        "hotel": "City Hotel",
        "lead_time": 120,
        "arrival_date_year": 2017,
        "arrival_date_month": "August",
        "arrival_date_week_number": 32,
        "arrival_date_day_of_month": 15,
        "stays_in_weekend_nights": 1,
        "stays_in_week_nights": 3,
        "adults": 2,
        "children": 1,
        "babies": 0,
        "meal": "BB",
        "country": "PRT",
        "market_segment": "Online TA",
        "distribution_channel": "TA/TO",
        "is_repeated_guest": 0,
        "previous_cancellations": 2,
        "previous_bookings_not_canceled": 0,
        "reserved_room_type": "A",
        "assigned_room_type": "D",
        "booking_changes": 1,
        "deposit_type": "No Deposit",
        "agent": 0,
        "days_in_waiting_list": 0,
        "customer_type": "Transient",
        "adr": 85.0,
        "required_car_parking_spaces": 0,
        "total_of_special_requests": 1,
        "total_stays": 4,
        "total_guests": 3,
        "has_children": 1,
        "has_previous_cancellation": 1,
        "has_special_request": 1,
        "room_changed": 1,
        "is_family": 1,
        "arrival_month_num": 8,
        "is_peak_season": 1,
        "booking_behavior_score": 2,
    }
