"""项目配置：路径、常量、模型参数。"""

from pathlib import Path

# 项目根目录（工作区根）
BASE_DIR = Path(__file__).resolve().parent.parent

# 根目录便携查看：扁平复制图表与报告（由 export_view 同步）
EXPORT_VIEW_DIR = BASE_DIR / "成果汇总"

# 数据路径
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
RAW_CSV = RAW_DIR / "hotel_bookings.csv"
TRAIN_CSV = PROCESSED_DIR / "train.csv"
TEST_CSV = PROCESSED_DIR / "test.csv"
FEATURE_COLUMNS_JSON = PROCESSED_DIR / "feature_columns.json"

# 输出路径
OUTPUTS_DIR = BASE_DIR / "outputs"
LOGS_DIR = OUTPUTS_DIR / "logs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
REPORTS_DIR = OUTPUTS_DIR / "reports"
MODELS_DIR = OUTPUTS_DIR / "models"

LOG_FILE = LOGS_DIR / "running_log.txt"
DATA_PROFILE_REPORT = REPORTS_DIR / "data_profile_report.csv"
MISSING_VALUE_REPORT = REPORTS_DIR / "missing_value_report.csv"
MODEL_METRICS_JSON = REPORTS_DIR / "model_metrics.json"
CLASSIFICATION_REPORT_TXT = REPORTS_DIR / "classification_report.txt"
PROJECT_SUMMARY_MD = REPORTS_DIR / "project_summary.md"
BUSINESS_PLAN_MD = REPORTS_DIR / "business_plan.md"
BUSINESS_PLAN_DOCX = REPORTS_DIR / "business_plan.docx"

MODEL_PATH = MODELS_DIR / "hotel_cancel_model.pkl"
PREPROCESSOR_PATH = MODELS_DIR / "preprocessor.pkl"
MODEL_INFO_JSON = MODELS_DIR / "model_info.json"

# 目标与划分
TARGET = "is_canceled"
RANDOM_STATE = 42
TEST_SIZE = 0.3
EXPECTED_ROWS = 119390
EXPECTED_COLS = 32

# Kaggle 数据集
KAGGLE_DATASET = "jessemostipak/hotel-booking-demand"

# 必须删除的列
LEAK_COLS = ["reservation_status", "reservation_status_date"]
DROP_COLS = ["company"]
PII_COLS = ["name", "email", "phone-number", "phone_number", "credit_card"]

# 月份映射
MONTH_MAP = {
    "January": 1, "February": 2, "March": 3, "April": 4,
    "May": 5, "June": 6, "July": 7, "August": 8,
    "September": 9, "October": 10, "November": 11, "December": 12,
}

# 推荐保留的原始+工程特征列（不含目标）
FEATURE_COLS = [
    "hotel", "lead_time", "arrival_date_year", "arrival_date_month",
    "arrival_date_week_number", "arrival_date_day_of_month",
    "stays_in_weekend_nights", "stays_in_week_nights",
    "adults", "children", "babies", "meal", "country",
    "market_segment", "distribution_channel", "is_repeated_guest",
    "previous_cancellations", "previous_bookings_not_canceled",
    "reserved_room_type", "assigned_room_type", "booking_changes",
    "deposit_type", "agent", "days_in_waiting_list", "customer_type",
    "adr", "required_car_parking_spaces", "total_of_special_requests",
    "total_stays", "total_guests", "has_children",
    "has_previous_cancellation", "has_special_request", "room_changed",
    "is_family", "arrival_month_num", "is_peak_season",
    "booking_behavior_score",
]

# 主模型参数
LGBM_PARAMS = {
    "n_estimators": 300,
    "learning_rate": 0.05,
    "max_depth": -1,
    "num_leaves": 31,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "random_state": RANDOM_STATE,
    "class_weight": "balanced",
    "verbose": -1,
}

XGB_PARAMS = {
    "n_estimators": 300,
    "learning_rate": 0.05,
    "max_depth": 6,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "eval_metric": "logloss",
    "random_state": RANDOM_STATE,
    "use_label_encoder": False,
}

# 风险等级阈值
RISK_THRESHOLDS = {
    "low": (0.0, 0.30),
    "medium": (0.30, 0.70),
    "high": (0.70, 1.00),
}

RISK_SUGGESTIONS = {
    "低风险": "正常接待，无需额外干预。",
    "中风险": "建议发送短信或站内消息确认入住意愿。",
    "高风险": "建议人工电话回访，并结合房源情况进行超售管控。",
}

# 检测主模型类型
MAIN_MODEL_TYPE = "lightgbm"
MAIN_MODEL_FALLBACK_REASON = None

try:
    import lightgbm  # noqa: F401
except ImportError:
    try:
        import xgboost  # noqa: F401
        MAIN_MODEL_TYPE = "xgboost"
        MAIN_MODEL_FALLBACK_REASON = "LightGBM 未安装，使用 XGBoost 作为主模型。"
    except ImportError:
        MAIN_MODEL_TYPE = "random_forest"
        MAIN_MODEL_FALLBACK_REASON = (
            "LightGBM 与 XGBoost 均未安装，使用 RandomForest 作为主模型。"
        )
