"""运行日志工具。"""

from datetime import datetime
from pathlib import Path

_log_file: Path | None = None


def setup_logger(log_path: Path) -> None:
    """初始化日志文件路径，并写入启动标记。"""
    global _log_file
    log_path.parent.mkdir(parents=True, exist_ok=True)
    _log_file = log_path
    log("项目启动：酒店订单取消预测模型")


def log(message: str) -> None:
    """追加写入 running_log.txt。"""
    if _log_file is None:
        raise RuntimeError("请先调用 setup_logger() 初始化日志。")
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{timestamp}] {message}\n"
    with open(_log_file, "a", encoding="utf-8") as f:
        f.write(line)


def get_log_path() -> Path:
    """返回当前日志文件路径。"""
    if _log_file is None:
        raise RuntimeError("日志未初始化。")
    return _log_file
