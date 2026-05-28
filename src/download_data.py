"""从 Kaggle 或备用源下载酒店预订数据集。"""

import os
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

import pandas as pd

# Kaggle 不可用时的公开镜像（同源 Hotel Booking Demand 数据集）
FALLBACK_URLS = [
    "https://cdn.jsdelivr.net/gh/aaqibqadeer/Hotel-booking-demand@master/hotel_bookings.csv",
    "https://mirror.ghproxy.com/https://raw.githubusercontent.com/aaqibqadeer/Hotel-booking-demand/master/hotel_bookings.csv",
    "https://raw.githubusercontent.com/aaqibqadeer/Hotel-booking-demand/master/hotel_bookings.csv",
    "https://raw.githubusercontent.com/YashSharma082003/Exploratory-Data-Analysis-of-Hotel-Booking-Dataset/main/hotel_bookings.csv",
]

from src.config import (
    EXPECTED_COLS,
    EXPECTED_ROWS,
    KAGGLE_DATASET,
    PII_COLS,
    RAW_CSV,
    RAW_DIR,
)
from src.utils_logger import log


def _find_csv_in_dir(directory: Path) -> Path | None:
    """在目录中查找 hotel_bookings.csv。"""
    direct = directory / "hotel_bookings.csv"
    if direct.exists():
        return direct
    for p in directory.rglob("hotel_bookings.csv"):
        return p
    return None


def _validate_csv(csv_path: Path) -> dict:
    """校验 CSV 文件规模与列。"""
    df = pd.read_csv(csv_path, nrows=5)
    full_rows = sum(1 for _ in open(csv_path, encoding="utf-8")) - 1
    n_cols = len(df.columns)
    pii_found = [c for c in PII_COLS if c in df.columns]
    return {
        "rows": full_rows,
        "cols": n_cols,
        "pii_found": pii_found,
        "columns": list(df.columns),
    }


def download_hotel_data(force: bool = False) -> Path:
    """
    下载或校验 hotel_bookings.csv。

    若文件已存在且行数接近预期，则跳过下载。
    """
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    if RAW_CSV.exists() and not force and RAW_CSV.stat().st_size > 15_000_000:
        info = _validate_csv(RAW_CSV)
        if abs(info["rows"] - EXPECTED_ROWS) < 5000:
            log(f"数据文件已存在，跳过下载：{RAW_CSV}")
            log(f"现有数据规模：{info['rows']} 行，{info['cols']} 列")
            if info["pii_found"]:
                log(f"警告：检测到 PII 列 {info['pii_found']}，将在预处理阶段删除")
            return RAW_CSV

    log(f"开始从 Kaggle 下载数据集：{KAGGLE_DATASET}")
    kaggle_dir = Path.home() / ".kaggle"
    has_kaggle_creds = (
        (kaggle_dir / "kaggle.json").exists()
        or (kaggle_dir / "access_token").exists()
        or bool(os.environ.get("KAGGLE_API_TOKEN"))
    )
    if has_kaggle_creds:
        cmd = [
            sys.executable, "-m", "kaggle", "datasets", "download",
            "-d", KAGGLE_DATASET,
            "-p", str(RAW_DIR),
            "--unzip",
        ]
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if result.returncode != 0:
                err = result.stderr or result.stdout
                log(f"Kaggle 下载失败，尝试备用源：{err}")
                _download_from_fallback()
            else:
                log("Kaggle 下载成功")
        except FileNotFoundError:
            log("kaggle 模块未安装，使用备用源下载")
            _download_from_fallback()
    else:
        log(
            f"未找到 Kaggle 凭证 ({kaggle_dir})，使用 GitHub 公开镜像下载"
        )
        _download_from_fallback()

    found = _find_csv_in_dir(RAW_DIR)
    if found is None:
        raise FileNotFoundError(f"下载完成但未找到 hotel_bookings.csv，请检查 {RAW_DIR}")

    if found != RAW_CSV:
        shutil.copy2(found, RAW_CSV)
        log(f"已将 {found} 复制到 {RAW_CSV}")

    info = _validate_csv(RAW_CSV)
    log(f"成功下载数据：{RAW_CSV}")
    log(f"原始数据规模：{info['rows']} 行，{info['cols']} 列")
    if info["pii_found"]:
        log(f"警告：检测到 PII 列 {info['pii_found']}，将在预处理阶段删除")
    if abs(info["rows"] - EXPECTED_ROWS) > 5000:
        log(f"警告：行数 {info['rows']} 与预期 {EXPECTED_ROWS} 差异较大")
    if info["cols"] != EXPECTED_COLS:
        log(f"提示：列数 {info['cols']}，标准版通常为 {EXPECTED_COLS} 列")

    return RAW_CSV


def _download_from_fallback() -> None:
    """从公开镜像下载 CSV（支持断点续传与 curl 备用）。"""
    import os

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    last_err = None

    for url in FALLBACK_URLS:
        for attempt in range(1, 4):
            try:
                log(f"尝试备用下载（第{attempt}次）：{url}")
                _download_chunked(url, RAW_CSV)
                info = _validate_csv(RAW_CSV)
                if info["rows"] < 100000:
                    raise ValueError(f"行数不足：{info['rows']}")
                log(f"备用源下载成功：{RAW_CSV}（{info['rows']} 行）")
                return
            except Exception as e:
                last_err = e
                log(f"备用源失败（第{attempt}次）：{e}")
                # 保留部分文件以便下次断点续传

    # 最后尝试 curl 断点续传（保留已有部分）
    try:
        url = FALLBACK_URLS[0]
        log(f"尝试 curl 断点续传：{url}")
        import subprocess
        cmd = [
            "curl.exe", "-L", "-C", "-", "--retry", "5", "--retry-delay", "3",
            "-o", str(RAW_CSV), url,
        ]
        subprocess.run(cmd, check=True, timeout=600)
        info = _validate_csv(RAW_CSV)
        if info["rows"] >= 100000:
            log(f"curl 下载成功：{info['rows']} 行")
            return
    except Exception as e:
        last_err = e
        log(f"curl 下载失败：{e}")

    raise RuntimeError(f"所有下载源均失败，最后错误：{last_err}")


def _download_chunked(url: str, dest: Path, chunk_size: int = 256 * 1024) -> None:
    """分块下载，支持 Range 断点续传。"""
    import os

    dest.parent.mkdir(parents=True, exist_ok=True)
    downloaded = dest.stat().st_size if dest.exists() else 0
    headers = {"User-Agent": "Mozilla/5.0 (hotel-cancel-prediction)"}
    if downloaded > 0:
        headers["Range"] = f"bytes={downloaded}-"

    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=180) as resp:
        mode = "ab" if downloaded > 0 else "wb"
        with open(dest, mode) as f:
            while True:
                chunk = resp.read(chunk_size)
                if not chunk:
                    break
                f.write(chunk)

    if dest.stat().st_size < 10_000_000:
        raise ValueError(f"文件不完整：{dest.stat().st_size} bytes")
