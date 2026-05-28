"""将 outputs 中的图表与报告扁平复制到根目录「成果汇总」。"""

import shutil
from pathlib import Path

from src.config import EXPORT_VIEW_DIR, FIGURES_DIR, REPORTS_DIR
from src.utils_logger import log

_REPORT_SUFFIXES = {".md", ".csv", ".json", ".txt", ".docx"}


def _safe_copy(src: Path, dest: Path) -> bool:
    """复制文件；目标被占用时跳过并记录警告，不中断主流程。"""
    try:
        shutil.copy2(src, dest)
        return True
    except PermissionError:
        log(
            f"警告：无法更新 成果汇总/{dest.name}（文件正被其他程序占用，"
            f"请关闭 Excel/Word 后重新运行或手动复制）"
        )
        return False
    except OSError as e:
        log(f"警告：复制 {dest.name} 失败：{e}")
        return False


def _safe_unlink(path: Path) -> None:
    try:
        path.unlink()
    except (PermissionError, OSError):
        pass


def sync_export_view() -> Path:
    """
    将图表与报告扁平复制到成果汇总（覆盖更新，不因单个文件占用而失败）。
    """
    EXPORT_VIEW_DIR.mkdir(parents=True, exist_ok=True)
    expected_names: set[str] = set()
    copied = 0
    skipped = 0

    if FIGURES_DIR.is_dir():
        for png in sorted(FIGURES_DIR.glob("*.png")):
            dest = EXPORT_VIEW_DIR / png.name
            expected_names.add(dest.name)
            if _safe_copy(png, dest):
                copied += 1
            else:
                skipped += 1

    if REPORTS_DIR.is_dir():
        for report in sorted(REPORTS_DIR.iterdir()):
            if report.is_file() and report.suffix.lower() in _REPORT_SUFFIXES:
                dest = EXPORT_VIEW_DIR / report.name
                expected_names.add(dest.name)
                if _safe_copy(report, dest):
                    copied += 1
                else:
                    skipped += 1

    for old in EXPORT_VIEW_DIR.iterdir():
        if old.is_file() and old.name not in expected_names:
            _safe_unlink(old)

    msg = f"成果汇总已同步至：{EXPORT_VIEW_DIR}（成功 {copied} 个"
    if skipped:
        msg += f"，跳过 {skipped} 个（文件占用）"
    msg += "）"
    log(msg)
    return EXPORT_VIEW_DIR
