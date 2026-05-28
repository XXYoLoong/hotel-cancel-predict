#!/usr/bin/env python
"""单独生成商业计划书 Markdown 并导出 Word（图片嵌入）。"""

import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

from src.config import LOG_FILE
from src.generate_business_plan import generate_business_plan_and_docx
from src.utils_logger import setup_logger

if __name__ == "__main__":
    setup_logger(LOG_FILE)
    md, docx = generate_business_plan_and_docx()
    print(f"Markdown: {md}")
    if docx:
        print(f"Word: {docx}")
    else:
        print("Word 未生成，请执行: pip install python-docx")
