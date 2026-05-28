"""验证 Word 导出是否仍含未转换的 ** 标记。"""
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

from src.config import BUSINESS_PLAN_DOCX, BUSINESS_PLAN_MD
from src.md_to_docx import export_markdown_to_docx

export_markdown_to_docx(BUSINESS_PLAN_MD, BUSINESS_PLAN_DOCX)

from docx import Document

d = Document(str(BUSINESS_PLAN_DOCX))
bad = [p.text for p in d.paragraphs if "**" in p.text]
print("paragraphs with literal **:", len(bad))
if bad:
    for t in bad[:5]:
        print(" ", t[:100])
else:
    print("OK: no literal ** in paragraphs")
bold_runs = sum(1 for p in d.paragraphs for r in p.runs if r.bold)
print("bold runs:", bold_runs)
