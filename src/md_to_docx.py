"""将项目 Markdown 转为 Word：正确把 ** 转为加粗，表格/代码块/图片完整渲染。"""

from __future__ import annotations

import re
from pathlib import Path

from docx import Document
from docx.enum.text import WD_PARAGRAPH_ALIGNMENT
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from docx.text.paragraph import Paragraph

_IMG_RE = re.compile(r"!\[([^\]]*)\]\(([^)]+)\)")


def _set_run_font(
    run,
    name: str = "宋体",
    size: int = 11,
    bold: bool = False,
    italic: bool = False,
    code: bool = False,
) -> None:
    run.bold = bold
    run.italic = italic
    run.font.size = Pt(size)
    if code:
        run.font.name = "Consolas"
        run.font.color.rgb = RGBColor(0x33, 0x33, 0x33)
    else:
        run.font.name = name
        run._element.rPr.rFonts.set(qn("w:eastAsia"), name)


def _append_inline_markdown(paragraph: Paragraph, text: str) -> None:
    """
    将一行中的 Markdown 内联标记转为 Word 格式：
    - **文字** → 加粗（不保留星号）
    - `代码`   → 等宽字体
  - *文字*   → 斜体
    """
    i = 0
    n = len(text)
    while i < n:
        # 粗体 **...**
        if text.startswith("**", i):
            end = text.find("**", i + 2)
            if end != -1:
                content = text[i + 2 : end]
                if content:
                    run = paragraph.add_run(content)
                    _set_run_font(run, bold=True)
                i = end + 2
                continue

        # 行内代码 `...`
        if text[i] == "`":
            end = text.find("`", i + 1)
            if end != -1:
                content = text[i + 1 : end]
                run = paragraph.add_run(content)
                _set_run_font(run, code=True, size=10)
                i = end + 1
                continue

        # 斜体 *...*（排除 **）
        if text[i] == "*" and not text.startswith("**", i):
            end = text.find("*", i + 1)
            if end != -1 and not text.startswith("**", end):
                content = text[i + 1 : end]
                if content:
                    run = paragraph.add_run(content)
                    _set_run_font(run, italic=True)
                i = end + 1
                continue

        # 普通文本：直到下一个标记
        next_i = n
        for pos in range(i + 1, n):
            if text[pos] == "`" or text[pos] == "*":
                next_i = pos
                break
        run = paragraph.add_run(text[i:next_i])
        _set_run_font(run)
        i = next_i


def add_rich_paragraph(doc: Document, text: str, *, style: str | None = None) -> None:
    text = text.strip()
    if not text:
        return
    p = doc.add_paragraph(style=style)
    _append_inline_markdown(p, text)


def _parse_table_row(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def _is_table_separator(line: str) -> bool:
    s = line.strip().replace("|", "").replace(":", "").replace("-", "")
    return len(s) == 0 and "|" in line


def _fill_table_cell(cell, cell_text: str) -> None:
    cell.text = ""
    p = cell.paragraphs[0]
    _append_inline_markdown(p, cell_text)


def add_markdown_table(doc: Document, rows: list[list[str]]) -> None:
    if not rows:
        return
    ncols = max(len(r) for r in rows)
    table = doc.add_table(rows=len(rows), cols=ncols)
    table.style = "Table Grid"
    for i, row in enumerate(rows):
        for j in range(ncols):
            cell_text = row[j] if j < len(row) else ""
            _fill_table_cell(table.rows[i].cells[j], cell_text)


def _add_heading(doc: Document, text: str, level: int) -> None:
    style_map = {0: "Title", 1: "Heading 1", 2: "Heading 2", 3: "Heading 3"}
    p = doc.add_paragraph(style=style_map.get(level, "Heading 1"))
    _append_inline_markdown(p, text)


def export_markdown_to_docx(md_path: Path, docx_path: Path) -> Path:
    base_dir = md_path.parent.resolve()
    doc = Document()
    normal = doc.styles["Normal"]
    normal.font.name = "宋体"
    normal.font.size = Pt(11)
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")

    lines = md_path.read_text(encoding="utf-8").splitlines()
    i = 0
    in_code = False
    code_buf: list[str] = []
    table_buf: list[list[str]] = []

    def flush_table() -> None:
        nonlocal table_buf
        if table_buf:
            add_markdown_table(doc, table_buf)
            table_buf = []

    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        if stripped.startswith("```"):
            flush_table()
            if in_code:
                p = doc.add_paragraph()
                p.paragraph_format.left_indent = Inches(0.25)
                run = p.add_run("\n".join(code_buf))
                _set_run_font(run, name="Consolas", size=9, code=True)
                code_buf = []
                in_code = False
            else:
                in_code = True
            i += 1
            continue

        if in_code:
            code_buf.append(line)
            i += 1
            continue

        if stripped.startswith("|") and "|" in stripped[1:]:
            if _is_table_separator(stripped):
                i += 1
                continue
            table_buf.append(_parse_table_row(stripped))
            i += 1
            continue
        flush_table()

        if stripped.startswith("# "):
            _add_heading(doc, stripped[2:].strip(), 0)
        elif stripped.startswith("## "):
            _add_heading(doc, stripped[3:].strip(), 1)
        elif stripped.startswith("### "):
            _add_heading(doc, stripped[4:].strip(), 2)
        elif stripped.startswith("#### "):
            _add_heading(doc, stripped[5:].strip(), 3)
        elif _IMG_RE.match(stripped):
            m = _IMG_RE.match(stripped)
            alt, rel = m.group(1), m.group(2)
            img_path = (base_dir / rel).resolve()
            if img_path.exists():
                try:
                    doc.add_picture(str(img_path), width=Inches(5.8))
                    doc.paragraphs[-1].alignment = WD_PARAGRAPH_ALIGNMENT.CENTER
                    cap = doc.add_paragraph()
                    cap.alignment = WD_PARAGRAPH_ALIGNMENT.CENTER
                    run = cap.add_run(alt)
                    _set_run_font(run, italic=True, size=10)
                except Exception as e:
                    add_rich_paragraph(doc, f"（图片未能嵌入：{img_path.name}，{e}）")
            else:
                add_rich_paragraph(doc, f"（图片文件缺失：{rel}）")
        elif stripped in ("---", "***", "___"):
            p = doc.add_paragraph()
            run = p.add_run("—" * 32)
            _set_run_font(run, size=10)
        elif stripped:
            add_rich_paragraph(doc, stripped)

        i += 1

    flush_table()
    docx_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(docx_path))
    return docx_path
