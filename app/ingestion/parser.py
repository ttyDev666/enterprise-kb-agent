"""Parsers for local PDF, Word (.docx), and TXT/Markdown files with structure & table preservation."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional

from docx import Document as DocxDocument
from docx.document import Document as _Document
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph
from pypdf import PdfReader


SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}


@dataclass
class ParsedSection:
    section_title: str
    content: str
    page_num: Optional[int] = None


def _clean_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _parse_pdf(path: Path) -> list[ParsedSection]:
    reader = PdfReader(str(path))
    sections: list[ParsedSection] = []
    current_heading = path.stem

    for idx, page in enumerate(reader.pages, start=1):
        raw = page.extract_text() or ""
        text = _clean_text(raw)
        if not text:
            continue

        # Detect likely heading on first non-empty line
        first_line = text.split("\n", 1)[0].strip()
        if 2 <= len(first_line) <= 60 and not first_line.endswith(("。", ".", "；", ";")):
            current_heading = first_line

        sections.append(
            ParsedSection(
                section_title=current_heading,
                content=text,
                page_num=idx,
            )
        )
    return sections


def _iter_docx_blocks(parent: _Document) -> Iterator[Paragraph | Table]:
    """Yield Word paragraphs and tables in exact document body order."""
    body = parent.element.body
    for child in body.iterchildren():
        if isinstance(child, CT_P):
            yield Paragraph(child, parent)
        elif isinstance(child, CT_Tbl):
            yield Table(child, parent)


def _table_to_markdown(table: Table) -> str:
    rows: list[list[str]] = []
    for row in table.rows:
        cells = [" ".join(cell.text.split()) for cell in row.cells]
        if any(cells):
            rows.append(cells)
    if not rows:
        return ""

    col_count = max(len(r) for r in rows)
    normalized = [r + [""] * (col_count - len(r)) for r in rows]
    header = "| " + " | ".join(normalized[0]) + " |"
    divider = "| " + " | ".join("---" for _ in range(col_count)) + " |"
    body_lines = ["| " + " | ".join(r) + " |" for r in normalized[1:]]
    return "\n".join([header, divider, *body_lines])


def _parse_docx(path: Path) -> list[ParsedSection]:
    doc = DocxDocument(str(path))
    sections: list[ParsedSection] = []
    current_heading = path.stem
    buffer: list[str] = []

    def flush() -> None:
        nonlocal buffer
        text = _clean_text("\n\n".join(buffer))
        if text:
            sections.append(ParsedSection(section_title=current_heading, content=text, page_num=None))
        buffer = []

    for block in _iter_docx_blocks(doc):
        if isinstance(block, Paragraph):
            text = block.text.strip()
            if not text:
                continue
            style_name = (block.style.name if block.style else "").lower()
            if "heading" in style_name or style_name.startswith("标题"):
                flush()
                current_heading = text
                buffer.append(f"## {text}")
            else:
                buffer.append(text)
        elif isinstance(block, Table):
            md_table = _table_to_markdown(block)
            if md_table:
                buffer.append(md_table)

    flush()
    return sections


def _read_text_with_fallback(path: Path) -> str:
    raw = path.read_bytes()
    for encoding in ("utf-8-sig", "utf-8", "gb18030", "gbk"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def _parse_text(path: Path) -> list[ParsedSection]:
    content = _clean_text(_read_text_with_fallback(path))
    if not content:
        return []

    sections: list[ParsedSection] = []
    current_heading = path.stem
    buffer: list[str] = []

    heading_pattern = re.compile(r"^(#{1,4})\s+(.+)$")
    cn_heading_pattern = re.compile(r"^(第[一二三四五六七八九十0-9]+[章节条]|[一二三四五六七八九十]+、|\d+\.\s+)\s*(.{1,50})$")

    def flush() -> None:
        nonlocal buffer
        text = _clean_text("\n".join(buffer))
        if text:
            sections.append(ParsedSection(section_title=current_heading, content=text, page_num=None))
        buffer = []

    for line in content.split("\n"):
        stripped = line.strip()
        md_match = heading_pattern.match(stripped)
        cn_match = cn_heading_pattern.match(stripped) if not md_match and len(stripped) <= 60 else None

        if md_match:
            flush()
            current_heading = md_match.group(2).strip()
            buffer.append(stripped)
        elif cn_match and not stripped.endswith(("。", ".", "；")):
            flush()
            current_heading = stripped
            buffer.append(stripped)
        else:
            buffer.append(line)

    flush()
    return sections


def parse_document(path: Path) -> tuple[str, list[ParsedSection]]:
    """Parse a local file into structured sections and return `(file_type, sections)`."""
    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{ext}'. Supported types: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )

    if ext == ".pdf":
        sections = _parse_pdf(path)
    elif ext == ".docx":
        sections = _parse_docx(path)
    else:
        sections = _parse_text(path)

    if not sections:
        raise ValueError(f"No readable text extracted from '{path.name}'.")

    return ext.lstrip("."), sections
