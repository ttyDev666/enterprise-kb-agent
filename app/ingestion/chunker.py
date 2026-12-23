"""Parent-Child chunking and Chinese+English business-term tokenizer."""

from __future__ import annotations

import re
from typing import Any

import jieba

from app.ingestion.parser import ParsedSection

# Suppress noisy jieba initialization logs in test/CLI output
jieba.setLogLevel(jieba.logging.WARNING)

_CODE_OR_TERM_RE = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_+\-./]{1,}")
_STOPWORDS = {
    "的", "了", "和", "是", "在", "与", "及", "或", "对", "为", "以", "由", "将", "被",
    "有", "不", "也", "都", "就", "而", "但", "并", "等", "这", "那", "个", "中", "上",
    "下", "请", "吗", "呢", "啊", "吧", "the", "and", "for", "with", "that", "this",
}


def tokenize_text(text: str) -> list[str]:
    """Tokenize mixed Chinese + English/code text for BM25 retrieval.

    Preserves technical tokens such as error codes (`ERR_4012`), `T+1`, `v2.0`,
    and combines them with jieba search-mode Chinese segmentation.
    """
    if not text:
        return []

    lowered = text.lower()
    tokens: list[str] = []

    # 1. Preserve technical codes, identifiers, and T+N / version expressions
    for match in _CODE_OR_TERM_RE.findall(lowered):
        if match not in _STOPWORDS:
            tokens.append(match)

    # 2. Chinese + general search-mode segmentation
    for tok in jieba.cut_for_search(lowered):
        clean = tok.strip()
        if not clean or clean in _STOPWORDS:
            continue
        if len(clean) == 1 and not ("\u4e00" <= clean <= "\u9fff"):
            continue
        tokens.append(clean)

    return tokens


def _split_text_blocks(text: str, max_chars: int, overlap: int = 0) -> list[str]:
    """Split text cleanly along paragraph/sentence boundaries with optional overlap."""
    text = text.strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]

    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks: list[str] = []
    current = ""

    for para in paragraphs:
        if len(para) > max_chars:
            if current:
                chunks.append(current)
                current = ""
            # Hard window split on sentence boundary when a single paragraph/table is huge
            start = 0
            step = max(1, max_chars - overlap)
            while start < len(para):
                end = min(len(para), start + max_chars)
                piece = para[start:end].strip()
                if piece:
                    chunks.append(piece)
                if end >= len(para):
                    break
                start += step
            continue

        candidate = f"{current}\n\n{para}" if current else para
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                chunks.append(current)
            if overlap > 0 and current:
                tail = current[-overlap:]
                current = f"{tail}\n{para}"
                if len(current) > max_chars:
                    current = para
            else:
                current = para

    if current:
        chunks.append(current)
    return chunks


def build_parent_child_chunks(
    sections: list[ParsedSection],
    *,
    parent_size: int = 1200,
    child_size: int = 350,
    child_overlap: int = 60,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Create parent chunks (for rich LLM context) and child chunks (for sharp retrieval)."""
    parents: list[dict[str, Any]] = []
    children: list[dict[str, Any]] = []

    parent_idx = 0
    child_idx = 0

    for sec in sections:
        parent_texts = _split_text_blocks(sec.content, max_chars=parent_size, overlap=100)
        for p_text in parent_texts:
            parents.append(
                {
                    "chunk_index": parent_idx,
                    "section_title": sec.section_title,
                    "page_num": sec.page_num,
                    "content": p_text,
                }
            )

            child_texts = _split_text_blocks(
                p_text, max_chars=child_size, overlap=child_overlap
            )
            for c_text in child_texts:
                # Include section title in indexed tokens so heading matches boost recall
                indexed_text = f"{sec.section_title}\n{c_text}" if sec.section_title else c_text
                children.append(
                    {
                        "parent_chunk_index": parent_idx,
                        "chunk_index": child_idx,
                        "content": c_text,
                        "tokens": tokenize_text(indexed_text),
                    }
                )
                child_idx += 1

            parent_idx += 1

    return parents, children
