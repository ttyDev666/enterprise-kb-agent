"""End-to-end automated tests for Enterprise KB Agent MVP."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import pytest
from docx import Document as DocxDocument
from fastapi.testclient import TestClient

from app.config import Settings
from app.ingestion.chunker import tokenize_text
from app.ingestion.parser import parse_document
from app.llm.client import OpenAICompatClient
from app.main import create_app


class FakeLLMClient(OpenAICompatClient):
    """Deterministic test double for OpenAI-compatible chat & embeddings APIs."""

    def __init__(self, settings: Settings, *, enable_chat: bool = True, enable_embeddings: bool = False):
        self.settings = settings
        self._enable_chat = enable_chat
        self._enable_embeddings = enable_embeddings
        self._chat_client = None
        self._embed_client = None

    @property
    def chat_available(self) -> bool:
        return self._enable_chat

    @property
    def embeddings_available(self) -> bool:
        return self._enable_embeddings

    def embed_texts(self, texts: list[str], batch_size: int = 32) -> Optional[list[list[float]]]:
        if not self._enable_embeddings:
            return None
        # Deterministic 4-dim orthogonal semantic vectors for testing hybrid RRF
        vectors: list[list[float]] = []
        for t in texts:
            v = [
                1.0 if ("退款" in t or "大B" in t or "ERR_4012" in t or "订单" in t) else 0.0,
                1.0 if ("清分" in t or "T+1" in t or "挂账" in t or "备付金" in t) else 0.0,
                1.0 if ("报销" in t or "住宿" in t or "发票" in t or "出差" in t) else 0.0,
                1.0 if ("食堂" in t or "红烧肉" in t) else 0.0,
            ]
            if not any(v):
                v = [0.1, 0.1, 0.1, 0.0]
            vectors.append(v)
        return vectors

    def rewrite_queries(self, question: str, glossary_context: str = "") -> list[str]:
        queries = [question]
        if "大B" in question or "KA" in question:
            queries.append("大B客户 退款 绿色通道 时效")
        return queries

    def generate_grounded_answer(
        self,
        *,
        question: str,
        context_blocks: list[dict[str, Any]],
        glossary_context: str = "",
    ) -> dict[str, Any]:
        # Simulate conflict detection when two different versions appear in context
        versions = {c["version"] for c in context_blocks}
        has_conflict = len(versions) > 1 and "冲突" in question
        return {
            "answer": f"根据知识库文档 [1]，针对「{question}」的规则已命中（共 {len(context_blocks)} 条上下文）。",
            "confidence": "high",
            "has_conflict": has_conflict,
            "conflict_note": "检测到多个版本文档口径不一致，请以最新版本为准。" if has_conflict else None,
            "cited_indices": [1],
        }


def _create_minimal_pdf(path: Path, text: str) -> None:
    """Create a minimal valid single-page PDF containing ASCII text for pypdf parsing tests."""
    safe_text = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream = f"BT /F1 12 Tf 50 750 Td ({safe_text}) Tj ET".encode("latin-1")

    objects = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>\nendobj\n",
        f"4 0 obj\n<< /Length {len(stream)} >>\nstream\n".encode("latin-1")
        + stream
        + b"\nendstream\nendobj\n",
        b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
    ]

    pdf = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objects:
        offsets.append(len(pdf))
        pdf.extend(obj)

    xref_pos = len(pdf)
    pdf.extend(f"xref\n0 {len(objects) + 1}\n".encode("latin-1"))
    pdf.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        pdf.extend(f"{off:010d} 00000 n \n".encode("latin-1"))

    pdf.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode(
            "latin-1"
        )
    )
    path.write_bytes(bytes(pdf))


def test_parse_docx_preserves_headings_and_tables(tmp_path: Path) -> None:
    docx_path = tmp_path / "rules.docx"
    doc = DocxDocument()
    doc.add_heading("退款审批规则", level=1)
    doc.add_paragraph("单笔退款超过 20000 元需要财务总监审批。")
    table = doc.add_table(rows=2, cols=2)
    table.rows[0].cells[0].text = "错误码"
    table.rows[0].cells[1].text = "处理动作"
    table.rows[1].cells[0].text = "ERR_4012"
    table.rows[1].cells[1].text = "财务调拨备付金后重试"
    doc.save(str(docx_path))

    file_type, sections = parse_document(docx_path)
    assert file_type == "docx"
    assert len(sections) == 1
    assert sections[0].section_title == "退款审批规则"
    assert "| 错误码 | 处理动作 |" in sections[0].content
    assert "ERR_4012" in sections[0].content


def test_parse_pdf_and_gbk_txt(tmp_path: Path) -> None:
    pdf_path = tmp_path / "sla.pdf"
    _create_minimal_pdf(pdf_path, "Order Refund SLA ERR_4012 T+1 Settlement")
    ftype, sections = parse_document(pdf_path)
    assert ftype == "pdf"
    assert sections[0].page_num == 1
    assert "ERR_4012" in sections[0].content

    txt_path = tmp_path / "gbk_doc.txt"
    txt_path.write_bytes("一、测试标题\n这是 GBK 编码的企业内部规章制度。".encode("gb18030"))
    ftype_txt, sections_txt = parse_document(txt_path)
    assert ftype_txt == "txt"
    assert any("企业内部规章制度" in s.content for s in sections_txt)


def test_tokenizer_preserves_error_codes_and_chinese() -> None:
    tokens = tokenize_text("退款触发 ERR_4012 并且影响 T+1清分 批次")
    assert "err_4012" in tokens
    assert "t+1" in tokens
    assert "退款" in tokens


def test_end_to_end_acl_hybrid_glossary_refusal_and_feedback(tmp_path: Path) -> None:
    settings = Settings(data_dir=str(tmp_path / "data"), llm_api_key="")
    fake_llm = FakeLLMClient(settings, enable_chat=True, enable_embeddings=True)
    app = create_app(settings=settings, llm_client=fake_llm)
    client = TestClient(app)

    # 1. Seed sample docs (includes public order doc + finance-only T+1 doc)
    seed_resp = client.post("/api/demo/seed")
    assert seed_resp.status_code == 200
    assert seed_resp.json()["loaded_docs"] == 3

    # 2. Verify duplicate upload protection (HTTP 409)
    dup_resp = client.post(
        "/api/documents/upload",
        files={"file": ("dup.txt", Path("sample_docs/employee_reimbursement_policy.txt").read_bytes(), "text/plain")},
        data={"domain": "行政人事", "version": "v1.1", "owner": "王芳", "allowed_roles": "all"},
    )
    assert dup_resp.status_code == 409

    # 3. Verify ACL pre-filtering: role='all' CANNOT see finance-only T+1 settlement doc
    ask_normal = client.post(
        "/api/ask",
        json={"question": "T+1清分在什么时间执行？有哪些挂账拦截条件？", "user_role": "all"},
    )
    assert ask_normal.status_code == 200
    data_normal = ask_normal.json()
    for cite in data_normal["citations"]:
        assert cite["filename"] != "finance_settlement_t1.md"

    # 4. Role='finance' CAN retrieve finance_settlement_t1.md in hybrid mode with glossary match
    ask_finance = client.post(
        "/api/ask",
        json={"question": "T+1清分在什么时间执行？有哪些拦截条件？", "user_role": "finance"},
    )
    assert ask_finance.status_code == 200
    data_fin = ask_finance.json()
    assert data_fin["retrieval_mode"] == "hybrid"
    assert data_fin["confidence"] == "high"
    assert any(t["term"] == "T+1清分" for t in data_fin["matched_terms"])
    assert any(c["filename"] == "finance_settlement_t1.md" for c in data_fin["citations"])

    # 5. Unrelated question triggers graceful no_answer refusal and logs into Knowledge Gaps
    ask_unrelated = client.post(
        "/api/ask",
        json={"question": "今天食堂中午有没有红烧肉？", "user_role": "all"},
    )
    assert ask_unrelated.status_code == 200
    data_gap = ask_unrelated.json()
    assert data_gap["confidence"] == "no_answer"
    assert data_gap["citations"] == []

    # 6. Negative feedback records into Knowledge Gap queue
    fb_resp = client.post(
        f"/api/qa-logs/{data_fin['log_id']}/feedback",
        json={"rating": -1, "note": "需要补充节假日调休的具体规则"},
    )
    assert fb_resp.status_code == 200

    gaps = client.get("/api/qa-logs?gaps_only=true").json()
    gap_ids = {g["id"] for g in gaps}
    assert data_gap["log_id"] in gap_ids
    assert data_fin["log_id"] in gap_ids

    # 7. Deprecating a document excludes it from default retrieval
    docs = client.get("/api/documents").json()
    reimb_doc = next(d for d in docs if d["filename"] == "employee_reimbursement_policy.txt")
    patch_resp = client.patch(f"/api/documents/{reimb_doc['id']}", json={"status": "deprecated"})
    assert patch_resp.status_code == 200
    assert patch_resp.json()["status"] == "deprecated"

    ask_after_dep_global = client.post(
        "/api/ask",
        json={"question": "一线城市出差住宿报销上限是多少元？", "user_role": "all"},
    )
    assert all(
        c["filename"] != "employee_reimbursement_policy.txt"
        for c in ask_after_dep_global.json()["citations"]
    )

    ask_after_dep_domain = client.post(
        "/api/ask",
        json={"question": "一线城市出差住宿报销上限是多少元？", "user_role": "all", "domain": "行政人事"},
    )
    assert ask_after_dep_domain.json()["confidence"] == "no_answer"

    # Including deprecated explicitly brings it back
    ask_inc_dep = client.post(
        "/api/ask",
        json={
            "question": "一线城市出差住宿报销上限是多少元？",
            "user_role": "all",
            "domain": "行政人事",
            "include_deprecated": True,
        },
    )
    assert ask_inc_dep.json()["confidence"] == "high"
    assert any(c["filename"] == "employee_reimbursement_policy.txt" for c in ask_inc_dep.json()["citations"])


def test_bm25_fallback_and_no_api_key_extractive_mode(tmp_path: Path) -> None:
    """Verify the app works out-of-the-box even before the user fills in LLM_API_KEY."""
    settings = Settings(data_dir=str(tmp_path / "data"), llm_api_key="", embedding_model="")
    app = create_app(settings=settings)
    client = TestClient(app)

    client.post("/api/demo/seed")
    resp = client.post(
        "/api/ask",
        json={"question": "退款触发 ERR_4012 怎么处理？", "user_role": "all"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["retrieval_mode"] == "bm25_only"
    assert body["confidence"] == "medium"
    assert len(body["citations"]) >= 1
    assert "LLM_API_KEY" in body["answer"]


def test_sqlite_wal_mode_and_bounded_retrieval_cache(tmp_path: Path) -> None:
    """Verify SQLite WAL mode is enabled and retrieval cache hits, invalidates, and enforces LRU bounds."""
    settings = Settings(
        data_dir=str(tmp_path / "data"),
        llm_api_key="",
        retrieval_cache_max_entries=2,
    )
    app = create_app(settings=settings)
    client = TestClient(app)

    # 1. Verify SQLite WAL mode is active
    status = client.get("/api/status").json()
    assert status["sqlite_journal_mode"] == "wal"

    client.post("/api/demo/seed")
    retriever = app.state.retriever

    # 2. Repeated query in same scope -> 1st miss, 2nd served purely from memory cache
    client.post("/api/ask", json={"question": "大B客户退款流程是什么？", "user_role": "all"})
    stats_after_1 = retriever.cache_stats()
    assert stats_after_1["misses"] == 1
    assert stats_after_1["hits"] == 0
    assert stats_after_1["entries"] == 1

    client.post("/api/ask", json={"question": "ERR_4012 怎么处理？", "user_role": "all"})
    stats_after_2 = retriever.cache_stats()
    assert stats_after_2["misses"] == 1
    assert stats_after_2["hits"] == 1

    # 3. Query 2 more distinct scopes -> LRU cap strictly holds at max_entries=2
    client.post("/api/ask", json={"question": "T+1清分时间？", "user_role": "finance"})
    client.post("/api/ask", json={"question": "报销标准？", "user_role": "admin"})
    stats_bounded = retriever.cache_stats()
    assert stats_bounded["entries"] == 2

    # 4. Mutating a document bumps DB index_version and auto-invalidates stale cache
    docs = client.get("/api/documents").json()
    target_doc = docs[0]
    prev_version = app.state.db.index_version
    client.patch(f"/api/documents/{target_doc['id']}", json={"version": "v2.1"})
    assert app.state.db.index_version == prev_version + 1

    misses_before = retriever.cache_stats()["misses"]
    client.post("/api/ask", json={"question": "大B客户退款流程是什么？", "user_role": "all"})
    stats_after_mut = retriever.cache_stats()
    assert stats_after_mut["misses"] == misses_before + 1
    assert stats_after_mut["entries"] == 1

