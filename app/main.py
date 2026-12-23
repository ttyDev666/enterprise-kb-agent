"""FastAPI entrypoint serving REST APIs and the embedded Enterprise KB Web UI."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.agent.rag_agent import EnterpriseKBAgent
from app.config import Settings, get_settings
from app.ingestion.pipeline import DuplicateDocumentError, IngestionPipeline
from app.llm.client import OpenAICompatClient
from app.models import (
    AskRequest,
    AskResponse,
    DocumentOut,
    DocumentUpdateRequest,
    FeedbackRequest,
    GlossaryCreateRequest,
    GlossaryOut,
    QALogOut,
    SystemStatusOut,
)
from app.retrieval.engine import HybridRetriever
from app.storage.db import KnowledgeBaseDB

STATIC_DIR = Path(__file__).parent / "static"
SAMPLE_DOCS_DIR = Path(__file__).resolve().parent.parent / "sample_docs"


def create_app(
    settings: Optional[Settings] = None,
    llm_client: Optional[OpenAICompatClient] = None,
) -> FastAPI:
    cfg = settings or get_settings()
    db = KnowledgeBaseDB(cfg.db_path)
    client = llm_client or OpenAICompatClient(cfg)
    pipeline = IngestionPipeline(cfg, db, client)
    retriever = HybridRetriever(
        db,
        client,
        max_cache_entries=cfg.retrieval_cache_max_entries,
        max_cache_chunks=cfg.retrieval_cache_max_chunks,
    )
    agent = EnterpriseKBAgent(cfg, db, client, retriever)

    app = FastAPI(
        title="Enterprise KB Agent MVP",
        version="0.1.0",
        description="企业知识库智能问答系统 MVP（支持 PDF/Word/TXT、混合检索、ACL 权限过滤、术语表、引用溯源与盲区运营）",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Expose components on app.state for testing / extensions
    app.state.settings = cfg
    app.state.db = db
    app.state.llm_client = client
    app.state.pipeline = pipeline
    app.state.retriever = retriever
    app.state.agent = agent

    # ------------------------------------------------------------------
    # System Status & Health
    # ------------------------------------------------------------------
    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/status", response_model=SystemStatusOut)
    def system_status() -> SystemStatusOut:
        stats = db.get_system_stats()
        cache = retriever.cache_stats()
        return SystemStatusOut(
            llm_enabled=client.chat_available,
            llm_model=cfg.llm_model,
            llm_base_url=cfg.llm_base_url,
            embeddings_enabled=client.embeddings_available,
            embedding_model=cfg.embedding_model,
            sqlite_journal_mode=db.get_journal_mode(),
            cache_entries=cache["entries"],
            cache_hits=cache["hits"],
            **stats,
        )

    # ------------------------------------------------------------------
    # Documents Management
    # ------------------------------------------------------------------
    @app.get("/api/documents", response_model=list[DocumentOut])
    def list_documents(
        domain: Optional[str] = Query(default=None),
        status: Optional[str] = Query(default=None),
    ) -> list[DocumentOut]:
        return [DocumentOut(**d) for d in db.list_documents(domain=domain, status=status)]

    @app.post("/api/documents/upload", response_model=DocumentOut)
    async def upload_document(
        file: UploadFile = File(...),
        domain: str = Form(default="通用"),
        version: str = Form(default="v1.0"),
        status: str = Form(default="active"),
        owner: str = Form(default="未指定"),
        allowed_roles: str = Form(default="all"),
    ) -> DocumentOut:
        if not file.filename:
            raise HTTPException(status_code=400, detail="缺少文件名。")
        if status not in {"active", "deprecated"}:
            raise HTTPException(status_code=400, detail="status 必须为 active 或 deprecated。")

        raw = await file.read()
        roles = [r.strip() for r in allowed_roles.split(",") if r.strip()] or ["all"]
        try:
            doc = pipeline.ingest_bytes(
                filename=file.filename,
                content=raw,
                domain=domain,
                version=version,
                status=status,
                owner=owner,
                allowed_roles=roles,
            )
            return DocumentOut(**doc)
        except DuplicateDocumentError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.patch("/api/documents/{doc_id}", response_model=DocumentOut)
    def update_document(doc_id: str, payload: DocumentUpdateRequest) -> DocumentOut:
        updated = db.update_document(doc_id, payload.model_dump(exclude_none=True))
        if not updated:
            raise HTTPException(status_code=404, detail="文档不存在。")
        return DocumentOut(**updated)

    @app.delete("/api/documents/{doc_id}")
    def delete_document(doc_id: str) -> dict[str, bool]:
        ok = pipeline.delete_document(doc_id)
        if not ok:
            raise HTTPException(status_code=404, detail="文档不存在。")
        return {"deleted": True}

    # ------------------------------------------------------------------
    # Glossary Management
    # ------------------------------------------------------------------
    @app.get("/api/glossary", response_model=list[GlossaryOut])
    def list_glossary(domain: Optional[str] = Query(default=None)) -> list[GlossaryOut]:
        return [GlossaryOut(**g) for g in db.list_glossary(domain=domain)]

    @app.post("/api/glossary", response_model=GlossaryOut)
    def upsert_glossary(payload: GlossaryCreateRequest) -> GlossaryOut:
        term = db.upsert_glossary_term(
            term=payload.term,
            aliases=payload.aliases,
            definition=payload.definition,
            domain=payload.domain,
            owner=payload.owner,
        )
        return GlossaryOut(**term)

    @app.delete("/api/glossary/{term_id}")
    def delete_glossary(term_id: str) -> dict[str, bool]:
        if not db.delete_glossary_term(term_id):
            raise HTTPException(status_code=404, detail="术语不存在。")
        return {"deleted": True}

    # ------------------------------------------------------------------
    # Q&A & Feedback / Knowledge Gaps
    # ------------------------------------------------------------------
    @app.post("/api/ask", response_model=AskResponse)
    def ask_question(payload: AskRequest) -> AskResponse:
        return agent.ask(payload)

    @app.post("/api/qa-logs/{log_id}/feedback")
    def submit_feedback(log_id: str, payload: FeedbackRequest) -> dict[str, bool]:
        if not db.record_feedback(log_id, payload.rating, payload.note):
            raise HTTPException(status_code=404, detail="问答记录不存在。")
        return {"saved": True}

    @app.get("/api/qa-logs", response_model=list[QALogOut])
    def list_qa_logs(
        gaps_only: bool = Query(default=False),
        limit: int = Query(default=50, ge=1, le=200),
    ) -> list[QALogOut]:
        return [QALogOut(**row) for row in db.list_qa_logs(gaps_only=gaps_only, limit=limit)]

    # ------------------------------------------------------------------
    # One-click Sample Data Seeder (for instant MVP walkthrough)
    # ------------------------------------------------------------------
    @app.post("/api/demo/seed")
    def seed_demo_data() -> dict[str, int]:
        """Load built-in sample enterprise docs and business glossary for immediate testing."""
        sample_specs = [
            ("order_refund_rules_v2.md", "订单与售后", "v2.0", "active", "张敏(订单产品)", ["all"]),
            ("finance_settlement_t1.md", "财务结算", "v1.4", "active", "李强(财务系统)", ["finance", "admin"]),
            ("employee_reimbursement_policy.txt", "行政人事", "v1.1", "active", "王芳(行政部)", ["all"]),
        ]
        loaded_docs = 0
        for fname, domain, version, status, owner, roles in sample_specs:
            path = SAMPLE_DOCS_DIR / fname
            if not path.exists():
                continue
            try:
                pipeline.ingest_file(
                    path,
                    domain=domain,
                    version=version,
                    status=status,
                    owner=owner,
                    allowed_roles=roles,
                )
                loaded_docs += 1
            except DuplicateDocumentError:
                continue

        sample_terms = [
            ("大B客户", ["KA客户", "大客户", "企业协议户"], "年签约金额 >= 50万元且签署年度框架协议的企业客户，享有专属退款绿色通道与月结账期。", "订单与售后", "张敏(订单产品)"),
            ("T+1清分", ["次日清分", "T+1结算"], "交易日（T日）23:59前完成支付且无风控冻结的订单，在次日（T+1日）10:00自动进入资金清分批次。", "财务结算", "李强(财务系统)"),
            ("ERR_4012", ["4012错误", "渠道余额不足"], "支付网关返回码 ERR_4012，表示退款目标原渠道结算户备付金余额不足，需财务手动调拨后触发重推。", "财务结算", "李强(财务系统)"),
        ]
        for term, aliases, definition, domain, owner in sample_terms:
            db.upsert_glossary_term(
                term=term, aliases=aliases, definition=definition, domain=domain, owner=owner
            )

        return {"loaded_docs": loaded_docs, "glossary_terms": len(sample_terms)}

    # ------------------------------------------------------------------
    # Static Frontend UI
    # ------------------------------------------------------------------
    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

        @app.get("/")
        def index() -> FileResponse:
            return FileResponse(STATIC_DIR / "index.html")

    return app


app = create_app()
