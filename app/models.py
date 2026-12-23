"""Shared Pydantic request/response schemas and internal domain models."""

from __future__ import annotations

from typing import Literal, Optional
from pydantic import BaseModel, Field


DocumentStatus = Literal["active", "deprecated"]
ConfidenceLevel = Literal["high", "medium", "low", "no_answer"]


class DocumentOut(BaseModel):
    id: str
    filename: str
    file_type: str
    domain: str
    version: str
    status: DocumentStatus
    owner: str
    allowed_roles: list[str]
    parent_chunk_count: int = 0
    child_chunk_count: int = 0
    has_embeddings: bool = False
    created_at: str
    updated_at: str


class DocumentUpdateRequest(BaseModel):
    domain: Optional[str] = None
    version: Optional[str] = None
    status: Optional[DocumentStatus] = None
    owner: Optional[str] = None
    allowed_roles: Optional[list[str]] = None


class GlossaryCreateRequest(BaseModel):
    term: str = Field(..., min_length=1, max_length=120)
    aliases: list[str] = Field(default_factory=list)
    definition: str = Field(..., min_length=1, max_length=2000)
    domain: str = Field(default="通用", max_length=80)
    owner: str = Field(default="未指定", max_length=80)


class GlossaryOut(BaseModel):
    id: str
    term: str
    aliases: list[str]
    definition: str
    domain: str
    owner: str
    updated_at: str


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    user_role: str = Field(default="all", description="Caller role used for ACL pre-filtering.")
    domain: Optional[str] = Field(default=None, description="Optional business domain filter.")
    include_deprecated: bool = Field(default=False, description="Whether to include deprecated docs.")
    top_k: Optional[int] = Field(default=None, ge=1, le=12)


class Citation(BaseModel):
    index: int
    doc_id: str
    filename: str
    domain: str
    version: str
    status: DocumentStatus
    owner: str
    updated_at: str
    section_title: str
    page_num: Optional[int] = None
    score: float
    snippet: str


class MatchedTerm(BaseModel):
    term: str
    aliases: list[str]
    definition: str
    domain: str


class AskResponse(BaseModel):
    log_id: str
    question: str
    rewritten_queries: list[str]
    matched_terms: list[MatchedTerm]
    retrieval_mode: str
    answer: str
    confidence: ConfidenceLevel
    has_conflict: bool
    conflict_note: Optional[str] = None
    suggested_owners: list[str] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)


class FeedbackRequest(BaseModel):
    rating: Literal[1, -1]
    note: str = Field(default="", max_length=1000)


class QALogOut(BaseModel):
    id: str
    question: str
    user_role: str
    domain_filter: Optional[str]
    answer: str
    confidence: ConfidenceLevel
    has_conflict: bool
    feedback: Optional[int]
    feedback_note: str
    created_at: str
    citation_count: int


class SystemStatusOut(BaseModel):
    llm_enabled: bool
    llm_model: str
    llm_base_url: str
    embeddings_enabled: bool
    embedding_model: str
    document_count: int
    active_document_count: int
    glossary_count: int
    qa_total_count: int
    knowledge_gap_count: int
    domains: list[str]
    roles: list[str]
    sqlite_journal_mode: str = "wal"
    cache_entries: int = 0
    cache_hits: int = 0
