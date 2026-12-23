"""Enterprise Knowledge Base Agent: glossary expansion -> query rewrite -> hybrid ACL search -> grounded citations & gap logging."""

from __future__ import annotations

from typing import Any

from app.config import Settings
from app.llm.client import OpenAICompatClient
from app.models import AskRequest, AskResponse, Citation, MatchedTerm
from app.retrieval.engine import HybridRetriever
from app.storage.db import KnowledgeBaseDB


class EnterpriseKBAgent:
    def __init__(
        self,
        settings: Settings,
        db: KnowledgeBaseDB,
        llm_client: OpenAICompatClient,
        retriever: HybridRetriever,
    ):
        self.settings = settings
        self.db = db
        self.llm_client = llm_client
        self.retriever = retriever

    def _match_glossary(self, question: str) -> list[MatchedTerm]:
        """Match enterprise jargon/aliases mentioned in the user's question."""
        q_lower = question.lower()
        terms = self.db.list_glossary()
        matched: list[MatchedTerm] = []
        for item in terms:
            candidates = [item["term"], *item["aliases"]]
            if any(c and c.lower() in q_lower for c in candidates):
                matched.append(
                    MatchedTerm(
                        term=item["term"],
                        aliases=item["aliases"],
                        definition=item["definition"],
                        domain=item["domain"],
                    )
                )
        return matched

    @staticmethod
    def _format_glossary_context(matched_terms: list[MatchedTerm]) -> str:
        if not matched_terms:
            return ""
        lines = []
        for t in matched_terms:
            alias_str = f"（别名：{' / '.join(t.aliases)}）" if t.aliases else ""
            lines.append(f"- {t.term}{alias_str} [{t.domain}]：{t.definition}")
        return "\n".join(lines)

    @staticmethod
    def _build_citations(
        parent_chunks: list[dict[str, Any]],
        cited_indices: list[int] | None = None,
    ) -> list[Citation]:
        citations: list[Citation] = []
        for idx, ctx in enumerate(parent_chunks, start=1):
            if cited_indices is not None and cited_indices and idx not in cited_indices:
                continue
            snippet = ctx.get("matched_snippet") or ctx["content"][:280]
            citations.append(
                Citation(
                    index=idx,
                    doc_id=ctx["doc_id"],
                    filename=ctx["filename"],
                    domain=ctx["domain"],
                    version=ctx["version"],
                    status=ctx["status"],
                    owner=ctx["owner"],
                    updated_at=ctx["updated_at"],
                    section_title=ctx["section_title"],
                    page_num=ctx.get("page_num"),
                    score=ctx["score"],
                    snippet=snippet[:360],
                )
            )
        return citations

    def ask(self, req: AskRequest) -> AskResponse:
        # 1. Glossary matching
        matched_terms = self._match_glossary(req.question)
        glossary_context = self._format_glossary_context(matched_terms)

        # 2. Query rewriting / glossary expansion
        if self.llm_client.chat_available:
            rewritten_queries = self.llm_client.rewrite_queries(req.question, glossary_context)
        else:
            rewritten_queries = [req.question]
            if matched_terms:
                extra = " ".join(
                    f"{t.term} {' '.join(t.aliases)} {t.definition[:40]}" for t in matched_terms
                )
                rewritten_queries.append(f"{req.question} {extra}")

        # 3. Hybrid retrieval with hard ACL pre-filtering
        top_k = req.top_k or self.settings.top_k_parents
        retrieval = self.retriever.search(
            queries=rewritten_queries,
            user_role=req.user_role,
            domain=req.domain,
            include_deprecated=req.include_deprecated,
            top_k=top_k,
        )

        # 4. Relevance gate -> Graceful Refusal + Knowledge Gap logging
        top_score = retrieval.parent_chunks[0]["score"] if retrieval.parent_chunks else 0.0
        if not retrieval.parent_chunks or top_score < self.settings.min_relevance_score:
            suggested_owners = self.db.get_suggested_owners(req.domain)
            owner_hint = (
                f"\n\n建议联系对应业务负责人确认并补录文档：**{'、'.join(suggested_owners)}**。"
                if suggested_owners
                else "\n\n建议在「知识库管理」中补充相关业务文档，或在「术语表」中补充内部缩写定义。"
            )
            answer = (
                "当前知识库（在你的访问权限范围内）未检索到与该问题直接相关的权威文档，为避免误导，暂不给出猜测性结论。"
                + owner_hint
            )
            log_id = self.db.create_qa_log(
                question=req.question,
                rewritten_queries=rewritten_queries,
                user_role=req.user_role,
                domain_filter=req.domain,
                answer=answer,
                citations=[],
                confidence="no_answer",
                has_conflict=False,
            )
            return AskResponse(
                log_id=log_id,
                question=req.question,
                rewritten_queries=rewritten_queries,
                matched_terms=matched_terms,
                retrieval_mode=retrieval.mode,
                answer=answer,
                confidence="no_answer",
                has_conflict=False,
                conflict_note=None,
                suggested_owners=suggested_owners,
                citations=[],
            )

        # 5. Extractive preview fallback if LLM_API_KEY is not configured yet
        if not self.llm_client.chat_available:
            citations = self._build_citations(retrieval.parent_chunks)
            lines = [
                "⚠️ 当前未配置 `LLM_API_KEY`，已为你执行**权限过滤后的混合检索**并展示最相关的原文片段（在 `.env` 填入 API Key 即可开启大模型综合总结与冲突检测）：\n"
            ]
            for c in citations:
                lines.append(f"**[{c.index}] {c.filename} · {c.section_title} ({c.version})**\n> {c.snippet}\n")
            answer = "\n".join(lines)
            log_id = self.db.create_qa_log(
                question=req.question,
                rewritten_queries=rewritten_queries,
                user_role=req.user_role,
                domain_filter=req.domain,
                answer=answer,
                citations=[c.model_dump() for c in citations],
                confidence="medium",
                has_conflict=False,
            )
            return AskResponse(
                log_id=log_id,
                question=req.question,
                rewritten_queries=rewritten_queries,
                matched_terms=matched_terms,
                retrieval_mode=retrieval.mode,
                answer=answer,
                confidence="medium",
                has_conflict=False,
                conflict_note=None,
                suggested_owners=[],
                citations=citations,
            )

        # 6. Grounded LLM generation with strict citations & conflict check
        gen = self.llm_client.generate_grounded_answer(
            question=req.question,
            context_blocks=retrieval.parent_chunks,
            glossary_context=glossary_context,
        )

        # Keep cited chunks, or fallback to all retrieved chunks if model omitted indices on valid answer
        citations = self._build_citations(
            retrieval.parent_chunks,
            cited_indices=gen["cited_indices"] if gen["confidence"] != "no_answer" else [],
        )
        if not citations and gen["confidence"] != "no_answer":
            citations = self._build_citations(retrieval.parent_chunks)

        suggested_owners: list[str] = []
        if gen["confidence"] == "no_answer":
            suggested_owners = self.db.get_suggested_owners(req.domain)

        log_id = self.db.create_qa_log(
            question=req.question,
            rewritten_queries=rewritten_queries,
            user_role=req.user_role,
            domain_filter=req.domain,
            answer=gen["answer"],
            citations=[c.model_dump() for c in citations],
            confidence=gen["confidence"],
            has_conflict=gen["has_conflict"],
        )

        return AskResponse(
            log_id=log_id,
            question=req.question,
            rewritten_queries=rewritten_queries,
            matched_terms=matched_terms,
            retrieval_mode=retrieval.mode,
            answer=gen["answer"],
            confidence=gen["confidence"],
            has_conflict=gen["has_conflict"],
            conflict_note=gen["conflict_note"],
            suggested_owners=suggested_owners,
            citations=citations,
        )
