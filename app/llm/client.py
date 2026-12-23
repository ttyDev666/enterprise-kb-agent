"""OpenAI-compatible LLM & Embedding client supporting DeepSeek, Qwen, OpenAI, SiliconFlow, etc."""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Optional

from openai import OpenAI

from app.config import Settings

logger = logging.getLogger(__name__)


def _extract_json_object(raw: str) -> Optional[dict[str, Any]]:
    """Robustly extract a JSON object from model output (handles ```json fences)."""
    text = raw.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fence:
        text = fence.group(1)
    else:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end > start:
            text = text[start : end + 1]
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        return None


class OpenAICompatClient:
    """Wrapper over OpenAI-compatible Chat and Embeddings APIs with independent endpoints."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self._chat_client: Optional[OpenAI] = None
        self._embed_client: Optional[OpenAI] = None

        if settings.llm_enabled:
            self._chat_client = OpenAI(
                api_key=settings.llm_api_key,
                base_url=settings.llm_base_url,
                timeout=60.0,
            )

        if settings.embeddings_enabled:
            self._embed_client = OpenAI(
                api_key=settings.effective_embedding_api_key,
                base_url=settings.effective_embedding_base_url,
                timeout=60.0,
            )

    @property
    def chat_available(self) -> bool:
        return self._chat_client is not None

    @property
    def embeddings_available(self) -> bool:
        return self._embed_client is not None

    def embed_texts(self, texts: list[str], batch_size: int = 32) -> Optional[list[list[float]]]:
        """Compute dense vectors in batches; returns None cleanly if embeddings are not configured or fail."""
        if not self._embed_client or not texts:
            return None
        vectors: list[list[float]] = []
        try:
            for i in range(0, len(texts), batch_size):
                batch = [t[:2000] for t in texts[i : i + batch_size]]
                resp = self._embed_client.embeddings.create(
                    model=self.settings.embedding_model,
                    input=batch,
                )
                ordered = sorted(resp.data, key=lambda item: item.index)
                vectors.extend(item.embedding for item in ordered)
            return vectors
        except Exception as exc:
            logger.warning("Embedding API call failed; falling back to BM25-only mode: %s", exc)
            return None

    def rewrite_queries(self, question: str, glossary_context: str = "") -> list[str]:
        """Expand business jargon and decompose complex questions into 1-3 focused search queries."""
        if not self._chat_client or not self.settings.enable_query_rewrite:
            return [question]

        system_prompt = (
            "你是企业知识库检索引擎的查询优化器。"
            "请结合提供的企业业务术语表，将用户的业务问题改写为 1 到 3 条更适合检索的精准查询词。"
            "规则：\n"
            "1. 保留原始核心问题。\n"
            "2. 如果涉及内部术语缩写或复合业务条件，拆分成子查询。\n"
            "3. 严格返回 JSON 对象：{\"queries\": [\"查询1\", \"查询2\"]}，不要输出多余说明。"
        )
        user_content = f"用户问题：{question}"
        if glossary_context:
            user_content += f"\n\n命中企业术语表：\n{glossary_context}"

        try:
            resp = self._chat_client.chat.completions.create(
                model=self.settings.llm_model,
                temperature=0.0,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_content},
                ],
            )
            raw = resp.choices[0].message.content or ""
            parsed = _extract_json_object(raw)
            if parsed and isinstance(parsed.get("queries"), list):
                queries = [str(q).strip() for q in parsed["queries"] if str(q).strip()]
                if queries:
                    # Always ensure original question is included
                    if question not in queries:
                        queries.insert(0, question)
                    return queries[:4]
        except Exception as exc:
            logger.warning("Query rewrite failed; using original question: %s", exc)

        return [question]

    def generate_grounded_answer(
        self,
        *,
        question: str,
        context_blocks: list[dict[str, Any]],
        glossary_context: str = "",
    ) -> dict[str, Any]:
        """Generate an evidence-grounded answer with inline citations and conflict detection."""
        if not self._chat_client:
            raise RuntimeError("Chat LLM is not configured.")

        formatted_evidence = []
        for idx, ctx in enumerate(context_blocks, start=1):
            page_info = f" | 第{ctx['page_num']}页" if ctx.get("page_num") else ""
            formatted_evidence.append(
                f"=== 证据 [{idx}] ===\n"
                f"文档：{ctx['filename']} (版本:{ctx['version']} | 状态:{ctx['status']} | 业务域:{ctx['domain']} | 负责人:{ctx['owner']} | 更新时间:{ctx['updated_at']}{page_info})\n"
                f"章节：{ctx['section_title']}\n"
                f"正文：\n{ctx['content']}"
            )

        evidence_text = "\n\n".join(formatted_evidence)
        glossary_section = f"\n\n【企业标准术语表】\n{glossary_context}" if glossary_context else ""

        system_prompt = (
            "你是严谨的企业业务逻辑专家助手。请严格根据给定的【检索证据】与【企业标准术语表】回答员工问题。\n"
            "必须遵守以下红线规则：\n"
            "1. 只能基于提供的证据作答，禁止编造未出现的规则、数字、流程或系统字段。\n"
            "2. 在每个关键结论后使用方括号标注对应证据编号，例如 [1] 或 [1][2]。\n"
            "3. 如果多份证据之间存在口径/规则冲突（例如旧版与新版规则不一致），以最新版本/生效文档为准，"
            "同时必须将 has_conflict 设为 true，并在 conflict_note 中简明说明冲突点。\n"
            "4. 如果提供的证据不足以回答该问题，请将 confidence 设为 \"no_answer\"，并在 answer 中坦诚告知缺少相关依据，切勿强行猜测。\n"
            "5. 严格返回 JSON 对象，字段如下：\n"
            "{\n"
            '  "answer": "结构清晰、带 [1] 引用标注的中文回答（支持 Markdown）",\n'
            '  "confidence": "high | medium | low | no_answer",\n'
            '  "has_conflict": false,\n'
            '  "conflict_note": "无冲突填 null，有冲突简述差异",\n'
            '  "cited_indices": [1, 2]\n'
            "}"
        )

        user_prompt = (
            f"【员工问题】\n{question}\n"
            f"{glossary_section}\n\n"
            f"【检索证据】\n{evidence_text}"
        )

        resp = self._chat_client.chat.completions.create(
            model=self.settings.llm_model,
            temperature=self.settings.llm_temperature,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        raw = (resp.choices[0].message.content or "").strip()
        parsed = _extract_json_object(raw)

        if not parsed:
            # Safe fallback if provider ignored JSON formatting
            return {
                "answer": raw or "未能生成有效回答，请重试。",
                "confidence": "medium",
                "has_conflict": False,
                "conflict_note": None,
                "cited_indices": list(range(1, len(context_blocks) + 1)),
            }

        confidence = parsed.get("confidence", "medium")
        if confidence not in {"high", "medium", "low", "no_answer"}:
            confidence = "medium"

        cited = parsed.get("cited_indices")
        if not isinstance(cited, list):
            cited = list(range(1, len(context_blocks) + 1))
        else:
            cited = [
                int(i)
                for i in cited
                if isinstance(i, (int, float, str))
                and str(i).isdigit()
                and 1 <= int(i) <= len(context_blocks)
            ]

        return {
            "answer": str(parsed.get("answer") or raw),
            "confidence": confidence,
            "has_conflict": bool(parsed.get("has_conflict", False)),
            "conflict_note": parsed.get("conflict_note") or None,
            "cited_indices": cited,
        }
