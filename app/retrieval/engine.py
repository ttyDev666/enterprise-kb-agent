"""Hybrid retriever with ACL pre-filtering, BM25 + Vector RRF fusion, and parent-chunk expansion."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
from rank_bm25 import BM25Okapi

from app.ingestion.chunker import tokenize_text
from app.llm.client import OpenAICompatClient
from app.storage.db import KnowledgeBaseDB


@dataclass
class RetrievalResult:
    parent_chunks: list[dict[str, Any]]
    mode: str  # "hybrid" | "bm25_only" | "empty"


class HybridRetriever:
    """Retrieves top-K parent chunks using ACL pre-filtering and RRF over BM25 + dense vectors."""

    RRF_K = 60
    MIN_VECTOR_SIMILARITY = 0.28

    def __init__(self, db: KnowledgeBaseDB, llm_client: OpenAICompatClient):
        self.db = db
        self.llm_client = llm_client

    def search(
        self,
        *,
        queries: list[str],
        user_role: str = "all",
        domain: Optional[str] = None,
        include_deprecated: bool = False,
        top_k: int = 5,
    ) -> RetrievalResult:
        # Step 1: Hard ACL + status + domain pre-filtering BEFORE scoring
        candidates = self.db.fetch_authorized_child_chunks(
            user_role=user_role,
            domain=domain,
            include_deprecated=include_deprecated,
        )
        if not candidates:
            return RetrievalResult(parent_chunks=[], mode="empty")

        corpus_tokens = [c["tokens"] or ["__empty__"] for c in candidates]
        bm25 = BM25Okapi(corpus_tokens)

        # Prepare vector matrix for candidates that have embeddings
        vec_indices: list[int] = []
        vec_rows: list[np.ndarray] = []
        for idx, c in enumerate(candidates):
            emb = c.get("embedding")
            if emb is not None and len(emb) > 0:
                norm = float(np.linalg.norm(emb))
                if norm > 0:
                    vec_indices.append(idx)
                    vec_rows.append(emb / norm)

        use_vectors = bool(vec_rows and self.llm_client.embeddings_available)
        query_vectors: Optional[list[list[float]]] = None
        if use_vectors:
            query_vectors = self.llm_client.embed_texts(queries)
            if not query_vectors or len(query_vectors) != len(queries):
                use_vectors = False

        vec_matrix = np.vstack(vec_rows) if use_vectors else None
        mode = "hybrid" if use_vectors else "bm25_only"

        # Aggregate RRF scores per child chunk across all rewritten queries
        child_scores: dict[int, float] = {}

        for q_idx, query in enumerate(queries):
            q_tokens = tokenize_text(query)
            q_token_set = set(q_tokens)

            # --- BM25 ranking (with small-corpus exact-overlap safety) ---
            if q_tokens:
                raw_bm25 = bm25.get_scores(q_tokens)
                lexical_hits: list[tuple[int, float]] = []
                for idx, c in enumerate(candidates):
                    c_tokens = set(c["tokens"])
                    overlap = len(q_token_set & c_tokens)
                    if overlap == 0:
                        continue
                    overlap_ratio = overlap / max(1, len(q_token_set))
                    # Guard against BM25Okapi returning <= 0 IDF on tiny 1-2 doc corpora
                    combined_lex = max(float(raw_bm25[idx]), 0.0) + overlap_ratio * 1.5
                    lexical_hits.append((idx, combined_lex))

                lexical_hits.sort(key=lambda item: item[1], reverse=True)
                for rank, (idx, _score) in enumerate(lexical_hits[:30], start=1):
                    child_scores[idx] = child_scores.get(idx, 0.0) + 1.0 / (self.RRF_K + rank)

            # --- Dense vector ranking ---
            if use_vectors and vec_matrix is not None and query_vectors is not None:
                q_vec = np.asarray(query_vectors[q_idx], dtype=np.float32)
                q_norm = float(np.linalg.norm(q_vec))
                if q_norm > 0 and q_vec.shape[0] == vec_matrix.shape[1]:
                    sims = vec_matrix @ (q_vec / q_norm)
                    vec_hits = [
                        (vec_indices[pos], float(sim))
                        for pos, sim in enumerate(sims)
                        if float(sim) >= self.MIN_VECTOR_SIMILARITY
                    ]
                    vec_hits.sort(key=lambda item: item[1], reverse=True)
                    for rank, (idx, _sim) in enumerate(vec_hits[:30], start=1):
                        # Slight weight boost for semantic vector match
                        child_scores[idx] = child_scores.get(idx, 0.0) + 1.2 / (self.RRF_K + rank)

        if not child_scores:
            return RetrievalResult(parent_chunks=[], mode=mode)

        # Step 2: Aggregate child scores up to Parent Chunks (take best child + small bonus for multi-hit)
        parent_scores: dict[str, float] = {}
        parent_best_snippet: dict[str, str] = {}
        for idx, score in sorted(child_scores.items(), key=lambda kv: kv[1], reverse=True):
            c = candidates[idx]
            pid = c["parent_id"]
            # Prefer active docs slightly over deprecated if include_deprecated=True
            status_multiplier = 1.0 if c["status"] == "active" else 0.85
            adj_score = score * status_multiplier
            if pid not in parent_scores:
                parent_scores[pid] = adj_score
                parent_best_snippet[pid] = c["content"]
            else:
                parent_scores[pid] += adj_score * 0.25

        ranked_parent_ids = [
            pid
            for pid, _ in sorted(parent_scores.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
        ]
        parent_map = self.db.fetch_parent_chunks_by_ids(ranked_parent_ids)

        ordered_parents: list[dict[str, Any]] = []
        for pid in ranked_parent_ids:
            if pid not in parent_map:
                continue
            item = dict(parent_map[pid])
            item["score"] = round(parent_scores[pid], 5)
            item["matched_snippet"] = parent_best_snippet.get(pid, item["content"][:280])
            ordered_parents.append(item)

        return RetrievalResult(parent_chunks=ordered_parents, mode=mode)
