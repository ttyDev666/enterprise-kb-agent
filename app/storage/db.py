"""Embedded SQLite persistence layer for documents, chunks, glossary, and Q&A audit logs."""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Optional

import numpy as np


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _serialize_vector(vec: Optional[list[float]]) -> Optional[bytes]:
    if not vec:
        return None
    return np.asarray(vec, dtype=np.float32).tobytes()


def _deserialize_vector(blob: Optional[bytes]) -> Optional[np.ndarray]:
    if not blob:
        return None
    return np.frombuffer(blob, dtype=np.float32)


def role_has_access(user_role: str, allowed_roles: list[str]) -> bool:
    """Return True if a caller with `user_role` is authorized under document ACL."""
    normalized_user = (user_role or "all").strip().lower()
    normalized_acl = {r.strip().lower() for r in allowed_roles if r.strip()}
    if not normalized_acl or "all" in normalized_acl:
        return True
    if normalized_user == "admin":
        return True
    return normalized_user in normalized_acl


class KnowledgeBaseDB:
    """Thread-safe SQLite store (WAL mode) supporting ACL-filtered retrieval and governance metadata."""

    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._version_lock = threading.Lock()
        self._index_version = 0
        self._init_schema()

    @property
    def index_version(self) -> int:
        with self._version_lock:
            return self._index_version

    def _bump_index_version(self) -> None:
        with self._version_lock:
            self._index_version += 1

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA busy_timeout = 5000;")
        conn.execute("PRAGMA synchronous = NORMAL;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            # Enable WAL mode for concurrent reads/writes and lower SSD write amplification
            conn.execute("PRAGMA journal_mode = WAL;")
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    file_hash TEXT NOT NULL,
                    file_type TEXT NOT NULL,
                    stored_path TEXT NOT NULL,
                    domain TEXT NOT NULL DEFAULT '通用',
                    version TEXT NOT NULL DEFAULT 'v1.0',
                    status TEXT NOT NULL DEFAULT 'active',
                    owner TEXT NOT NULL DEFAULT '未指定',
                    allowed_roles TEXT NOT NULL DEFAULT '["all"]',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS parent_chunks (
                    id TEXT PRIMARY KEY,
                    doc_id TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    section_title TEXT NOT NULL DEFAULT '',
                    page_num INTEGER,
                    content TEXT NOT NULL,
                    FOREIGN KEY (doc_id) REFERENCES documents(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS child_chunks (
                    id TEXT PRIMARY KEY,
                    parent_id TEXT NOT NULL,
                    doc_id TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    content TEXT NOT NULL,
                    tokens TEXT NOT NULL,
                    embedding BLOB,
                    FOREIGN KEY (parent_id) REFERENCES parent_chunks(id) ON DELETE CASCADE,
                    FOREIGN KEY (doc_id) REFERENCES documents(id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_parent_doc ON parent_chunks(doc_id);
                CREATE INDEX IF NOT EXISTS idx_child_doc ON child_chunks(doc_id);
                CREATE INDEX IF NOT EXISTS idx_child_parent ON child_chunks(parent_id);

                CREATE TABLE IF NOT EXISTS glossary (
                    id TEXT PRIMARY KEY,
                    term TEXT NOT NULL UNIQUE,
                    aliases TEXT NOT NULL DEFAULT '[]',
                    definition TEXT NOT NULL,
                    domain TEXT NOT NULL DEFAULT '通用',
                    owner TEXT NOT NULL DEFAULT '未指定',
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS qa_logs (
                    id TEXT PRIMARY KEY,
                    question TEXT NOT NULL,
                    rewritten_queries TEXT NOT NULL DEFAULT '[]',
                    user_role TEXT NOT NULL DEFAULT 'all',
                    domain_filter TEXT,
                    answer TEXT NOT NULL,
                    citations TEXT NOT NULL DEFAULT '[]',
                    confidence TEXT NOT NULL,
                    has_conflict INTEGER NOT NULL DEFAULT 0,
                    feedback INTEGER,
                    feedback_note TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL
                );
                """
            )

    # ------------------------------------------------------------------
    # Documents & Chunks
    # ------------------------------------------------------------------
    def find_document_by_hash(self, file_hash: str) -> Optional[dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE file_hash = ? LIMIT 1",
                (file_hash,),
            ).fetchone()
            return self._row_to_doc(conn, row) if row else None

    def save_document_with_chunks(
        self,
        *,
        filename: str,
        file_hash: str,
        file_type: str,
        stored_path: str,
        domain: str,
        version: str,
        status: str,
        owner: str,
        allowed_roles: list[str],
        parents: list[dict[str, Any]],
        children: list[dict[str, Any]],
    ) -> dict[str, Any]:
        doc_id = uuid.uuid4().hex[:12]
        now = utc_now_iso()
        clean_roles = [r.strip() for r in allowed_roles if r.strip()] or ["all"]

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO documents (
                    id, filename, file_hash, file_type, stored_path,
                    domain, version, status, owner, allowed_roles,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    doc_id,
                    filename,
                    file_hash,
                    file_type,
                    stored_path,
                    domain.strip() or "通用",
                    version.strip() or "v1.0",
                    status,
                    owner.strip() or "未指定",
                    json.dumps(clean_roles, ensure_ascii=False),
                    now,
                    now,
                ),
            )

            parent_id_map: dict[int, str] = {}
            for p in parents:
                pid = uuid.uuid4().hex[:14]
                parent_id_map[p["chunk_index"]] = pid
                conn.execute(
                    """
                    INSERT INTO parent_chunks (id, doc_id, chunk_index, section_title, page_num, content)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        pid,
                        doc_id,
                        p["chunk_index"],
                        p.get("section_title", ""),
                        p.get("page_num"),
                        p["content"],
                    ),
                )

            for c in children:
                cid = uuid.uuid4().hex[:14]
                pid = parent_id_map[c["parent_chunk_index"]]
                conn.execute(
                    """
                    INSERT INTO child_chunks (id, parent_id, doc_id, chunk_index, content, tokens, embedding)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        cid,
                        pid,
                        doc_id,
                        c["chunk_index"],
                        c["content"],
                        json.dumps(c["tokens"], ensure_ascii=False),
                        _serialize_vector(c.get("embedding")),
                    ),
                )

            row = conn.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone()
            doc = self._row_to_doc(conn, row)
        self._bump_index_version()
        return doc

    def _row_to_doc(self, conn: sqlite3.Connection, row: sqlite3.Row) -> dict[str, Any]:
        doc_id = row["id"]
        parent_cnt = conn.execute(
            "SELECT COUNT(*) FROM parent_chunks WHERE doc_id = ?", (doc_id,)
        ).fetchone()[0]
        child_cnt = conn.execute(
            "SELECT COUNT(*) FROM child_chunks WHERE doc_id = ?", (doc_id,)
        ).fetchone()[0]
        emb_cnt = conn.execute(
            "SELECT COUNT(*) FROM child_chunks WHERE doc_id = ? AND embedding IS NOT NULL",
            (doc_id,),
        ).fetchone()[0]
        return {
            "id": doc_id,
            "filename": row["filename"],
            "file_type": row["file_type"],
            "stored_path": row["stored_path"],
            "domain": row["domain"],
            "version": row["version"],
            "status": row["status"],
            "owner": row["owner"],
            "allowed_roles": json.loads(row["allowed_roles"]),
            "parent_chunk_count": parent_cnt,
            "child_chunk_count": child_cnt,
            "has_embeddings": emb_cnt > 0,
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def list_documents(
        self,
        *,
        domain: Optional[str] = None,
        status: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if domain:
            clauses.append("domain = ?")
            params.append(domain)
        if status:
            clauses.append("status = ?")
            params.append(status)

        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM documents {where} ORDER BY updated_at DESC",
                params,
            ).fetchall()
            return [self._row_to_doc(conn, r) for r in rows]

    def get_document(self, doc_id: str) -> Optional[dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone()
            return self._row_to_doc(conn, row) if row else None

    def update_document(self, doc_id: str, updates: dict[str, Any]) -> Optional[dict[str, Any]]:
        allowed_fields = {"domain", "version", "status", "owner", "allowed_roles"}
        set_parts: list[str] = []
        params: list[Any] = []
        for k, v in updates.items():
            if k not in allowed_fields or v is None:
                continue
            if k == "allowed_roles":
                v = json.dumps([r.strip() for r in v if r.strip()] or ["all"], ensure_ascii=False)
            set_parts.append(f"{k} = ?")
            params.append(v)

        if not set_parts:
            return self.get_document(doc_id)

        set_parts.append("updated_at = ?")
        params.append(utc_now_iso())
        params.append(doc_id)

        with self._connect() as conn:
            cur = conn.execute(
                f"UPDATE documents SET {', '.join(set_parts)} WHERE id = ?",
                params,
            )
            if cur.rowcount == 0:
                return None
            row = conn.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone()
            doc = self._row_to_doc(conn, row)
        self._bump_index_version()
        return doc

    def delete_document(self, doc_id: str) -> Optional[str]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT stored_path FROM documents WHERE id = ?", (doc_id,)
            ).fetchone()
            if not row:
                return None
            stored_path = row["stored_path"]
            conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
        self._bump_index_version()
        return stored_path

    def get_journal_mode(self) -> str:
        with self._connect() as conn:
            row = conn.execute("PRAGMA journal_mode;").fetchone()
            return str(row[0]).lower() if row else "unknown"

    def fetch_authorized_child_chunks(
        self,
        *,
        user_role: str,
        domain: Optional[str] = None,
        include_deprecated: bool = False,
    ) -> list[dict[str, Any]]:
        """ACL & status pre-filtering BEFORE any retrieval scoring occurs."""
        clauses: list[str] = []
        params: list[Any] = []
        if not include_deprecated:
            clauses.append("d.status = 'active'")
        if domain:
            clauses.append("d.domain = ?")
            params.append(domain)

        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"""
            SELECT
                c.id AS child_id,
                c.parent_id,
                c.doc_id,
                c.content AS child_content,
                c.tokens,
                c.embedding,
                d.filename,
                d.domain,
                d.version,
                d.status,
                d.owner,
                d.allowed_roles,
                d.updated_at
            FROM child_chunks c
            JOIN documents d ON d.id = c.doc_id
            {where}
        """
        results: list[dict[str, Any]] = []
        with self._connect() as conn:
            for row in conn.execute(sql, params):
                allowed = json.loads(row["allowed_roles"])
                if not role_has_access(user_role, allowed):
                    continue
                results.append(
                    {
                        "child_id": row["child_id"],
                        "parent_id": row["parent_id"],
                        "doc_id": row["doc_id"],
                        "content": row["child_content"],
                        "tokens": json.loads(row["tokens"]),
                        "embedding": _deserialize_vector(row["embedding"]),
                        "filename": row["filename"],
                        "domain": row["domain"],
                        "version": row["version"],
                        "status": row["status"],
                        "owner": row["owner"],
                        "updated_at": row["updated_at"],
                    }
                )
        return results

    def fetch_parent_chunks_by_ids(self, parent_ids: list[str]) -> dict[str, dict[str, Any]]:
        if not parent_ids:
            return {}
        placeholders = ",".join("?" for _ in parent_ids)
        sql = f"""
            SELECT
                p.id AS parent_id,
                p.doc_id,
                p.section_title,
                p.page_num,
                p.content,
                d.filename,
                d.domain,
                d.version,
                d.status,
                d.owner,
                d.updated_at
            FROM parent_chunks p
            JOIN documents d ON d.id = p.doc_id
            WHERE p.id IN ({placeholders})
        """
        out: dict[str, dict[str, Any]] = {}
        with self._connect() as conn:
            for row in conn.execute(sql, parent_ids):
                out[row["parent_id"]] = dict(row)
        return out

    def get_suggested_owners(self, domain: Optional[str] = None) -> list[str]:
        with self._connect() as conn:
            if domain:
                rows = conn.execute(
                    "SELECT DISTINCT owner FROM documents WHERE status = 'active' AND domain = ? AND owner != '未指定'",
                    (domain,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT DISTINCT owner FROM documents WHERE status = 'active' AND owner != '未指定' LIMIT 5"
                ).fetchall()
            return [r["owner"] for r in rows]

    # ------------------------------------------------------------------
    # Glossary (Business Terms / Internal Jargon)
    # ------------------------------------------------------------------
    def upsert_glossary_term(
        self,
        *,
        term: str,
        aliases: list[str],
        definition: str,
        domain: str,
        owner: str,
    ) -> dict[str, Any]:
        now = utc_now_iso()
        clean_term = term.strip()
        clean_aliases = [a.strip() for a in aliases if a.strip()]
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT id FROM glossary WHERE term = ?", (clean_term,)
            ).fetchone()
            if existing:
                gid = existing["id"]
                conn.execute(
                    """
                    UPDATE glossary
                    SET aliases = ?, definition = ?, domain = ?, owner = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (
                        json.dumps(clean_aliases, ensure_ascii=False),
                        definition.strip(),
                        domain.strip() or "通用",
                        owner.strip() or "未指定",
                        now,
                        gid,
                    ),
                )
            else:
                gid = uuid.uuid4().hex[:12]
                conn.execute(
                    """
                    INSERT INTO glossary (id, term, aliases, definition, domain, owner, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        gid,
                        clean_term,
                        json.dumps(clean_aliases, ensure_ascii=False),
                        definition.strip(),
                        domain.strip() or "通用",
                        owner.strip() or "未指定",
                        now,
                    ),
                )
            row = conn.execute("SELECT * FROM glossary WHERE id = ?", (gid,)).fetchone()
            return self._row_to_glossary(row)

    def _row_to_glossary(self, row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "term": row["term"],
            "aliases": json.loads(row["aliases"]),
            "definition": row["definition"],
            "domain": row["domain"],
            "owner": row["owner"],
            "updated_at": row["updated_at"],
        }

    def list_glossary(self, domain: Optional[str] = None) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if domain:
                rows = conn.execute(
                    "SELECT * FROM glossary WHERE domain = ? ORDER BY term ASC",
                    (domain,),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM glossary ORDER BY domain ASC, term ASC").fetchall()
            return [self._row_to_glossary(r) for r in rows]

    def delete_glossary_term(self, term_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM glossary WHERE id = ?", (term_id,))
            return cur.rowcount > 0

    # ------------------------------------------------------------------
    # Q&A Logs, Feedback & Knowledge Gaps
    # ------------------------------------------------------------------
    def create_qa_log(
        self,
        *,
        question: str,
        rewritten_queries: list[str],
        user_role: str,
        domain_filter: Optional[str],
        answer: str,
        citations: list[dict[str, Any]],
        confidence: str,
        has_conflict: bool,
    ) -> str:
        log_id = uuid.uuid4().hex[:12]
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO qa_logs (
                    id, question, rewritten_queries, user_role, domain_filter,
                    answer, citations, confidence, has_conflict, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    log_id,
                    question,
                    json.dumps(rewritten_queries, ensure_ascii=False),
                    user_role,
                    domain_filter,
                    answer,
                    json.dumps(citations, ensure_ascii=False),
                    confidence,
                    1 if has_conflict else 0,
                    utc_now_iso(),
                ),
            )
        return log_id

    def record_feedback(self, log_id: str, rating: int, note: str = "") -> bool:
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE qa_logs SET feedback = ?, feedback_note = ? WHERE id = ?",
                (rating, note.strip(), log_id),
            )
            return cur.rowcount > 0

    def list_qa_logs(self, *, gaps_only: bool = False, limit: int = 50) -> list[dict[str, Any]]:
        where = "WHERE confidence IN ('no_answer', 'low') OR feedback = -1" if gaps_only else ""
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM qa_logs {where} ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
            out: list[dict[str, Any]] = []
            for r in rows:
                cites = json.loads(r["citations"])
                out.append(
                    {
                        "id": r["id"],
                        "question": r["question"],
                        "user_role": r["user_role"],
                        "domain_filter": r["domain_filter"],
                        "answer": r["answer"],
                        "confidence": r["confidence"],
                        "has_conflict": bool(r["has_conflict"]),
                        "feedback": r["feedback"],
                        "feedback_note": r["feedback_note"],
                        "created_at": r["created_at"],
                        "citation_count": len(cites),
                    }
                )
            return out

    def get_system_stats(self) -> dict[str, Any]:
        with self._connect() as conn:
            doc_total = conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
            doc_active = conn.execute(
                "SELECT COUNT(*) FROM documents WHERE status = 'active'"
            ).fetchone()[0]
            glossary_cnt = conn.execute("SELECT COUNT(*) FROM glossary").fetchone()[0]
            qa_total = conn.execute("SELECT COUNT(*) FROM qa_logs").fetchone()[0]
            gap_cnt = conn.execute(
                "SELECT COUNT(*) FROM qa_logs WHERE confidence IN ('no_answer', 'low') OR feedback = -1"
            ).fetchone()[0]
            domains = [
                r[0]
                for r in conn.execute(
                    "SELECT DISTINCT domain FROM documents ORDER BY domain ASC"
                ).fetchall()
            ]
            roles_set: set[str] = {"all", "admin"}
            for r in conn.execute("SELECT allowed_roles FROM documents").fetchall():
                for role in json.loads(r[0]):
                    roles_set.add(role)

            return {
                "document_count": doc_total,
                "active_document_count": doc_active,
                "glossary_count": glossary_cnt,
                "qa_total_count": qa_total,
                "knowledge_gap_count": gap_cnt,
                "domains": domains,
                "roles": sorted(roles_set),
            }
