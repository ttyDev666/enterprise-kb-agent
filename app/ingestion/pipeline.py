"""End-to-end document ingestion pipeline: deduplicate -> parse -> chunk -> embed -> persist."""

from __future__ import annotations

import hashlib
import shutil
import uuid
from pathlib import Path
from typing import Any

from app.config import Settings
from app.ingestion.chunker import build_parent_child_chunks
from app.ingestion.parser import SUPPORTED_EXTENSIONS, parse_document
from app.llm.client import OpenAICompatClient
from app.storage.db import KnowledgeBaseDB


class DuplicateDocumentError(ValueError):
    """Raised when an identical file (by SHA-256) already exists in the knowledge base."""

    def __init__(self, existing_doc: dict[str, Any]):
        self.existing_doc = existing_doc
        super().__init__(
            f"相同内容的文档已存在：{existing_doc['filename']} (ID: {existing_doc['id']})"
        )


class IngestionPipeline:
    def __init__(
        self,
        settings: Settings,
        db: KnowledgeBaseDB,
        llm_client: OpenAICompatClient,
    ):
        self.settings = settings
        self.db = db
        self.llm_client = llm_client

    @staticmethod
    def _compute_sha256(data: bytes) -> str:
        return hashlib.sha256(data).hexdigest()

    def ingest_bytes(
        self,
        *,
        filename: str,
        content: bytes,
        domain: str = "通用",
        version: str = "v1.0",
        status: str = "active",
        owner: str = "未指定",
        allowed_roles: list[str] | None = None,
        skip_duplicate_check: bool = False,
    ) -> dict[str, Any]:
        ext = Path(filename).suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"不支持的文件格式 '{ext}'，当前支持：{', '.join(sorted(SUPPORTED_EXTENSIONS))}"
            )

        max_bytes = self.settings.max_upload_mb * 1024 * 1024
        if len(content) > max_bytes:
            raise ValueError(f"文件大小超过限制 ({self.settings.max_upload_mb} MB)。")

        file_hash = self._compute_sha256(content)
        if not skip_duplicate_check:
            existing = self.db.find_document_by_hash(file_hash)
            if existing:
                raise DuplicateDocumentError(existing)

        safe_name = f"{uuid.uuid4().hex[:8]}_{Path(filename).name}"
        stored_path = self.settings.uploads_path / safe_name
        stored_path.write_bytes(content)

        try:
            file_type, sections = parse_document(stored_path)
            parents, children = build_parent_child_chunks(
                sections,
                parent_size=self.settings.parent_chunk_size,
                child_size=self.settings.child_chunk_size,
                child_overlap=self.settings.child_chunk_overlap,
            )

            if self.llm_client.embeddings_available and children:
                vectors = self.llm_client.embed_texts([c["content"] for c in children])
                if vectors and len(vectors) == len(children):
                    for child, vec in zip(children, vectors):
                        child["embedding"] = vec

            return self.db.save_document_with_chunks(
                filename=Path(filename).name,
                file_hash=file_hash,
                file_type=file_type,
                stored_path=str(stored_path),
                domain=domain,
                version=version,
                status=status,
                owner=owner,
                allowed_roles=allowed_roles or ["all"],
                parents=parents,
                children=children,
            )
        except Exception:
            if stored_path.exists():
                stored_path.unlink(missing_ok=True)
            raise

    def ingest_file(
        self,
        path: Path,
        *,
        domain: str = "通用",
        version: str = "v1.0",
        status: str = "active",
        owner: str = "未指定",
        allowed_roles: list[str] | None = None,
        skip_duplicate_check: bool = False,
    ) -> dict[str, Any]:
        return self.ingest_bytes(
            filename=path.name,
            content=path.read_bytes(),
            domain=domain,
            version=version,
            status=status,
            owner=owner,
            allowed_roles=allowed_roles,
            skip_duplicate_check=skip_duplicate_check,
        )

    def delete_document(self, doc_id: str) -> bool:
        stored_path = self.db.delete_document(doc_id)
        if stored_path is None:
            return False
        path = Path(stored_path)
        if path.exists():
            try:
                path.unlink()
            except OSError:
                shutil.rmtree(path, ignore_errors=True)
        return True
