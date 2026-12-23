#!/usr/bin/env python3
"""Batch-ingest a local directory of PDF, DOCX, TXT, and Markdown files into the KB."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Ensure repo root is on sys.path when run as a script
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import get_settings
from app.ingestion.parser import SUPPORTED_EXTENSIONS
from app.ingestion.pipeline import DuplicateDocumentError, IngestionPipeline
from app.llm.client import OpenAICompatClient
from app.storage.db import KnowledgeBaseDB


def main() -> None:
    parser = argparse.ArgumentParser(description="批量导入本地目录中的 PDF/Word/TXT 文档到企业知识库")
    parser.add_argument("directory", type=Path, help="包含本地文档的目录路径")
    parser.add_argument("--domain", default="通用", help="归属业务域（默认：通用）")
    parser.add_argument("--version", default="v1.0", help="文档版本号（默认：v1.0）")
    parser.add_argument("--owner", default="未指定", help="文档负责人（默认：未指定）")
    parser.add_argument("--roles", default="all", help="可见角色，逗号分隔（默认：all）")
    parser.add_argument("--recursive", action="store_true", help="是否递归扫描子目录")
    args = parser.parse_args()

    target_dir: Path = args.directory
    if not target_dir.is_dir():
        print(f"错误：目录不存在 -> {target_dir}", file=sys.stderr)
        sys.exit(1)

    settings = get_settings()
    db = KnowledgeBaseDB(settings.db_path)
    client = OpenAICompatClient(settings)
    pipeline = IngestionPipeline(settings, db, client)
    roles = [r.strip() for r in args.roles.split(",") if r.strip()] or ["all"]

    pattern = "**/*" if args.recursive else "*"
    files = sorted(
        p for p in target_dir.glob(pattern) if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    if not files:
        print(f"未找到支持的文件（{', '.join(sorted(SUPPORTED_EXTENSIONS))}）。")
        return

    ok_count, skip_count, err_count = 0, 0, 0
    for file_path in files:
        try:
            doc = pipeline.ingest_file(
                file_path,
                domain=args.domain,
                version=args.version,
                owner=args.owner,
                allowed_roles=roles,
            )
            ok_count += 1
            print(
                f"[OK]   {file_path.name} -> id={doc['id']} "
                f"(parents={doc['parent_chunk_count']}, children={doc['child_chunk_count']})"
            )
        except DuplicateDocumentError:
            skip_count += 1
            print(f"[SKIP] {file_path.name} (内容已存在)")
        except Exception as exc:
            err_count += 1
            print(f"[ERR]  {file_path.name}: {exc}", file=sys.stderr)

    print(f"\n导入完成：成功 {ok_count}，跳过重复 {skip_count}，失败 {err_count}。")


if __name__ == "__main__":
    main()
