"""Ingest one file: parse, chunk, embed, store. Idempotent per (file, matter, visibility)."""

import hashlib
from pathlib import Path

from legal_rag.container import Container
from legal_rag.ingest.chunker import chunk_pages
from legal_rag.ingest.parsers import parse_file
from legal_rag.models import ChunkRecord, DocMeta


def ingest_file(
    c: Container,
    path: str | Path,
    *,
    title: str | None = None,
    doc_type: str = "other",
    matter_id: str | None = None,
    client_id: str | None = None,
    visibility: str = "restricted",
    walled_users: list[str] | None = None,
) -> tuple[str, int]:
    """Returns (doc_id, number_of_chunks). Re-ingesting the same file for the same matter is a no-op."""
    path = Path(path)
    raw = path.read_bytes()
    key = f"{hashlib.sha256(raw).hexdigest()}|{matter_id}|{visibility}"
    doc_id = hashlib.sha256(key.encode()).hexdigest()[:16]
    if c.store.has_document(doc_id):
        return doc_id, 0

    pages = parse_file(path)
    drafts = chunk_pages(pages, c.settings.chunk_chars, c.settings.chunk_overlap)
    if not drafts:
        raise ValueError(f"No content could be extracted from {path.name}")

    meta = DocMeta(
        doc_id=doc_id, title=title or path.stem.replace("_", " "), source_path=str(path),
        doc_type=doc_type, matter_id=matter_id, client_id=client_id,  # type: ignore[arg-type]
        visibility=visibility, walled_users=walled_users or [],  # type: ignore[arg-type]
    )
    chunks = [
        ChunkRecord(chunk_id=f"{doc_id}-{i:04d}", doc_id=doc_id, ord=i, page=d.page,
                    section=d.section, text=d.text)
        for i, d in enumerate(drafts)
    ]
    texts = [f"{ch.section}\n{ch.text}" if ch.section else ch.text for ch in chunks]
    vectors = c.embedder.embed(texts, "document")
    c.store.add_document(meta, chunks, vectors)
    return doc_id, len(chunks)
