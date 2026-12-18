"""Legal-aware chunking.

Contracts and opinions have structure (Articles, numbered sections, headings). Splitting on that
structure keeps a clause together, so a retrieved chunk is a complete provision with a section
label, rather than an arbitrary 1,000-character window that cuts a clause in half.
"""

import re
from dataclasses import dataclass

from legal_rag.ingest.parsers import Page, clean

HEADING_RES = [
    re.compile(r"^#\s+\S.*$"),                                         # markdown / docx heading
    re.compile(r"^(?:ARTICLE|Article|SECTION|Section)\s+[0-9IVXLC]+\b.{0,80}$"),
    re.compile(r"^\d+(?:\.\d+)*\.?\s+[A-Z][A-Za-z0-9 ,&/'()\-]{2,70}\.?$"),  # "7. Indemnification"
    re.compile(r"^[A-Z][A-Z0-9 ,;:&/'()\-]{4,80}$"),                   # ALL CAPS HEADING
]
MIN_CHARS = 250


@dataclass
class ChunkDraft:
    text: str
    page: int | None
    section: str


def is_heading(line: str) -> bool:
    line = line.strip()
    if not line or len(line) > 90 or len(line.split()) > 14:
        return False
    return any(r.match(line) for r in HEADING_RES)


def _split_long(text: str, max_chars: int, overlap: int) -> list[str]:
    """Pack paragraphs up to max_chars; carry a small overlap between consecutive pieces."""
    if len(text) <= max_chars:
        return [text]
    paras = [p for p in re.split(r"\n\s*\n", text) if p.strip()]
    pieces: list[str] = []
    cur = ""
    for para in paras:
        while len(para) > max_chars:  # one giant paragraph: cut at a sentence boundary
            cut = para.rfind(". ", 0, max_chars)
            cut = cut + 1 if cut > max_chars // 2 else max_chars
            if cur:
                pieces.append(cur)
                cur = ""
            pieces.append(para[:cut].strip())
            para = para[cut:].strip()
        if cur and len(cur) + len(para) + 2 > max_chars:
            pieces.append(cur)
            tail = cur[-overlap:] if overlap else ""
            cur = (tail[tail.find(" ") + 1 :] + "\n\n" + para) if tail else para
        else:
            cur = f"{cur}\n\n{para}" if cur else para
    if cur.strip():
        pieces.append(cur)
    return [p.strip() for p in pieces if p.strip()]


def chunk_pages(pages: list[Page], max_chars: int = 1800, overlap: int = 200) -> list[ChunkDraft]:
    # 1. Group lines into (section heading, start page, lines) blocks.
    blocks: list[dict] = []
    current: dict | None = None
    for page in pages:
        for raw in clean(page.text).split("\n"):
            line = raw.rstrip()
            if is_heading(line):
                current = {"section": line.lstrip("# ").strip(), "page": page.number, "lines": [line]}
                blocks.append(current)
                continue
            if current is None:
                current = {"section": "", "page": page.number, "lines": []}
                blocks.append(current)
            current["lines"].append(line)

    # 2. Merge tiny blocks (e.g. a heading with one line) into the block that follows.
    merged: list[dict] = []
    carry: dict | None = None
    for block in blocks:
        text = "\n".join(block["lines"]).strip()
        if not text:
            continue
        if carry is not None:
            block = {"section": carry["section"] or block["section"], "page": carry["page"],
                     "lines": carry["lines"] + [""] + block["lines"]}
            text = "\n".join(block["lines"]).strip()
            carry = None
        if len(text) < MIN_CHARS:
            carry = block
            continue
        merged.append(block)
    if carry is not None:
        text = "\n".join(carry["lines"]).strip()
        if merged:
            merged[-1]["lines"] += [""] + carry["lines"]
        elif text:
            merged.append(carry)

    # 3. Split anything still too long.
    out: list[ChunkDraft] = []
    for block in merged:
        text = "\n".join(block["lines"]).strip()
        for piece in _split_long(text, max_chars, overlap):
            out.append(ChunkDraft(text=piece, page=block["page"], section=block["section"]))
    return out
