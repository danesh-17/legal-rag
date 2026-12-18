"""Turn files into pages of text. Supports PDF (text layer), DOCX, TXT and Markdown."""

import re
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass
from pathlib import Path

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


class ParseError(Exception):
    pass


@dataclass
class Page:
    number: int | None
    text: str


def _parse_pdf(path: Path) -> list[Page]:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    pages = [Page(i + 1, (page.extract_text() or "").strip()) for i, page in enumerate(reader.pages)]
    if not any(p.text for p in pages):
        raise ParseError(
            f"{path.name} has no text layer (scanned PDF). Run OCR first, for example "
            "`ocrmypdf in.pdf out.pdf`, then ingest the result."
        )
    return [p for p in pages if p.text]


def _parse_docx(path: Path) -> list[Page]:
    try:
        with zipfile.ZipFile(path) as zf:
            root = ET.fromstring(zf.read("word/document.xml"))
    except (KeyError, zipfile.BadZipFile) as exc:
        raise ParseError(f"{path.name} is not a valid .docx file") from exc
    paragraphs: list[str] = []
    for p in root.iter(f"{W}p"):
        text = "".join(
            (t.text or "") if t.tag == f"{W}t" else ("\t" if t.tag == f"{W}tab" else "")
            for t in p.iter()
            if t.tag in (f"{W}t", f"{W}tab")
        ).strip()
        if not text:
            continue
        style = p.find(f"{W}pPr/{W}pStyle")
        if style is not None and (style.get(f"{W}val") or "").lower().startswith(("heading", "title")):
            text = f"# {text}"
        paragraphs.append(text)
    if not paragraphs:
        raise ParseError(f"{path.name} contains no text")
    return [Page(None, "\n\n".join(paragraphs))]  # .docx has no fixed pagination


def _parse_text(path: Path) -> list[Page]:
    text = path.read_text(encoding="utf-8", errors="replace").strip()
    if not text:
        raise ParseError(f"{path.name} is empty")
    return [Page(None, text)]


def parse_file(path: str | Path) -> list[Page]:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return _parse_pdf(path)
    if suffix == ".docx":
        return _parse_docx(path)
    if suffix in {".txt", ".md"}:
        return _parse_text(path)
    raise ParseError(f"Unsupported file type: {suffix or path.name}")


def clean(text: str) -> str:
    """Normalise whitespace without changing words (quotes must still match the source)."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    return re.sub(r"\n{3,}", "\n\n", text)
