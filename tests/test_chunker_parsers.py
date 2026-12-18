import zipfile

import pytest
from pypdf import PdfWriter

from legal_rag.ingest.chunker import chunk_pages, is_heading
from legal_rag.ingest.parsers import Page, ParseError, parse_file


def test_heading_detection():
    assert is_heading("7. Limitation of Liability")
    assert is_heading("ARTICLE IV INDEMNIFICATION")
    assert is_heading("TERMINATION")
    assert is_heading("# Governing Law")
    assert not is_heading("Each party shall keep the other party's information confidential at all times.")
    assert not is_heading("")


def test_chunks_follow_sections_and_keep_labels():
    body = "Lorem ipsum dolor sit amet. " * 20
    text = f"1. Services\n\n{body}\n\n2. Fees and Payment\n\n{body}\n\n3. Termination\n\n{body}"
    chunks = chunk_pages([Page(1, text)])
    assert [c.section for c in chunks] == ["1. Services", "2. Fees and Payment", "3. Termination"]
    assert all(c.page == 1 for c in chunks)


def test_tiny_sections_merge_into_next():
    body = "word " * 100
    chunks = chunk_pages([Page(None, f"1. Short\nOne line.\n\n2. Long Section\n\n{body}")])
    assert len(chunks) == 1
    assert "One line." in chunks[0].text


def test_long_section_is_split_with_overlap():
    paras = "\n\n".join(f"Paragraph {i}. " + "sentence text. " * 30 for i in range(12))
    chunks = chunk_pages([Page(None, "5. Big Section\n\n" + paras)], max_chars=1200, overlap=150)
    assert len(chunks) > 2
    assert all(len(c.text) <= 1500 for c in chunks)
    assert all(c.section == "5. Big Section" for c in chunks)


def test_page_numbers_tracked_across_pages():
    body = "clause text here. " * 30
    pages = [Page(1, f"1. First\n\n{body}"), Page(2, f"2. Second\n\n{body}")]
    chunks = chunk_pages(pages)
    assert [c.page for c in chunks] == [1, 2]


def _make_docx(path, paragraphs, heading=None):
    ns = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'
    body = ""
    if heading:
        body += f'<w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>{heading}</w:t></w:r></w:p>'
    for p in paragraphs:
        body += f"<w:p><w:r><w:t>{p}</w:t></w:r></w:p>"
    xml = f'<?xml version="1.0"?><w:document {ns}><w:body>{body}</w:body></w:document>'
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("word/document.xml", xml)


def test_docx_parsing_and_heading_marker(tmp_path):
    f = tmp_path / "a.docx"
    _make_docx(f, ["First para.", "Second para."], heading="Indemnity")
    pages = parse_file(f)
    assert pages[0].text.startswith("# Indemnity")
    assert "Second para." in pages[0].text


def test_scanned_pdf_gives_clear_ocr_error(tmp_path):
    f = tmp_path / "scan.pdf"
    w = PdfWriter()
    w.add_blank_page(width=200, height=200)
    with open(f, "wb") as fh:
        w.write(fh)
    with pytest.raises(ParseError, match="OCR"):
        parse_file(f)


def test_unsupported_type(tmp_path):
    f = tmp_path / "x.xyz"
    f.write_text("hi")
    with pytest.raises(ParseError):
        parse_file(f)
