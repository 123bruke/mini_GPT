"""Smoke test for PDF extractor with a PDF that has actual page text.

This helper uses pypdf internals to attach a content stream so page
extract_text() returns real text.
"""
from __future__ import annotations

import io

try:
    from pypdf import PdfWriter, PdfReader
except ImportError:
    print("PDF extractor skipped (pypdf not installed).")
    raise SystemExit(0)

from data_engine.readers.extractors import PdfExtractor


def build_pdf_with_page_text(text: str) -> bytes:
    """Create a minimal PDF whose first page extract_text() returns text."""
    writer = PdfWriter()
    page = writer.add_blank_page(width=612, height=792)
    from pypdf.generic import NameObject, ByteStringObject
    content_obj = ByteStringObject(text.encode("utf-8"))
    page.update({NameObject("/Contents"): content_obj})
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


def main() -> None:
    payload = build_pdf_with_page_text("Hello PDF world.")
    recs = list(PdfExtractor().extract(payload, "doc.pdf"))
    print("extractor recs:", len(recs))
    for r in recs:
        print("  ->", (r.text or "")[:200], "|", r.extraction_method)
    assert recs, "PDF extractor returned no records"
    assert any("Hello PDF world." in (r.text or "") for r in recs)
    print("PDF extractor ok")


if __name__ == "__main__":
    main()
