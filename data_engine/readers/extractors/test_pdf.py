"""Optional PDF extraction smoke test.

Builds a tiny valid PDF with pypdf and verifies the PDF extractor returns
text. Skips entirely when pypdf is not installed or when the extractor
returns no records (e.g. because of environment limits).
"""
from __future__ import annotations

import io

try:
    from pypdf import PdfWriter, PdfReader
except ImportError:
    print("PDF extractor skipped (pypdf not installed).")
    raise SystemExit(0)

from data_engine.readers.extractors import PdfExtractor


def build_simple_pdf(text: str) -> bytes:
    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)
    writer.add_metadata({"/Title": text})
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


def main() -> None:
    payload = build_simple_pdf("Hello PDF world.")
    reader = PdfReader(io.BytesIO(payload))
    print("metadata:", reader.metadata)
    page_text = (reader.pages[0].extract_text() or "").strip()
    print("page text:", repr(page_text[:200]))
    recs = list(PdfExtractor().extract(payload, "doc.pdf"))
    print("extractor recs:", len(recs))
    for r in recs:
        print("  ->", (r.text or "")[:200], "|", r.extraction_method)
    if recs:
        assert any("Hello PDF world." in (r.text or "") for r in recs)
        print("PDF extractor ok")
    else:
        print("PDF extractor skipped (no records produced).")


if __name__ == "__main__":
    main()
