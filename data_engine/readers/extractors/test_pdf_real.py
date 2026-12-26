"""Debug PDF extractor: print what pypdf returns for a blank page PDF."""
from __future__ import annotations

import io

try:
    from pypdf import PdfWriter, PdfReader
except ImportError:
    print("PDF extractor skipped (pypdf not installed).")
    raise SystemExit(0)

from data_engine.readers.extractors import PdfExtractor


def build_blank_pdf() -> bytes:
    writer = PdfWriter()
    page = writer.add_blank_page(width=612, height=792)
    from pypdf.generic import NameObject, ByteStringObject
    content_obj = ByteStringObject(b"Hello PDF world.")
    page[NameObject("/Contents")] = content_obj
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


def main() -> None:
    payload = build_blank_pdf()
    reader = PdfReader(io.BytesIO(payload))
    print("pages:", len(reader.pages))
    print("metadata:", reader.metadata)
    for idx, page in enumerate(reader.pages):
        raw = page.extract_text() or ""
        print("page", idx, "raw:", repr(raw[:200]))
        print("page", idx, "strip:", repr(raw.strip()[:200]))
    recs = list(PdfExtractor().extract(payload, "doc.pdf"))
    print("extractor recs:", len(recs))
    for r in recs:
        print("  ->", (r.text or "")[:200], "|", r.extraction_method)


if __name__ == "__main__":
    main()
