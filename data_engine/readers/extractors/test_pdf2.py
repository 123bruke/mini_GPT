"""Debug PDF extraction."""
from __future__ import annotations

import io
from pypdf import PdfWriter, PdfReader
from pypdf.generic import NameObject, ByteStringObject
from data_engine.readers.extractors import PdfExtractor


def build_simple_pdf(text: str) -> bytes:
    buf = io.BytesIO()
    writer = PdfWriter()
    page = writer.add_blank_page(width=612, height=792)
    from pypdf.generic import NameObject, TextStringObject
    page.update({
        NameObject("/Title"): TextStringObject(text),
    })
    writer.write(buf)
    return buf.getvalue()


def main() -> None:
    payload = build_simple_pdf("Hello PDF world.")
    from pypdf import PdfReader
    reader = PdfReader(io.BytesIO(payload))
    print("pages:", len(reader.pages))
    print("metadata:", reader.metadata)
    for idx, page in enumerate(reader.pages):
        txt = (page.extract_text() or "").strip()
        print("page", idx, "text:", repr(txt[:200]))
    recs = list(PdfExtractor().extract(payload, "doc.pdf"))
    print("extractor recs:", len(recs))
    for r in recs:
        print("  ->", r.text[:200], r.extraction_method)


if __name__ == "__main__":
    main()
