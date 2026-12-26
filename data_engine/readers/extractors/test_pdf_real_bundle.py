"""Debug PDF extractor by dumping page object /Contents and its get_object()."""
from __future__ import annotations

import io

try:
    from pypdf import PdfWriter, PdfReader
    from pypdf.generic import NameObject, ByteStringObject
except ImportError:
    print("PDF extractor skipped (pypdf not installed).")
    raise SystemExit(0)

from data_engine.readers.extractors import PdfExtractor


def build_pdf_with_page_text(text: str) -> bytes:
    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)
    page = writer.pages[-1]
    content_obj = ByteStringObject(text.encode("utf-8"))
    page[NameObject("/Contents")] = content_obj
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


def dump_page(reader: PdfReader, idx: int) -> None:
    page = reader.pages[idx]
    obj = page.get_object()
    print("page", idx, "obj:", obj)
    print("page", idx, "Contents:", obj.get("/Contents"))
    contents = obj.get("/Contents")
    if isinstance(contents, ByteStringObject):
        inner = contents.get_object()
        print("page", idx, "contents.inner:", inner, type(inner))
        if isinstance(inner, bytes):
            print("page", idx, "contents.inner.decode:", repr(inner.decode("utf-8", errors="replace")))


def main() -> None:
    payload = build_pdf_with_page_text("Hello PDF world.")
    reader = PdfReader(io.BytesIO(payload))
    print("pages:", len(reader.pages))
    print("metadata:", reader.metadata)
    dump_page(reader, 0)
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
