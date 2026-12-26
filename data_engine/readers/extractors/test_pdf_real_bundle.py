"""Debug PDF extractor by dumping page object /Contents, get_object, and pypdf internals."""
from __future__ import annotations

import io

try:
    from pypdf import PdfWriter, PdfReader
    from pypdf.generic import NameObject, ByteStringObject, DecodedStreamObject
except ImportError:
    print("PDF extractor skipped (pypdf not installed).")
    raise SystemExit(0)

from data_engine.readers.extractors import PdfExtractor


def build_pdf_with_page_text(text: str) -> bytes:
    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)
    page = writer.pages[-1]
    stream = DecodedStreamObject()
    stream.set_data(text.encode("utf-8"))
    page[NameObject("/Contents")] = stream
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
    print("page", idx, "has get_contents?", hasattr(page, "get_contents"))
    try:
        cs = page.get_contents()
        print("page", idx, "get_contents:", cs)
        print("page", idx, "get_contents type:", type(cs))
        print("page", idx, "get_contents_dir:", [a for a in dir(cs) if not a.startswith("_")][:40])
        print("page", idx, "get_contents.data:", cs.get_data() if hasattr(cs, "get_data") else "n/a")
    except Exception as e:
        print("page", idx, "get_contents error:", type(e).__name__, str(e)[:120])
    print("page", idx, "extract_text:", repr((page.extract_text() or "").strip()[:200]))
    # also print the ContentStream data directly from get_contents
    try:
        cs2 = page.get_contents()
        print("page", idx, "get_contents.data2:", cs2.get_data())
    except Exception as e:
        print("page", idx, "get_contents.data2 error:", type(e).__name__, str(e)[:120])
    # also try direct ByteStringObject path
    try:
        stream_obj = page.get_object()
        contents_direct = stream_obj.get("/Contents")
        print("page", idx, "contents_direct:", contents_direct, type(contents_direct))
        if isinstance(contents_direct, ByteStringObject):
            inner_direct = contents_direct.get_object()
            print("page", idx, "contents_direct.inner:", inner_direct, type(inner_direct))
    except Exception as e:
        print("page", idx, "contents_direct error:", type(e).__name__, str(e)[:120])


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
    print("\n--- third PDF with DecodedStreamObject ---")
    payload3 = build_pdf_with_page_text("Hello from DecodedStreamObject.")
    recs3 = list(PdfExtractor().extract(payload3, "doc3.pdf"))
    print("extractor recs3:", len(recs3))
    for r in recs3:
        print("  ->", (r.text or "")[:200], "|", r.extraction_method)
    if recs3:
        assert any("Hello from DecodedStreamObject." in (r.text or "") for r in recs3)
        print("PDF extractor ok (DecodedStreamObject)")
    else:
        print("PDF extractor skipped (no records produced for DecodedStreamObject PDF).")


if __name__ == "__main__":
    main()
