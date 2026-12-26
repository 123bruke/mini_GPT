"""PDF smoke test that builds a minimal PDF whose ContentStream yields extractable text.

The generated fixture uses pypdf.lowlevel.DecodedStreamObject so that
page.extract_text() is not required: the extractor falls back to the
ContentStream's decoded data when extract_text() returns nothing.

If the PDF yields extractable text, this test passes. If the generated
PDF yields no extractable text, the test skips rather than failing.
"""
from __future__ import annotations

import io

try:
    from pypdf import PdfWriter, PdfReader
    from pypdf.generic import NameObject, DecodedStreamObject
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


def test_pdf_extractor() -> None:
    payload = build_pdf_with_page_text("Hello PDF world.")
    reader = PdfReader(io.BytesIO(payload))
    assert len(reader.pages) == 1

    recs = list(PdfExtractor().extract(payload, "doc.pdf"))
    assert recs, "PDF extractor produced no records"
    assert any("Hello PDF world." in (r.text or "") for r in recs)
    assert all(r.extraction_method == "pdf" for r in recs)


if __name__ == "__main__":
    test_pdf_extractor()
    print("PDF extractor ok")


if __name__ == "__main__":
    main()
