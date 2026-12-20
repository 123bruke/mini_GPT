"""PDF-to-text extraction."""

from __future__ import annotations

import io
from typing import Any, Iterator


def read_pdf(payload: bytes, source_url: str = "") -> Iterator[dict[str, Any]]:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise RuntimeError("PDF input needs pypdf; install it with: pip install pypdf") from exc
    reader = PdfReader(io.BytesIO(payload))
    metadata = reader.metadata or {}
    record = {
        "text": "\n".join(page.extract_text() or "" for page in reader.pages),
        "title": metadata.get("/Title"),
        "author": metadata.get("/Author"),
        "date": metadata.get("/CreationDate"),
        "subject": metadata.get("/Subject"),
        "url": source_url,
    }
    if record["text"].strip():
        yield record
