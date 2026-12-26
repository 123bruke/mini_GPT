"""PDF extractor: text from PDF payloads."""

from __future__ import annotations

from typing import Any, Iterator

from ..format_detector import FormatDetector

from data_engine.readers.extractors._base import BaseExtractor, ExtractionRecord


class PdfExtractor(BaseExtractor):
    """Extracts text from a PDF payload."""

    @property
    def name(self) -> str:
        return "pdf"

    def supports(self, payload: bytes, filename: str = "", content_type: str = "") -> bool:
        return FormatDetector.detect(payload, filename, content_type) == "pdf"

    def extract(
        self,
        payload: bytes,
        filename: str = "",
        content_type: str = "",
        source_metadata: dict[str, Any] | None = None,
    ) -> Iterator[ExtractionRecord]:
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise RuntimeError("PDF extraction needs pypdf; install it with: pip install pypdf") from exc

        meta = dict(source_metadata or {})
        meta["extraction_method"] = "pdf"
        try:
            from io import BytesIO
            reader = PdfReader(BytesIO(payload))
        except Exception as exc:
            raise ValueError(f"Could not parse PDF: {exc}") from exc

        parts: list[str] = []
        record_id = filename or "pdf-unknown"
        for page in reader.pages:
            chunk = page.extract_text() or ""
            if chunk.strip():
                parts.append(chunk)
        text = "\n\n".join(parts)
        if not text.strip():
            return
        yield ExtractionRecord(
            text=text,
            title=reader.metadata.get("/Title") if reader.metadata else None,
            extraction_method="pdf",
            metadata={
                **meta,
                "page_count": len(reader.pages),
            },
            original_record_id=record_id,
        )
