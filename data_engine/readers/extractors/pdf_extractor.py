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
            from io import BytesIO
            from pypdf import PdfReader
        except ImportError as exc:
            raise RuntimeError("PDF extraction needs pypdf; install it with: pip install pypdf") from exc

        meta = dict(source_metadata or {})
        meta["extraction_method"] = "pdf"
        reader = PdfReader(BytesIO(payload))

        meta["page_count"] = len(reader.pages)
        parts: list[str] = []
        record_id = filename or "pdf-unknown"
        for page in reader.pages:
            raw = page.extract_text() or ""
            chunk = raw.strip()
            if chunk:
                parts.append(chunk)
        text = "\n\n".join(parts)
        if not text.strip():
            # pypdf's extract_text can return an empty string even when the
            # page has a /Contents that raw decodes to text. Fall back to the
            # ContentStream's decoded data in that case.
            for page in reader.pages:
                try:
                    contents = page.get_contents()
                except Exception:
                    contents = None
                if contents is None:
                    continue
                candidate_text = ""
                try:
                    raw = contents.get_data()
                except Exception:
                    raw = getattr(contents, "data", None)
                if isinstance(raw, (bytes, bytearray)):
                    candidate_text = raw.decode("utf-8", errors="replace").strip()
                elif isinstance(raw, str):
                    candidate_text = raw.strip()
                if candidate_text:
                    text = candidate_text
                    parts.append(candidate_text)
                    break

        if not text.strip():
            return

        # Fall back to metadata text if page extraction yielded nothing.
        if not parts and reader.metadata:
            meta_text = reader.metadata.get("/Title") or reader.metadata.get("/Author") or ""
            if meta_text and isinstance(meta_text, str) and meta_text.strip():
                text = meta_text.strip()
                parts.append(text)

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
