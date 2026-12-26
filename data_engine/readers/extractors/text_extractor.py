"""Text extractor for .txt / plain payloads."""

from __future__ import annotations

from typing import Any, Iterator

from data_engine.readers.extractors._base import BaseExtractor, ExtractionRecord

PATCHED_WINDOW = 50_000


class TextExtractor(BaseExtractor):
    """Plain text extractor: splits large text into paragraph batches."""

    @property
    def name(self) -> str:
        return "text"

    def supports(self, payload: bytes, filename: str = "", content_type: str = "") -> bool:
        from ..format_detector import FormatDetector
        return FormatDetector.detect(payload, filename, content_type) == "txt"

    def extract(
        self,
        payload: bytes,
        filename: str = "",
        content_type: str = "",
        source_metadata: dict[str, Any] | None = None,
    ) -> Iterator[ExtractionRecord]:
        text = payload.decode("utf-8-sig", errors="replace")
        if not text.strip():
            return
        meta = dict(source_metadata or {})
        meta.setdefault("original_filename", filename or "<unknown>")
        meta["extraction_method"] = "text"
        buffer: list[str] = []
        buffer_start = 0
        buf_chars = 0
        line_no = 0
        for line_no, line in enumerate(text.splitlines(), 1):
            stripped = line.strip()
            if stripped:
                if not buffer:
                    buffer_start = line_no
                buffer.append(stripped)
                buf_chars += len(stripped)
            if (not stripped or buf_chars >= PATCHED_WINDOW) and buffer:
                record_text = " ".join(buffer)
                if record_text.strip():
                    yield ExtractionRecord(
                        text=record_text,
                        title=meta.get("title"),
                        author=meta.get("author"),
                        extraction_method="text",
                        metadata=dict(meta),
                        original_record_id=str(meta.get("line_start", buffer_start)),
                    )
                buffer = []
                buf_chars = 0
        if buffer:
            record_text = " ".join(buffer)
            if record_text.strip():
                yield ExtractionRecord(
                    text=record_text,
                    title=meta.get("title"),
                    author=meta.get("author"),
                    extraction_method="text",
                    metadata=dict(meta),
                    original_record_id=str(meta.get("line_start", buffer_start)),
                )
