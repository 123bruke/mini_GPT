"""HTML extractor: main article text from HTML payloads/records."""

from __future__ import annotations

from typing import Any, Iterator

from ..format_detector import FormatDetector

from data_engine.readers.extractors._base import BaseExtractor, ExtractionRecord


class HtmlExtractor(BaseExtractor):
    """Extracts the main text from an HTML payload."""

    @property
    def name(self) -> str:
        return "html"

    def supports(self, payload: bytes, filename: str = "", content_type: str = "") -> bool:
        return FormatDetector.detect(payload, filename, content_type) == "html"

    def extract(
        self,
        payload: bytes,
        filename: str = "",
        content_type: str = "",
        source_metadata: dict[str, Any] | None = None,
    ) -> Iterator[ExtractionRecord]:
        from data_engine.readers.parsers.html_reader import parse_html

        meta = dict(source_metadata or {})
        meta["extraction_method"] = "html"
        parsed = parse_html(payload, filename or "<unknown>")
        text = parsed.get("text", "")
        if not text.strip():
            return
        yield ExtractionRecord(
            text=text,
            title=parsed.get("title"),
            author=parsed.get("author"),
            extraction_method="html",
            metadata={
                **meta,
                "title": parsed.get("title"),
                "author": parsed.get("author"),
            },
            original_record_id=parsed.get("url") or filename or "html-unknown",
        )
