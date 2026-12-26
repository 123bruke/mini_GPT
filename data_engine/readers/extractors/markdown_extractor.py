"""Markdown extractor: plain text from Markdown payloads."""

from __future__ import annotations

import re
from typing import Any, Iterator

from ..format_detector import FormatDetector

from data_engine.readers.extractors._base import BaseExtractor, ExtractionRecord


class MarkdownExtractor(BaseExtractor):
    """Extracts plain text from a Markdown payload."""

    @property
    def name(self) -> str:
        return "markdown"

    def supports(self, payload: bytes, filename: str = "", content_type: str = "") -> bool:
        path = filename.lower()
        if path.endswith((".md", ".markdown")):
            return True
        try:
            head = payload[:2048].decode("utf-8-sig", errors="replace").lstrip()
        except UnicodeDecodeError:
            return False
        return bool(re.search(r"^#{1,6}\s+|\|\s*[^|]+\s*\||\*\*[^*]+\*\*|\[([^\]]+)\]\([^)]+\)", head[:4096]))

    def extract(
        self,
        payload: bytes,
        filename: str = "",
        content_type: str = "",
        source_metadata: dict[str, Any] | None = None,
    ) -> Iterator[ExtractionRecord]:
        try:
            text = payload.decode("utf-8-sig", errors="replace")
        except UnicodeDecodeError as exc:
            raise ValueError(f"Markdown payload is not valid UTF-8: {exc}") from exc
        if not text.strip():
            return
        meta = dict(source_metadata or {})
        meta["extraction_method"] = "markdown"
        title, body = self._strip_markdown(text)
        if not body.strip():
            return
        yield ExtractionRecord(
            text=body,
            title=title,
            extraction_method="markdown",
            metadata={**meta, "title": title},
            original_record_id=filename or "markdown-unknown",
        )

    @staticmethod
    def _first_heading(text: str) -> str | None:
        match = re.search(r"^(?:\#{1,6})\s+(.+)$", text, re.MULTILINE)
        return match.group(1).strip() if match else None

    @staticmethod
    def _strip_markdown(text: str) -> tuple[str | None, str]:
        heading: str | None = None
        lines: list[str] = []
        for line in text.splitlines():
            m = re.match(r"^(\#{1,6})\s+(.+)$", line)
            if m:
                heading = m.group(2).strip()
                continue
            lines.append(line)
        text = "\n".join(lines)
        text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)  # links
        text = re.sub(r"(!?\[[^\]]*\]\([^)]+\))", "", text)  # images
        text = re.sub(r"^[*>+\-]\s+", "", text, flags=re.MULTILINE)  # list/blockquote markers
        text = re.sub(r"^\>\s+", "", text, flags=re.MULTILINE)  # blockquotes
        text = re.sub(r"`[^`]+`", "", text)  # inline code
        text = re.sub(r"\*{1,3}([^*]+)\*{1,3}", r"\1", text)  # bold/italic markers
        text = re.sub(r"\n{3,}", "\n\n", text)
        return heading, text.strip()
