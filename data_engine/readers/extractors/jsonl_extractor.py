"""JSONL extractor: one ExtractionRecord per JSON line."""

from __future__ import annotations

import json
from typing import Any, Iterator

from ..text_extractor import extract_text

from data_engine.readers.extractors._base import BaseExtractor, ExtractionRecord
from data_engine.readers.extractors.json_extractor import JsonExtractor


class JsonlExtractor(BaseExtractor):
    """Extracts one record per JSONL line. Each line must be a JSON object."""

    @property
    def name(self) -> str:
        return "jsonl"

    def supports(self, payload: bytes, filename: str = "", content_type: str = "") -> bool:
        from ..format_detector import FormatDetector
        return FormatDetector.detect(payload, filename, content_type) == "jsonl"

    def extract(
        self,
        payload: bytes,
        filename: str = "",
        content_type: str = "",
        source_metadata: dict[str, Any] | None = None,
    ) -> Iterator[ExtractionRecord]:
        meta = dict(source_metadata or {})
        meta["extraction_method"] = "jsonl"
        inner_extractor = JsonExtractor()
        for line_no, line in enumerate(payload.decode("utf-8-sig").splitlines(), 1):
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL line {line_no}: {exc}") from exc
            if not isinstance(data, dict):
                continue
            if not extract_text(data):
                continue
            for record in inner_extractor.extract(
                line.encode("utf-8"),
                filename,
                content_type,
                source_metadata=meta,
            ):
                record.metadata["jsonl_line"] = line_no
                record.extraction_method = "jsonl"
                yield record
