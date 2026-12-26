"""CSV extractor: one ExtractionRecord per row."""

from __future__ import annotations

import csv
import io
from typing import Any, Iterator

from ..text_extractor import extract_text

from data_engine.readers.extractors._base import BaseExtractor, ExtractionRecord


class CsvExtractor(BaseExtractor):
    """Extracts a record from each CSV row."""

    @property
    def name(self) -> str:
        return "csv"

    def supports(self, payload: bytes, filename: str = "", content_type: str = "") -> bool:
        from ..format_detector import FormatDetector
        return FormatDetector.detect(payload, filename, content_type) == "csv"

    def extract(
        self,
        payload: bytes,
        filename: str = "",
        content_type: str = "",
        source_metadata: dict[str, Any] | None = None,
    ) -> Iterator[ExtractionRecord]:
        meta = dict(source_metadata or {})
        meta["extraction_method"] = "csv"
        try:
            text = payload.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise ValueError(f"CSV payload is not valid UTF-8: {exc}") from exc
        reader = csv.DictReader(io.StringIO(text))
        if reader.fieldnames is None:
            return
        for row_no, row in enumerate(reader, 1):
            if not extract_text(row):
                continue
            record_id = row.get("id") or row.get("url") or f"csv-row-{row_no}"
            yield ExtractionRecord(
                text=extract_text(row),
                title=row.get("title"),
                author=row.get("author"),
                extraction_method="csv",
                metadata={**meta, **dict(row)},
                original_record_id=str(record_id),
            )
