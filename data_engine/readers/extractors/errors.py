"""Extraction errors and helpers for isolated failure handling."""

from __future__ import annotations

from typing import Any, Iterator

from data_engine.readers.extractors._base import ExtractionRecord


class ExtractionError(Exception):
    """An error produced by one extractor call, not a fatal pipeline failure."""

    def __init__(
        self,
        message: str,
        filename: str = "",
        stage: str = "extract",
        record: ExtractionRecord | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.filename = filename
        self.stage = stage
        self.record = record


def safe_extract(
    extractor,
    payload: bytes,
    filename: str = "",
    content_type: str = "",
    source_metadata: dict[str, Any] | None = None,
) -> Iterator[ExtractionRecord]:
    """Yield ExtractionRecords from an extractor, emitting one error on failure."""
    try:
        yield from extractor.extract(payload, filename, content_type, source_metadata)
    except Exception as exc:
        rec = ExtractionRecord(
            text="",
            title=None,
            author=None,
            extraction_method=extractor.name,
            metadata=dict(source_metadata or {}),
            original_record_id=filename,
        )
        yield rec
        raise ExtractionError(
            message=f"{exc.__class__.__name__}: {exc}",
            filename=filename,
            stage="extract",
            record=rec,
        ) from exc
