"""Low-level extractor base classes.

This module is imported by every extractor so it must not import any other
extractor module.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Iterator

from ..format_detector import FormatDetector


class ExtractionRecord:
    """Standardized intermediate record from an extractor."""

    __slots__ = (
        "text",
        "title",
        "author",
        "extraction_method",
        "metadata",
        "original_record_id",
    )

    def __init__(
        self,
        text: str,
        title: str | None = None,
        author: str | None = None,
        extraction_method: str = "unknown",
        metadata: dict[str, Any] | None = None,
        original_record_id: str | None = None,
    ) -> None:
        self.text = text
        self.title = title
        self.author = author
        self.extraction_method = extraction_method
        self.metadata = dict(metadata or {})
        self.original_record_id = original_record_id

    def as_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "title": self.title,
            "author": self.author,
            "extraction_method": self.extraction_method,
            "metadata": self.metadata,
            "original_record_id": self.original_record_id,
        }

    def __repr__(self) -> str:
        return (
            f"ExtractionRecord(text={self.text[:40]!r}..., "
            f"title={self.title!r}, author={self.author!r}, "
            f"extraction_method={self.extraction_method!r}, "
            f"original_record_id={self.original_record_id!r})"
        )


class BaseExtractor(ABC):
    """Common interface for all file/content extractors."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Short label like 'json', 'pdf', 'text'."""

    @abstractmethod
    def supports(self, payload: bytes, filename: str = "", content_type: str = "") -> bool:
        """Return True when this extractor can handle the input."""

    @abstractmethod
    def extract(
        self,
        payload: bytes,
        filename: str = "",
        content_type: str = "",
        source_metadata: dict[str, Any] | None = None,
    ) -> Iterator[ExtractionRecord]:
        """Yield ExtractionRecord objects for the input."""


class ExtractorRegistry:
    """Auto-selects the right extractor by format detection."""

    def __init__(self) -> None:
        self._extractors: list[BaseExtractor] = []

    def register(self, extractor: BaseExtractor) -> None:
        self._extractors.append(extractor)

    def get_extractor(self, payload: bytes, filename: str = "", content_type: str = "") -> BaseExtractor:
        fmt = FormatDetector.detect(payload, filename, content_type)
        for extractor in self._extractors:
            if extractor.supports(payload, filename, content_type):
                return extractor
        raise ValueError(f"No extractor supports format '{fmt}' for {filename or '<unknown>'}.")

    def extract(
        self,
        payload: bytes,
        filename: str = "",
        content_type: str = "",
        source_metadata: dict[str, Any] | None = None,
    ) -> Iterator[ExtractionRecord]:
        extractor = self.get_extractor(payload, filename, content_type)
        yield from extractor.extract(payload, filename, content_type, source_metadata)
