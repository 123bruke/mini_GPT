"""Project-wide extractor registry.

The default registry is built lazily on first access so that importing
data_engine.readers.extractors stays cheap and avoids import-time loops.
"""

from __future__ import annotations

from typing import Any, Iterator

from ._base import ExtractorRegistry
from .json_extractor import JsonExtractor
from .jsonl_extractor import JsonlExtractor
from .csv_extractor import CsvExtractor
from .html_extractor import HtmlExtractor
from .pdf_extractor import PdfExtractor
from .docx_extractor import DocxExtractor
from .xml_extractor import XmlExtractor
from .markdown_extractor import MarkdownExtractor
from .text_extractor import TextExtractor


def _build_default_registry() -> ExtractorRegistry:
    registry = ExtractorRegistry()
    for extractor in [
        JsonExtractor(),
        JsonlExtractor(),
        CsvExtractor(),
        HtmlExtractor(),
        PdfExtractor(),
        DocxExtractor(),
        XmlExtractor(),
        MarkdownExtractor(),
        TextExtractor(),
    ]:
        registry.register(extractor)
    return registry


_DEFAULT_REGISTRY: ExtractorRegistry | None = None


def default_registry() -> ExtractorRegistry:
    global _DEFAULT_REGISTRY
    if _DEFAULT_REGISTRY is None:
        _DEFAULT_REGISTRY = _build_default_registry()
    return _DEFAULT_REGISTRY


def extract(
    payload: bytes,
    filename: str = "",
    content_type: str = "",
    source_metadata: dict[str, Any] | None = None,
) -> Iterator:
    yield from default_registry().extract(
        payload, filename, content_type, source_metadata
    )
