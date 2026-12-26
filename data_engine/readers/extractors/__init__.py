"""Universal extraction layer.

Each extractor turns a raw source payload/record into a standardized
intermediate representation. Extractors do NOT build canonical Document
objects themselves - that stays in schema_normalizer.py.
"""

from __future__ import annotations

from ..format_detector import FormatDetector

from ._base import BaseExtractor, ExtractionRecord, ExtractorRegistry
from .json_extractor import JsonExtractor
from .jsonl_extractor import JsonlExtractor
from .csv_extractor import CsvExtractor
from .html_extractor import HtmlExtractor
from .pdf_extractor import PdfExtractor
from .docx_extractor import DocxExtractor
from .xml_extractor import XmlExtractor
from .markdown_extractor import MarkdownExtractor
from .text_extractor import TextExtractor
from .registry import default_registry, extract as extract_records

__all__ = [
    "BaseExtractor",
    "ExtractionRecord",
    "ExtractorRegistry",
    "JsonExtractor",
    "JsonlExtractor",
    "CsvExtractor",
    "HtmlExtractor",
    "PdfExtractor",
    "DocxExtractor",
    "XmlExtractor",
    "MarkdownExtractor",
    "TextExtractor",
    "default_registry",
    "extract_records",
]
