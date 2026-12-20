"""Compatibility imports for the reader components in :mod:`data_engine`."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterator

from data_engine.readers.base_reader import BaseReader, parse_payload
from data_engine.readers.dataset_reader import DatasetReader as _DatasetReader
from data_engine.readers.file_reader import FileReader as _FileReader
from data_engine.readers.format_detector import FormatDetector
from data_engine.readers.metadata_extractor import extract_metadata
from data_engine.readers.parsers.html_reader import HtmlParser
from data_engine.readers.parsers.json_reader import records_from_json
from data_engine.readers.schema_normalizer import normalize_document
from data_engine.readers.text_extractor import extract_text, normalize_text
from data_engine.readers.validator import validate_document


text_from_record = extract_text


class FileReader:
    @staticmethod
    def read(path: Path, source: dict[str, Any] | None = None) -> Iterator[dict[str, Any]]:
        return _FileReader().read_file(path, source)

    @staticmethod
    def read_payload(
        payload: bytes,
        filename: str = "",
        content_type: str = "",
        source: dict[str, Any] | None = None,
    ) -> Iterator[dict[str, Any]]:
        return _FileReader().read_bytes(payload, filename, content_type, source)

class DatasetReader:
    @staticmethod
    def read(
        dataset_id: str,
        split: str = "train",
        limit: int = 0,
        source: dict[str, Any] | None = None,
    ) -> Iterator[dict[str, Any]]:
        return _DatasetReader().read(dataset_id, split, limit, source)


class TextExtractor:
    extract = staticmethod(extract_text)


class MetadataExtractor:
    extract = staticmethod(extract_metadata)


class SchemaNormalizer:
    normalize = staticmethod(normalize_document)


class DocumentValidator:
    validate = staticmethod(validate_document)


class DataReader:
    """Compatibility facade over file, payload, and dataset readers."""

    @staticmethod
    def read_file(path: Path, source: dict[str, Any] | None = None) -> Iterator[dict[str, Any]]:
        return _FileReader().read_file(path, source)

    @staticmethod
    def read_payload(
        payload: bytes,
        filename: str = "",
        content_type: str = "",
        source: dict[str, Any] | None = None,
    ) -> Iterator[dict[str, Any]]:
        return _FileReader().read_bytes(payload, filename, content_type, source)

    @staticmethod
    def read_huggingface(
        dataset_id: str,
        split: str = "train",
        limit: int = 0,
        source: dict[str, Any] | None = None,
    ) -> Iterator[dict[str, Any]]:
        return _DatasetReader().read(dataset_id, split, limit, source)
