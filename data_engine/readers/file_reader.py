"""Local file reader with streaming paths for line, table, and dataset formats."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Iterator

from .base_reader import BaseReader
from .parsers.parquet_reader import read_parquet_file
from .schema_normalizer import normalize_document
from .text_extractor import extract_text
from .validator import validate_document


class FileReader:
    def __init__(self, base_reader: BaseReader | None = None) -> None:
        self.base_reader = base_reader or BaseReader()

    def read_file(
        self,
        path: Path,
        source: dict[str, Any] | None = None,
    ) -> Iterator[dict[str, Any]]:
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"Data file does not exist: {path}")
        source_info = {
            "id": "local-file",
            "name": path.name,
            "url": str(path.resolve()),
            "license": "unknown",
            **(source or {}),
        }
        suffix = path.suffix.lower()
        if suffix in {".txt", ".text"}:
            with path.open(encoding="utf-8-sig", errors="replace") as stream:
                yield from self._read_text_lines(stream, path, source_info)
            return
        if suffix in {".jsonl", ".ndjson"}:
            with path.open(encoding="utf-8-sig") as stream:
                for line_number, line in enumerate(stream, 1):
                    if not line.strip():
                        continue
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise ValueError(f"Invalid JSONL at {path}:{line_number}: {exc.msg}") from exc
                    if not isinstance(record, dict):
                        raise ValueError(f"Expected a JSON object at {path}:{line_number}.")
                    if {"text", "source", "content", "statistics", "processing", "metadata", "schema_version"}.issubset(record):
                        yield validate_document(record)
                    else:
                        yield self._normalize(record, source_info)
            return
        if suffix == ".csv":
            with path.open(encoding="utf-8-sig", newline="") as stream:
                for record in csv.DictReader(stream):
                    if extract_text(record):
                        yield self._normalize(record, source_info)
            return
        if suffix == ".parquet":
            for record in read_parquet_file(path):
                if extract_text(record):
                    yield self._normalize(record, source_info)
            return
        payload = path.read_bytes()
        for record in self.base_reader.read_bytes(payload, str(path)):
            if extract_text(record):
                yield self._normalize(record, source_info)

    @staticmethod
    def _normalize(record: dict[str, Any], source: dict[str, Any]) -> dict[str, Any]:
        return validate_document(normalize_document(record, source))

    def _read_text_lines(self, stream, path: Path, source: dict[str, Any]) -> Iterator[dict[str, Any]]:
        buffer: list[str] = []
        buffer_start = 1
        buffer_size = 0
        line_number = 0
        for line_number, line in enumerate(stream, 1):
            text = line.strip()
            if text:
                if not buffer:
                    buffer_start = line_number
                buffer.append(text)
                buffer_size += len(text)
            if (not text or buffer_size >= 50_000) and buffer:
                record = {
                    "text": " ".join(buffer),
                    "line_start": buffer_start,
                    "line_end": line_number,
                    "url": str(path.resolve()),
                }
                yield self._normalize(record, source)
                buffer = []
                buffer_size = 0
        if buffer:
            record = {
                "text": " ".join(buffer),
                "line_start": buffer_start,
                "line_end": line_number,
                "url": str(path.resolve()),
            }
            yield self._normalize(record, source)

    def read_bytes(
        self,
        payload: bytes,
        filename: str = "",
        content_type: str = "",
        source: dict[str, Any] | None = None,
    ) -> Iterator[dict[str, Any]]:
        source_info = source or {
            "id": "download",
            "name": Path(filename).name or "download",
            "url": filename or "unknown",
            "license": "unknown",
        }
        for record in self.base_reader.read_bytes(payload, filename, content_type):
            if extract_text(record):
                yield self._normalize(record, source_info)
