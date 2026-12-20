"""Format detection, text extraction, normalization, and validation."""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import gzip
import html
from html.parser import HTMLParser
import io
import json
from pathlib import Path
import re
from typing import Any, Iterable, Iterator
from urllib.parse import urlparse
import xml.etree.ElementTree as ET
import zipfile


TEXT_FIELDS = (
    "title",
    "text",
    "content",
    "content:encoded",
    "abstract",
    "summary",
    "description",
    "extract",
    "snippet",
    "notes",
)
TITLE_FIELDS = ("title", "headline", "display_name", "work_title", "name", "label")
AUTHOR_FIELDS = ("author", "authors", "creator", "byline", "author_name", "dc:creator")
DATE_FIELDS = (
    "date",
    "published",
    "published_at",
    "pubdate",
    "created_at",
    "updated_at",
    "datepublished",
    "publication_year",
)
LICENSE_FIELDS = ("license", "licence", "license_url", "rights")
CONTENT_FIELDS = set(TEXT_FIELDS) | {"abstract_inverted_index"}


def normalize_text(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    value = html.unescape(value)
    value = re.sub(r"\s+", " ", value).strip()
    return re.sub(r"\s+([,.;:!?])", r"\1", value)


def _first_string(record: dict[str, Any], names: Iterable[str]) -> str | None:
    lowered = {str(key).lower(): value for key, value in record.items()}
    for name in names:
        value = lowered.get(name.lower())
        if isinstance(value, str) and normalize_text(value):
            return normalize_text(value)
        if isinstance(value, list):
            values = []
            for item in value:
                if isinstance(item, str):
                    values.append(normalize_text(item))
                elif isinstance(item, dict):
                    for nested_key in ("display_name", "name", "value"):
                        nested = item.get(nested_key)
                        if isinstance(nested, str) and normalize_text(nested):
                            values.append(normalize_text(nested))
                            break
                    else:
                        nested_author = item.get("author")
                        if isinstance(nested_author, dict):
                            nested_name = nested_author.get("display_name") or nested_author.get("name")
                            if isinstance(nested_name, str) and normalize_text(nested_name):
                                values.append(normalize_text(nested_name))
            if values:
                return "; ".join(values)
        if isinstance(value, dict):
            nested_value = value.get("value") or value.get("name")
            if isinstance(nested_value, str) and normalize_text(nested_value):
                return normalize_text(nested_value)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return str(value)
        isoformat = getattr(value, "isoformat", None)
        if callable(isoformat):
            return str(isoformat())
    return None


def records_from_json(value: Any) -> Iterator[dict[str, Any]]:
    """Yield records from common API wrappers and JSON collections."""
    if isinstance(value, list):
        for item in value:
            yield from records_from_json(item)
    elif isinstance(value, dict):
        lowered = {str(key).lower(): item for key, item in value.items()}
        for key in ("results", "items", "data", "works", "articles", "docs"):
            items = lowered.get(key)
            if isinstance(items, list):
                for item in items:
                    if isinstance(item, dict):
                        yield item
                return
        if not any(isinstance(lowered.get(field), str) for field in TEXT_FIELDS):
            for item in value.values():
                if isinstance(item, (dict, list)):
                    yield from records_from_json(item)
            return
        yield value


def text_from_record(record: dict[str, Any]) -> str:
    """Extract useful text, including nested open-data values."""
    parts: list[str] = []
    lowered = {str(key).lower(): value for key, value in record.items()}
    for field in TEXT_FIELDS:
        value = lowered.get(field)
        if isinstance(value, str):
            parts.append(value)
    inverted = lowered.get("abstract_inverted_index")
    if isinstance(inverted, dict):
        words: list[tuple[int, str]] = []
        for word, positions in inverted.items():
            if isinstance(positions, list):
                words.extend((position, word) for position in positions if isinstance(position, int))
        if words:
            parts.append(" ".join(word for _, word in sorted(words)))
    if not parts:
        ignored_keys = {"id", "url", "links", "license", "licence", "source", "doi"}

        def scalar_values(value: Any, key: str = "") -> Iterator[str]:
            if key.lower() in ignored_keys:
                return
            if isinstance(value, dict):
                for child_key, child in value.items():
                    yield from scalar_values(child, str(child_key))
            elif isinstance(value, list):
                for child in value:
                    yield from scalar_values(child, key)
            elif isinstance(value, (str, int, float)) and not isinstance(value, bool):
                text = normalize_text(str(value))
                if text and not text.startswith(("http://", "https://")):
                    yield text

        parts.extend(scalar_values(record))
    text = normalize_text(" ".join(parts))
    if re.search(r"</?(?:html|body|article|p|div|span|br|h[1-6]|a)\b", text, re.IGNORECASE):
        parser = HtmlParser()
        parser.feed(text)
        text = normalize_text(" ".join(parser.parts))
    return text


class FormatDetector:
    """Detect common text and document formats from MIME, filename, and bytes."""

    @staticmethod
    def detect(payload: bytes, filename: str = "", content_type: str = "") -> str:
        mime = content_type.split(";", 1)[0].strip().lower()
        path = urlparse(filename).path.lower()

        if payload.startswith(b"%PDF-") or mime == "application/pdf" or path.endswith(".pdf"):
            return "pdf"
        if payload.startswith(b"PAR1") or "parquet" in mime or path.endswith(".parquet"):
            return "parquet"
        if path.endswith((".warc.gz", ".wet.gz", ".warc", ".wet")) or mime in {
            "application/warc",
            "application/warc+gzip",
        }:
            return "warc"
        if path.endswith(".docx") or "wordprocessingml" in mime:
            return "docx"
        if payload.startswith(b"PK\x03\x04") and path.endswith(".docx"):
            return "docx"
        if path.endswith((".jsonl", ".ndjson")):
            return "jsonl"
        if "json" in mime or path.endswith(".json"):
            return "json"
        if "rss" in mime or path.endswith(".rss"):
            return "rss"
        if "atom" in mime or path.endswith(".atom"):
            return "atom"
        if "html" in mime or path.endswith((".html", ".htm")):
            return "html"
        if "xml" in mime or path.endswith(".xml"):
            return "xml"
        if "csv" in mime or path.endswith(".csv"):
            return "csv"

        prefix = payload[:4096].decode("utf-8-sig", errors="replace").lstrip().lower()
        if re.search(r"<!doctype\s+html|<html\b|<head\b|<body\b", prefix[:2048]):
            return "html"
        if prefix.startswith(("<?xml", "<rss", "<feed")):
            root_tag = prefix[:200]
            return "rss" if "<rss" in root_tag else "atom" if "<feed" in root_tag else "xml"
        if prefix.startswith(("{", "[")):
            return "jsonl" if path.endswith(".jsonl") else "json"
        if payload.startswith(b"PK\x03\x04"):
            try:
                with zipfile.ZipFile(io.BytesIO(payload)) as archive:
                    if "word/document.xml" in archive.namelist():
                        return "docx"
            except zipfile.BadZipFile:
                pass
        if "\n" in prefix and any(separator in prefix for separator in (",", "\t", ";")):
            try:
                csv.Sniffer().sniff(prefix[:2048])
            except csv.Error:
                pass
            else:
                return "csv"
        return "txt"


class HtmlParser(HTMLParser):
    """Extract visible page text, metadata, and links from HTML."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.links: list[str] = []
        self.metadata: dict[str, str] = {}
        self._ignored_depth = 0
        self._inside_title = False
        self._title_parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attributes = {key.lower(): value for key, value in attrs if value is not None}
        if tag in {"script", "style", "noscript", "svg", "template"}:
            self._ignored_depth += 1
        if tag == "title":
            self._inside_title = True
        if tag == "a" and attributes.get("href"):
            self.links.append(attributes["href"])
        if tag == "meta":
            key = (
                attributes.get("name")
                or attributes.get("property")
                or attributes.get("http-equiv")
                or ""
            ).lower()
            content = normalize_text(attributes.get("content", ""))
            if key and content:
                self.metadata[key] = content

    def handle_endtag(self, tag: str) -> None:
        if tag == "title":
            self._inside_title = False
        if tag in {"script", "style", "noscript", "svg", "template"} and self._ignored_depth:
            self._ignored_depth -= 1

    def handle_data(self, data: str) -> None:
        text = data.strip()
        if not text:
            return
        if self._inside_title:
            self._title_parts.append(text)
        elif not self._ignored_depth:
            self.parts.append(text)

    def record(self, url: str) -> dict[str, Any]:
        record: dict[str, Any] = {
            "text": normalize_text(" ".join(self.parts)),
            "url": url,
        }
        title = normalize_text(" ".join(self._title_parts)) or self.metadata.get("og:title")
        author = self.metadata.get("author") or self.metadata.get("article:author")
        date = (
            self.metadata.get("article:published_time")
            or self.metadata.get("date")
            or self.metadata.get("dc.date")
        )
        license_value = self.metadata.get("license") or self.metadata.get("dc.rights")
        if title:
            record["title"] = title
        if author:
            record["author"] = author
        if date:
            record["date"] = date
        if license_value:
            record["license"] = license_value
        return record


class TextExtractor:
    @staticmethod
    def extract(record: dict[str, Any]) -> str:
        return text_from_record(record)


class MetadataExtractor:
    @staticmethod
    def extract(record: dict[str, Any]) -> dict[str, str | None]:
        return {
            "title": _first_string(record, TITLE_FIELDS),
            "author": _first_string(record, AUTHOR_FIELDS),
            "date": _first_string(record, DATE_FIELDS),
            "license": _first_string(record, LICENSE_FIELDS),
        }


class SchemaNormalizer:
    @staticmethod
    def normalize(record: dict[str, Any], source: dict[str, Any] | None = None) -> dict[str, Any]:
        source = source or {}
        metadata_source = dict(record.get("metadata", {})) if isinstance(record.get("metadata"), dict) else {}
        metadata_source.update(record)
        metadata = MetadataExtractor.extract(metadata_source)
        source_license = str(source.get("license") or "unknown")
        license_value = metadata["license"] or source_license
        source_url = str(source.get("url") or "")
        record_url = _first_string(record, ("url", "link", "permalink", "source_url"))
        text = TextExtractor.extract(record)
        output_metadata = dict(record.get("metadata", {})) if isinstance(record.get("metadata"), dict) else {}
        output_metadata.update({
            key: value
            for key, value in record.items()
            if key.lower() not in CONTENT_FIELDS and key.lower() != "metadata"
        })

        def json_safe(value: Any) -> Any:
            if value is None or isinstance(value, (str, int, float, bool)):
                return value
            if isinstance(value, dict):
                return {str(key): json_safe(item) for key, item in value.items()}
            if isinstance(value, (list, tuple)):
                return [json_safe(item) for item in value]
            return str(value)

        return {
            "text": text,
            "source": {
                "id": str(source.get("id") or "unknown"),
                "name": str(source.get("name") or source.get("id") or "unknown"),
                "url": record_url or source_url or "unknown",
                "collected_at": str(source.get("collected_at") or datetime.now(timezone.utc).isoformat()),
                "license": license_value,
            },
            "title": metadata["title"],
            "author": metadata["author"],
            "date": metadata["date"],
            "license": license_value,
            "metadata": json_safe(output_metadata),
        }


class DocumentValidator:
    REQUIRED_SOURCE_FIELDS = ("id", "name", "url", "collected_at", "license")

    @classmethod
    def validate(cls, document: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(document.get("text"), str) or not normalize_text(document["text"]):
            raise ValueError("Document 'text' must be a non-empty string.")
        if not isinstance(document.get("source"), dict):
            raise ValueError("Document 'source' must be an object.")
        for field in cls.REQUIRED_SOURCE_FIELDS:
            if not isinstance(document["source"].get(field), str):
                raise ValueError(f"Document source field {field!r} must be a string.")
            if not document["source"][field].strip():
                raise ValueError(f"Document source field {field!r} cannot be empty.")
        for field in ("title", "author", "date"):
            if document.get(field) is not None and not isinstance(document[field], str):
                raise ValueError(f"Document field {field!r} must be a string or null.")
        if not isinstance(document.get("license"), str):
            raise ValueError("Document 'license' must be a string.")
        if not isinstance(document.get("metadata"), dict):
            raise ValueError("Document 'metadata' must be an object.")
        return document


def _xml_record(element: ET.Element) -> dict[str, Any]:
    record: dict[str, Any] = {}
    for child in element:
        key = child.tag.split("}")[-1].lower()
        value = " ".join(part.strip() for part in child.itertext() if part.strip())
        if key == "link" and not value:
            value = child.attrib.get("href", "")
        if value:
            record[key] = value
    return record


def parse_payload(payload: bytes, content_type: str = "", filename: str = "") -> Iterator[dict[str, Any]]:
    """Read an in-memory downloaded file and yield source records."""
    kind = FormatDetector.detect(payload, filename, content_type)

    if kind == "pdf":
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise RuntimeError("PDF input needs pypdf; install it with: pip install pypdf") from exc
        reader = PdfReader(io.BytesIO(payload))
        document_metadata = reader.metadata or {}
        record: dict[str, Any] = {
            "text": "\n".join(page.extract_text() or "" for page in reader.pages),
            "title": document_metadata.get("/Title"),
            "author": document_metadata.get("/Author"),
            "date": document_metadata.get("/CreationDate"),
            "subject": document_metadata.get("/Subject"),
            "url": filename,
        }
        if text_from_record(record):
            yield record
        return

    if kind == "docx":
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            document = ET.fromstring(archive.read("word/document.xml"))
            try:
                properties = ET.fromstring(archive.read("docProps/core.xml"))
            except KeyError:
                properties = None
        record = {
            "text": " ".join(node.text or "" for node in document.iter() if node.tag.endswith("}t")),
            "url": filename,
        }
        if properties is not None:
            for node in properties:
                key = node.tag.split("}")[-1].lower()
                if key in {"title", "creator", "date", "created", "modified", "rights", "description"} and node.text:
                    target = {"creator": "author", "rights": "license", "created": "date", "modified": "date"}.get(key, key)
                    record[target] = node.text
        if text_from_record(record):
            yield record
        return

    if kind == "parquet":
        try:
            import pyarrow.parquet as parquet
        except ImportError as exc:
            raise RuntimeError("Parquet input needs pyarrow; install it with: pip install pyarrow") from exc
        table = parquet.read_table(io.BytesIO(payload))
        for record in table.to_pylist():
            if text_from_record(record):
                yield record
        return

    if kind == "warc":
        path = urlparse(filename).path.lower()
        decoded = gzip.decompress(payload) if path.endswith((".warc.gz", ".wet.gz")) else payload
        content = decoded.decode("utf-8", errors="replace")
        for block in re.split(r"(?=WARC/1\.0)", content):
            is_conversion = "WARC-Type: conversion" in block
            is_response = "WARC-Type: response" in block
            if not (is_conversion or is_response or path.endswith((".wet.gz", ".wet"))):
                continue
            body = re.split(r"\r?\n\r?\n", block, maxsplit=1)[-1]
            if is_response:
                body = re.split(r"\r?\n\r?\n", body, maxsplit=1)[-1]
            if is_response and "html" in block.lower():
                parser = HtmlParser()
                parser.feed(body)
                record = parser.record(filename)
            else:
                record = {"text": normalize_text(body), "url": filename}
            if text_from_record(record):
                yield record
        return

    text_payload = payload.decode("utf-8-sig", errors="replace")
    if kind == "jsonl":
        for line_number, line in enumerate(text_payload.splitlines(), start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at line {line_number}: {exc.msg}") from exc
            if isinstance(record, dict):
                yield record
        return

    if kind == "json":
        yield from records_from_json(json.loads(text_payload))
        return

    if kind in {"xml", "rss", "atom"}:
        root = ET.fromstring(text_payload)
        entries = [
            node
            for node in root.iter()
            if node.tag.split("}")[-1].lower() in {"item", "entry", "record", "document", "row"}
        ]
        if entries:
            for entry in entries:
                record = _xml_record(entry)
                if text_from_record(record):
                    yield record
        else:
            text = normalize_text(" ".join(root.itertext()))
            if text:
                yield {"text": text, "title": root.tag.split("}")[-1], "url": filename}
        return

    if kind == "html":
        parser = HtmlParser()
        parser.feed(text_payload)
        record = parser.record(filename)
        if text_from_record(record):
            yield record
        return

    if kind == "csv":
        for record in csv.DictReader(io.StringIO(text_payload)):
            if text_from_record(record):
                yield record
        return

    text = normalize_text(text_payload)
    if text:
        yield {"text": text, "url": filename}


class FileReader:
    """Read local source files and return validated normalized documents."""

    @staticmethod
    def read(path: Path, source: dict[str, Any] | None = None) -> Iterator[dict[str, Any]]:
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
        if path.suffix.lower() in {".txt", ".text"}:
            with path.open(encoding="utf-8-sig", errors="replace") as file:
                buffer: list[str] = []
                buffer_start = 1
                buffer_size = 0

                def normalized_chunk(end_line: int) -> dict[str, Any]:
                    return SchemaNormalizer.normalize(
                        {
                            "text": " ".join(buffer),
                            "line_start": buffer_start,
                            "line_end": end_line,
                            "url": str(path.resolve()),
                        },
                        source_info,
                    )

                for line_number, line in enumerate(file, start=1):
                    text = line.strip()
                    if text:
                        if not buffer:
                            buffer_start = line_number
                        buffer.append(text)
                        buffer_size += len(text)
                    if (not text or buffer_size >= 50_000) and buffer:
                        document = normalized_chunk(line_number)
                        yield DocumentValidator.validate(document)
                        buffer = []
                        buffer_size = 0
                if buffer:
                    document = normalized_chunk(line_number)
                    yield DocumentValidator.validate(document)
            return

        if path.suffix.lower() in {".jsonl", ".ndjson"}:
            with path.open(encoding="utf-8-sig") as file:
                for line_number, line in enumerate(file, start=1):
                    if not line.strip():
                        continue
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise ValueError(f"Invalid JSONL at {path}:{line_number}: {exc.msg}") from exc
                    if not isinstance(record, dict):
                        raise ValueError(f"Expected a JSON object at {path}:{line_number}.")
                    document = SchemaNormalizer.normalize(record, source_info)
                    yield DocumentValidator.validate(document)
            return

        if path.suffix.lower() == ".csv":
            with path.open(encoding="utf-8-sig", newline="") as file:
                for record in csv.DictReader(file):
                    if text_from_record(record):
                        document = SchemaNormalizer.normalize(record, source_info)
                        yield DocumentValidator.validate(document)
            return

        if path.suffix.lower() == ".parquet":
            try:
                import pyarrow.parquet as parquet
            except ImportError as exc:
                raise RuntimeError("Parquet input needs pyarrow; install it with: pip install pyarrow") from exc
            parquet_file = parquet.ParquetFile(path)
            for batch in parquet_file.iter_batches():
                for record in batch.to_pylist():
                    document = SchemaNormalizer.normalize(record, source_info)
                    if text_from_record(record):
                        yield DocumentValidator.validate(document)
            return

        payload = path.read_bytes()
        for record in parse_payload(payload, filename=str(path), content_type=""):
            document = SchemaNormalizer.normalize(record, source_info)
            yield DocumentValidator.validate(document)


class DatasetReader:
    """Stream a Hugging Face dataset into the common document schema."""

    @staticmethod
    def read(
        dataset_id: str,
        split: str = "train",
        limit: int = 0,
        source: dict[str, Any] | None = None,
    ) -> Iterator[dict[str, Any]]:
        try:
            from datasets import load_dataset
        except ImportError as exc:
            raise RuntimeError("Hugging Face input needs datasets; install it with: pip install -r requirements.txt") from exc
        source_info = {
            "id": dataset_id,
            "name": dataset_id,
            "url": f"https://huggingface.co/datasets/{dataset_id}",
            "license": "unknown",
            **(source or {}),
        }
        dataset = load_dataset(dataset_id, split=split, streaming=True)
        count = 0
        for record in dataset:
            if not isinstance(record, dict) or not text_from_record(record):
                continue
            document = SchemaNormalizer.normalize(record, source_info)
            yield DocumentValidator.validate(document)
            count += 1
            if limit and count >= limit:
                return


class DataReader:
    """Facade for local files, downloaded payloads, and Hugging Face datasets."""

    @staticmethod
    def read_file(path: Path, source: dict[str, Any] | None = None) -> Iterator[dict[str, Any]]:
        return FileReader.read(path, source)

    @staticmethod
    def read_payload(
        payload: bytes,
        filename: str = "",
        content_type: str = "",
        source: dict[str, Any] | None = None,
    ) -> Iterator[dict[str, Any]]:
        source_info = source or {
            "id": "download",
            "name": urlparse(filename).hostname or Path(filename).name or "download",
            "url": filename,
            "license": "unknown",
        }
        for record in parse_payload(payload, content_type, filename):
            document = SchemaNormalizer.normalize(record, source_info)
            yield DocumentValidator.validate(document)

    @staticmethod
    def read_huggingface(
        dataset_id: str,
        split: str = "train",
        limit: int = 0,
        source: dict[str, Any] | None = None,
    ) -> Iterator[dict[str, Any]]:
        return DatasetReader.read(dataset_id, split, limit, source)
