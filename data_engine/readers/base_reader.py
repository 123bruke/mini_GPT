"""Format dispatch for downloaded or in-memory source payloads."""

from __future__ import annotations

import gzip
import re
from typing import Any, Iterator
from urllib.parse import urlparse

from .format_detector import FormatDetector
from .parsers.csv_reader import read_csv
from .parsers.docx_reader import read_docx
from .parsers.html_reader import HtmlParser, parse_html
from .parsers.json_reader import read_json, records_from_json
from .parsers.parquet_reader import read_parquet_bytes
from .parsers.pdf_reader import read_pdf
from .parsers.text_reader import read_text
from .parsers.xml_reader import read_xml
from .text_extractor import normalize_text


def parse_warc(payload: bytes, filename: str) -> Iterator[dict[str, Any]]:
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
            record = parse_html(body, filename)
        else:
            record = {"text": normalize_text(body), "url": filename}
        if normalize_text(str(record.get("text", ""))):
            yield record


def parse_payload(payload: bytes, content_type: str = "", filename: str = "") -> Iterator[dict[str, Any]]:
    kind = FormatDetector.detect(payload, filename, content_type)
    if kind == "html":
        yield parse_html(payload, filename)
    elif kind == "pdf":
        yield from read_pdf(payload, filename)
    elif kind == "docx":
        yield from read_docx(payload, filename)
    elif kind == "json":
        yield from read_json(payload, filename)
    elif kind in {"xml", "rss", "atom"}:
        yield from read_xml(payload, filename)
    elif kind == "csv":
        yield from read_csv(payload)
    elif kind == "parquet":
        yield from read_parquet_bytes(payload)
    elif kind == "warc":
        yield from parse_warc(payload, filename)
    else:
        yield from read_text(payload, filename)


class BaseReader:
    """Public format-aware payload reader."""

    def __init__(self) -> None:
        self.format_detector = FormatDetector()

    def detect_format(self, payload: bytes, filename: str = "", content_type: str = "") -> str:
        return self.format_detector.detect(payload, filename, content_type)

    def read_bytes(
        self,
        payload: bytes,
        filename: str = "",
        content_type: str = "",
    ) -> Iterator[dict[str, Any]]:
        return parse_payload(payload, content_type, filename)
