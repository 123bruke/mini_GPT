"""Format detection from signatures, names, and MIME types."""

from __future__ import annotations

import csv
import io
import re
import zipfile
from urllib.parse import urlparse


class FormatDetector:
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
        if payload.startswith(b"PK\x03\x04"):
            try:
                with zipfile.ZipFile(io.BytesIO(payload)) as archive:
                    if "word/document.xml" in archive.namelist():
                        return "docx"
            except zipfile.BadZipFile:
                pass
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
            return "rss" if "<rss" in prefix[:200] else "atom" if "<feed" in prefix[:200] else "xml"
        if prefix.startswith(("{", "[")):
            return "json"
        if "\n" in prefix and any(separator in prefix for separator in (",", "\t", ";")):
            try:
                csv.Sniffer().sniff(prefix[:2048])
            except csv.Error:
                pass
            else:
                return "csv"
        return "txt"
