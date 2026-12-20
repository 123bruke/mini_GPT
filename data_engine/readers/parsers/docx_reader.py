"""DOCX document and core-property extraction."""

from __future__ import annotations

import io
from typing import Any, Iterator
import xml.etree.ElementTree as ET
import zipfile


def read_docx(payload: bytes, source_url: str = "") -> Iterator[dict[str, Any]]:
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        document = ET.fromstring(archive.read("word/document.xml"))
        try:
            properties = ET.fromstring(archive.read("docProps/core.xml"))
        except KeyError:
            properties = None
    record: dict[str, Any] = {
        "text": " ".join(node.text or "" for node in document.iter() if node.tag.endswith("}t")),
        "url": source_url,
    }
    if properties is not None:
        for node in properties:
            key = node.tag.split("}")[-1].lower()
            if key in {"title", "creator", "date", "created", "modified", "rights", "description"} and node.text:
                target = {"creator": "author", "rights": "license", "created": "date", "modified": "date"}.get(key, key)
                record[target] = node.text
    if record["text"].strip():
        yield record
