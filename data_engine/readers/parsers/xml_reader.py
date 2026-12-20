"""XML, RSS, and Atom record extraction."""

from __future__ import annotations

from typing import Any, Iterator
import xml.etree.ElementTree as ET


ENTRY_TAGS = {"item", "entry", "record", "document", "row"}


def _record(element: ET.Element) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for child in element:
        key = child.tag.split("}")[-1].lower()
        value = " ".join(text.strip() for text in child.itertext() if text.strip())
        if key == "link" and not value:
            value = child.attrib.get("href", "")
        if value:
            result[key] = value
    return result


def read_xml(payload: bytes, source_url: str = "") -> Iterator[dict[str, Any]]:
    root = ET.fromstring(payload)
    entries = [node for node in root.iter() if node.tag.split("}")[-1].lower() in ENTRY_TAGS]
    if entries:
        for entry in entries:
            record = _record(entry)
            record.setdefault("url", source_url)
            yield record
    else:
        text = " ".join(part.strip() for part in root.itertext() if part.strip())
        if text:
            yield {"text": text, "title": root.tag.split("}")[-1], "url": source_url}
