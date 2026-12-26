"""XML extractor: one ExtractionRecord per element with text content."""

from __future__ import annotations

from typing import Any, Iterator

from ..format_detector import FormatDetector
from ..text_extractor import extract_text

from data_engine.readers.extractors._base import BaseExtractor, ExtractionRecord


class XmlExtractor(BaseExtractor):
    """Extracts records from XML (RSS/Atom/generic)."""

    @property
    def name(self) -> str:
        return "xml"

    def supports(self, payload: bytes, filename: str = "", content_type: str = "") -> bool:
        return FormatDetector.detect(payload, filename, content_type) in {"xml", "rss", "atom"}

    def extract(
        self,
        payload: bytes,
        filename: str = "",
        content_type: str = "",
        source_metadata: dict[str, Any] | None = None,
    ) -> Iterator[ExtractionRecord]:
        meta = dict(source_metadata or {})
        meta["extraction_method"] = "xml"
        from xml.etree import ElementTree as ET

        try:
            root = ET.fromstring(payload.decode("utf-8-sig"))
        except (ET.ParseError, UnicodeDecodeError) as exc:
            raise ValueError(f"Invalid XML payload: {exc}") from exc

        # If the content type says Atom, prefer Atom entry parsing.
        ct = (content_type or "").lower()
        if "atom" in ct:
            yield from self._extract_atom(root, meta)
            return
        if "rss" in ct:
            yield from self._extract_rss(root, meta)
            return

        ns = "{http://www.w3.org/2005/Atom}"
        items: list[dict[str, Any]] = []

        def _walk(node: ET.Element, record: dict[str, Any]) -> None:
            tag = node.tag.split("}")[-1].lower()
            text = (node.text or "").strip()
            if tag in {"title", "headline", "name"} and not record.get("title"):
                record["title"] = text
            elif tag in {"author", "dc:creator"} and not record.get("author"):
                record["author"] = text
            elif tag in {"link", "url", "permalink"} and not record.get("url"):
                record["url"] = text
            for child in node:
                _walk(child, record)

        # Atom entries / RSS items
        for entry in root.iter(f"{ns}entry"):
            record: dict[str, Any] = {}
            _walk(entry, record)
            record["text"] = " ".join([v for v in [record.get("content"), record.get("summary"), record.get("description")] if v])
            items.append(record)

        for item in root.iter("item"):
            record: dict[str, Any] = {}
            _walk(item, record)
            record["text"] = record.get("description", "")
            items.append(record)

        if not items:
            record: dict[str, Any] = {}
            _walk(root, record)
            record["text"] = extract_text(record) or (root.text or "").strip()
            items.append(record)

        for idx, record in enumerate(items, 1):
            if not extract_text(record):
                continue
            yield ExtractionRecord(
                text=extract_text(record),
                title=record.get("title"),
                author=record.get("author"),
                extraction_method="xml",
                metadata={**meta, **{k: v for k, v in record.items() if k not in {"text", "title", "author"}}},
                original_record_id=record.get("url") or f"xml-{idx}",
            )
