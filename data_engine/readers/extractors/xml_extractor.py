"""XML extractor: one ExtractionRecord per element with text content.

Supports Atom entries, RSS items, and generic XML documents. The extractor
prefers a content_type hint (application/atom+xml, application/rss+xml) but
also falls back to tag-based detection.
"""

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

        ct = (content_type or "").lower()
        if "atom" in ct or (root.tag.endswith("feed") and any(root.iter(f"{ATOM_NS}entry"))):
            yield from self._extract_atom(root, meta)
            return
        if "rss" in ct or root.tag.lower().endswith("rss"):
            yield from self._extract_rss(root, meta)
            return

        # Generic XML: walk for elements with text content.
        items = self._generic_items(root)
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

    def _extract_atom(self, root: Any, meta: dict[str, Any]) -> Iterator[ExtractionRecord]:
        from xml.etree import ElementTree as ET

        ns = "{http://www.w3.org/2005/Atom}"
        for entry in root.iter(f"{ns}entry"):
            record: dict[str, Any] = {}
            self._atom_record(entry, record)
            body = " ".join([v for v in [record.get("content"), record.get("summary"), record.get("description")] if v])
            record["text"] = body
            if not extract_text(record):
                continue
            yield ExtractionRecord(
                text=extract_text(record),
                title=record.get("title"),
                author=record.get("author"),
                extraction_method="xml",
                metadata={
                    **meta,
                    **{k: v for k, v in record.items() if k not in {"text", "title", "author"}},
                },
                original_record_id=record.get("url") or f"atom-entry-{abs(hash(entry)) & 0xffffffff:08x}",
            )

    def _atom_record(self, node: Any, record: dict[str, Any]) -> None:
        from xml.etree import ElementTree as ET

        ns = "{http://www.w3.org/2005/Atom}"
        tag = node.tag.split("}")[-1].lower()
        text = (node.text or "").strip()
        if tag == "title" and not record.get("title"):
            record["title"] = text
        elif tag in {"author", "contributor"} and not record.get("author"):
            name = self._atom_name(node)
            if name:
                record["author"] = name
        elif tag in {"link", "id"} and not record.get("url"):
            href = node.get("href") or node.get("hreflang") or text
            if href:
                record["url"] = href
        elif tag == "content" and not record.get("content"):
            record["content"] = text
        elif tag == "summary" and not record.get("summary"):
            record["summary"] = text
        for child in node:
            self._atom_record(child, record)

    @staticmethod
    def _atom_name(node: Any) -> str | None:
        from xml.etree import ElementTree as ET

        ns = "{http://www.w3.org/2005/Atom}"
        name = node.text or node.get("name") or node.get("uri") or node.get("email")
        if isinstance(name, str) and name.strip():
            return name.strip()
        for child in node.iter(f"{ns}name"):
            n = child.text or ""
            if isinstance(n, str) and n.strip():
                return n.strip()
        return None

    def _extract_rss(self, root: Any, meta: dict[str, Any]) -> Iterator[ExtractionRecord]:
        items = list(root.iter("item"))
        if not items:
            items = [root]
        for idx, item in enumerate(items, 1):
            record: dict[str, Any] = {}
            self._rss_record(item, record)
            record["text"] = record.get("description", "")
            if not extract_text(record):
                continue
            yield ExtractionRecord(
                text=extract_text(record),
                title=record.get("title"),
                author=record.get("author"),
                extraction_method="xml",
                metadata={
                    **meta,
                    **{k: v for k, v in record.items() if k not in {"text", "title", "author"}},
                },
                original_record_id=record.get("url") or f"rss-item-{idx}",
            )

    def _rss_record(self, node: Any, record: dict[str, Any]) -> None:
        from xml.etree import ElementTree as ET

        tag = node.tag.split("}")[-1].lower()
        text = (node.text or "").strip()
        if tag in {"title", "headline"} and not record.get("title"):
            record["title"] = text
        elif tag in {"author", "dc:creator"} and not record.get("author"):
            record["author"] = text
        elif tag in {"link", "url", "permalink"} and not record.get("url"):
            record["url"] = text
        elif tag in {"description", "content:encoded"} and not record.get("description"):
            record["description"] = text
        for child in node:
            self._rss_record(child, record)

    @staticmethod
    def _generic_items(root: Any) -> list[dict[str, Any]]:
        """Walk XML and produce a small list of record dicts with text content."""
        items: list[dict[str, Any]] = []
        from xml.etree import ElementTree as ET

        def _walk(node: ET.Element, record: dict[str, Any], depth: int = 0) -> None:
            tag = node.tag.split("}")[-1].lower()
            text = (node.text or "").strip()
            if depth == 0 and (tag in {"item", "entry"} or node.attrib):
                items.append(record)
                record = {}
            if tag in {"title", "headline", "name"} and not record.get("title"):
                record["title"] = text
            elif tag in {"author", "dc:creator"} and not record.get("author"):
                record["author"] = text
            elif tag in {"link", "url", "permalink"} and not record.get("url"):
                record["url"] = text
            elif tag in {"description", "content", "summary"} and not record.get("description"):
                record["description"] = text
            for child in node:
                _walk(child, record, depth + 1)

        _walk(root, {})
        if not items:
            record: dict[str, Any] = {}
            _walk(root, record)
            items.append(record)
        return items


ATOM_NS = "{http://www.w3.org/2005/Atom}"
