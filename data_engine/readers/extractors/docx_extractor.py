"""DOCX extractor: text from DOCX payloads."""

from __future__ import annotations

import io
import zipfile
from typing import Any, Iterator

from ..format_detector import FormatDetector

from data_engine.readers.extractors._base import BaseExtractor, ExtractionRecord


class DocxExtractor(BaseExtractor):
    """Extracts text from a DOCX payload."""

    @property
    def name(self) -> str:
        return "docx"

    def supports(self, payload: bytes, filename: str = "", content_type: str = "") -> bool:
        return FormatDetector.detect(payload, filename, content_type) == "docx"

    def extract(
        self,
        payload: bytes,
        filename: str = "",
        content_type: str = "",
        source_metadata: dict[str, Any] | None = None,
    ) -> Iterator[ExtractionRecord]:
        if not zipfile.is_zipfile(io.BytesIO(payload)):
            raise ValueError("DOCX payload is not a valid ZIP/DOCX file.")
        meta = dict(source_metadata or {})
        meta["extraction_method"] = "docx"
        try:
            with zipfile.ZipFile(io.BytesIO(payload)) as archive:
                xml = archive.read("word/document.xml").decode("utf-8", errors="replace")
        except KeyError as exc:
            raise ValueError("DOCX payload is missing word/document.xml") from exc
        except zipfile.BadZipFile as exc:
            raise ValueError(f"DOCX payload is not a valid ZIP file: {exc}") from exc

        from xml.etree import ElementTree as ET
        ns = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
        root = ET.fromstring(xml)
        parts: list[str] = []
        for paragraph in root.iter(f"{ns}p"):
            runs = [node.text or "" for node in paragraph.iter(f"{ns}t")]
            line = "".join(runs)
            if line.strip():
                parts.append(line)
        text = "\n\n".join(parts)
        if not text.strip():
            return
        yield ExtractionRecord(
            text=text,
            extraction_method="docx",
            metadata={**meta},
            original_record_id=filename or "docx-unknown",
        )
