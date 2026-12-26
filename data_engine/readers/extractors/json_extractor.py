"""JSON extractor: one ExtractionRecord per top-level object."""

from __future__ import annotations

import json
from typing import Any, Iterator

from ..text_extractor import extract_text

from data_engine.readers.extractors._base import BaseExtractor, ExtractionRecord


class JsonExtractor(BaseExtractor):
    """Extracts text from JSON objects (files or payloads)."""

    @property
    def name(self) -> str:
        return "json"

    def supports(self, payload: bytes, filename: str = "", content_type: str = "") -> bool:
        from ..format_detector import FormatDetector
        return FormatDetector.detect(payload, filename, content_type) in {"json"}

    def extract(
        self,
        payload: bytes,
        filename: str = "",
        content_type: str = "",
        source_metadata: dict[str, Any] | None = None,
    ) -> Iterator[ExtractionRecord]:
        meta = dict(source_metadata or {})
        meta["extraction_method"] = "json"

        def _objects(value: Any) -> list[dict[str, Any]]:
            objects: list[dict[str, Any]] = []
            if isinstance(value, dict):
                objects.append(value)
                for child in value.values():
                    objects.extend(_objects(child))
            elif isinstance(value, list):
                for child in value:
                    objects.extend(_objects(child))
            return objects

        try:
            data = json.loads(payload.decode("utf-8-sig"))
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise ValueError(f"Invalid JSON payload: {exc}") from exc

        if isinstance(data, dict):
            objects = [data]
        elif isinstance(data, list):
            objects = data
        else:
            raise ValueError("JSON payload must be an object or array at top level.")

        for idx, obj in enumerate(objects, 1):
            if not isinstance(obj, dict):
                continue
            if not extract_text(obj):
                continue
            record_id = obj.get("id") or obj.get("URL") or obj.get("url") or f"json-{idx}"
            yield ExtractionRecord(
                text=extract_text(obj),
                title=obj.get("title") or obj.get("headline"),
                author=obj.get("author") or obj.get("authors"),
                extraction_method="json",
                metadata=dict(meta, **{k: v for k, v in obj.items() if k not in {"text", "title", "author"}}),
                original_record_id=str(record_id),
            )
