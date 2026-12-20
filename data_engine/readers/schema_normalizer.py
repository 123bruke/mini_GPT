"""Convert parsed records into the canonical document shape."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from ..schemas.document_schema import Document
from .metadata_extractor import extract_metadata
from .text_extractor import CONTENT_FIELDS, extract_text


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return str(value)


def normalize_document(
    record: dict[str, Any],
    source: dict[str, Any] | None = None,
) -> Document:
    source = source or {}
    metadata_source = dict(record.get("metadata", {})) if isinstance(record.get("metadata"), dict) else {}
    metadata_source.update(record)
    extracted = extract_metadata(metadata_source)
    license_value = extracted["license"] or str(source.get("license") or "unknown")
    record_url_value = record.get("url") or record.get("link") or record.get("permalink")
    record_url = record_url_value.strip() if isinstance(record_url_value, str) else None
    source_url = record_url or str(source.get("url") or "unknown")
    output_metadata = dict(record.get("metadata", {})) if isinstance(record.get("metadata"), dict) else {}
    output_metadata.update(
        {
            str(key): value
            for key, value in record.items()
            if str(key).lower() not in CONTENT_FIELDS and str(key).lower() != "metadata"
        }
    )
    return {
        "text": extract_text(record),
        "source": {
            "id": str(source.get("id") or "unknown"),
            "name": str(source.get("name") or source.get("id") or "unknown"),
            "url": source_url,
            "collected_at": str(source.get("collected_at") or datetime.now(timezone.utc).isoformat()),
            "license": license_value,
        },
        "title": extracted["title"],
        "author": extracted["author"],
        "date": extracted["date"],
        "license": license_value,
        "metadata": _json_safe(output_metadata),
    }

