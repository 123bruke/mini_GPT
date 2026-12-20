"""Validation for normalized documents."""

from __future__ import annotations

from typing import Any

from ..schemas.document_schema import DOCUMENT_FIELDS, SOURCE_FIELDS, Document
from .text_extractor import normalize_text


def validate_document(document: dict[str, Any]) -> Document:
    missing = DOCUMENT_FIELDS.difference(document)
    if missing:
        raise ValueError(f"Document is missing fields: {', '.join(sorted(missing))}.")
    if not isinstance(document["text"], str) or not normalize_text(document["text"]):
        raise ValueError("Document 'text' must be a non-empty string.")
    source = document["source"]
    if not isinstance(source, dict):
        raise ValueError("Document 'source' must be an object.")
    for field in SOURCE_FIELDS:
        value = source.get(field)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Document source field {field!r} must be a non-empty string.")
    for field in ("title", "author", "date"):
        if document[field] is not None and not isinstance(document[field], str):
            raise ValueError(f"Document field {field!r} must be a string or null.")
    if not isinstance(document["license"], str):
        raise ValueError("Document 'license' must be a string.")
    if not isinstance(document["metadata"], dict):
        raise ValueError("Document 'metadata' must be an object.")
    return document  # type: ignore[return-value]
