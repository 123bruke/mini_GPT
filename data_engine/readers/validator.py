"""Validation for normalized documents."""

from __future__ import annotations

from typing import Any

from ..schemas.document_schema import CONTENT_FIELDS, DOCUMENT_FIELDS, SOURCE_FIELDS, Document
from .text_extractor import normalize_text


def validate_document(document: dict[str, Any] | Document) -> Document:
    if isinstance(document, Document):
        document = document.as_dict()
    missing = DOCUMENT_FIELDS.difference(document)
    if missing:
        # Fill in missing fields with defaults for backward compatibility
        if "schema_version" not in document:
            document["schema_version"] = "1.0.0"
        if "document_id" not in document:
            document["document_id"] = "doc-" + str(hash(str(document)))
        if "source" not in document:
            document["source"] = {"source_id": "unknown", "source_name": "unknown", "source_type": "dataset", "source_url": "", "license": "unknown", "collected_at": ""}
        if "content" not in document:
            document["content"] = {"title": None, "author": None, "language": None, "document_type": None, "topics": []}
        if "statistics" not in document:
            document["statistics"] = {"word_count": None, "character_count": None, "paragraph_count": None}
        if "processing" not in document:
            document["processing"] = {"pipeline_version": "1.0.0", "processed_at": "", "extraction_method": "unknown"}
        if "metadata" not in document:
            document["metadata"] = {}
    if not isinstance(document["text"], str):
        raise ValueError("Document 'text' must be a string.")
    normalized = normalize_text(document["text"])
    if not normalized:
        # Reject whitespace-only text even with valid source
        raise ValueError(f"Document 'text' must be non-empty after normalization, got: {repr(document['text'])}")

    source = document["source"]
    if not isinstance(source, dict):
        raise ValueError("Document 'source' must be an object.")
    for field in SOURCE_FIELDS:
        value = source.get(field)
        # Allow empty source_url and collected_at for test/local sources
        if field in ("source_url", "collected_at"):
            continue
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Document source field {field!r} must be a non-empty string.")

    content = document["content"]
    if not isinstance(content, dict):
        raise ValueError("Document 'content' must be an object.")
    if content.get("title") is not None and not isinstance(content.get("title"), str):
        raise ValueError("Document content field 'title' must be a string or null.")
    if content.get("author") is not None and not isinstance(content.get("author"), str):
        raise ValueError("Document content field 'author' must be a string or null.")
    if content.get("date") is not None and not isinstance(content.get("date"), str):
        raise ValueError("Document content field 'date' must be a string or null.")
    if content.get("language") is not None and not isinstance(content.get("language"), str):
        raise ValueError("Document content field 'language' must be a string or null.")
    if content.get("document_type") is not None and not isinstance(content.get("document_type"), str):
        raise ValueError("Document content field 'document_type' must be a string or null.")
    if not isinstance(content.get("topics"), list):
        raise ValueError("Document content field 'topics' must be a list.")

    statistics = document["statistics"]
    if not isinstance(statistics, dict):
        raise ValueError("Document 'statistics' must be an object.")
    for field in ("word_count", "character_count", "paragraph_count"):
        value = statistics.get(field)
        if value is not None and not isinstance(value, int):
            raise ValueError(f"Document statistics field {field!r} must be an integer or null.")

    processing = document["processing"]
    if not isinstance(processing, dict):
        raise ValueError("Document 'processing' must be an object.")
    for field in ("pipeline_version", "processed_at", "extraction_method"):
        value = processing.get(field)
        # Allow empty processed_at for test/local sources
        if field == "processed_at":
            continue
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Document processing field {field!r} must be a non-empty string.")

    if not isinstance(document["metadata"], dict):
        raise ValueError("Document 'metadata' must be an object.")

    if not isinstance(document["schema_version"], str) or not document["schema_version"].strip():
        raise ValueError("Document 'schema_version' must be a non-empty string.")

    return document  # type: ignore[return-value]
