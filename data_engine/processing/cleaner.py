"""Conservative text cleanup that preserves words and punctuation."""

from __future__ import annotations

from typing import Any

from data_engine.schemas.document_schema import Document
from ..readers.text_extractor import normalize_text


def clean_text(text: str) -> str:
    return normalize_text(text)


def clean_document(document: dict[str, Any] | Document) -> dict[str, Any]:
    if isinstance(document, Document):
        document = document.as_dict()
    cleaned = dict(document)
    cleaned["text"] = clean_text(str(document.get("text", "")))
    return cleaned
