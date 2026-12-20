"""Conservative text cleanup that preserves words and punctuation."""

from __future__ import annotations

from typing import Any

from ..readers.text_extractor import normalize_text


def clean_text(text: str) -> str:
    return normalize_text(text)


def clean_document(document: dict[str, Any]) -> dict[str, Any]:
    cleaned = dict(document)
    cleaned["text"] = clean_text(str(document.get("text", "")))
    return cleaned
