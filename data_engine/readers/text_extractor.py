"""Canonical text normalization and content extraction."""

from __future__ import annotations

import html
import re
from typing import Any, Iterator


TEXT_FIELDS = (
    "title",
    "text",
    "content",
    "content:encoded",
    "abstract",
    "summary",
    "description",
    "extract",
    "snippet",
    "notes",
)
CONTENT_FIELDS = set(TEXT_FIELDS) | {"abstract_inverted_index"}


def normalize_text(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    value = html.unescape(value)
    value = re.sub(r"\s+", " ", value).strip()
    return re.sub(r"\s+([,.;:!?])", r"\1", value)


def extract_text(record: dict[str, Any]) -> str:
    lowered = {str(key).lower(): value for key, value in record.items()}
    parts = [
        value
        for field in TEXT_FIELDS
        if isinstance((value := lowered.get(field)), str)
    ]
    inverted = lowered.get("abstract_inverted_index")
    if isinstance(inverted, dict):
        words = [
            (position, word)
            for word, positions in inverted.items()
            if isinstance(positions, list)
            for position in positions
            if isinstance(position, int)
        ]
        if words:
            parts.append(" ".join(word for _, word in sorted(words)))
    if not parts:
        ignored = {"id", "url", "links", "license", "licence", "source", "doi"}

        def scalars(value: Any, key: str = "") -> Iterator[str]:
            if key.lower() in ignored:
                return
            if isinstance(value, dict):
                for child_key, child in value.items():
                    yield from scalars(child, str(child_key))
            elif isinstance(value, (list, tuple)):
                for child in value:
                    yield from scalars(child, key)
            elif isinstance(value, (str, int, float)) and not isinstance(value, bool):
                text = normalize_text(str(value))
                if text and not text.startswith(("http://", "https://")):
                    yield text

        parts.extend(scalars(record))
    text = normalize_text(" ".join(parts))
    if re.search(r"</?(?:html|body|article|p|div|span|br|h[1-6]|a)\b", text, re.IGNORECASE):
        from .parsers.html_reader import parse_html

        text = parse_html(text).get("text", "")
    return text
