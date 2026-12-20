"""Optional basic document-quality checks; filtering is opt-in."""

from __future__ import annotations

from typing import Any


def quality_issues(document: dict[str, Any], min_characters: int = 20) -> list[str]:
    text = document.get("text")
    if not isinstance(text, str) or not text.strip():
        return ["empty_text"]
    issues: list[str] = []
    if len(text.strip()) < min_characters:
        issues.append("too_short")
    if len(set(text.strip())) <= 2:
        issues.append("low_character_diversity")
    return issues


def is_quality_document(document: dict[str, Any], min_characters: int = 20) -> bool:
    return not quality_issues(document, min_characters)
