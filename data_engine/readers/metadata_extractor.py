"""Extract common provenance and authorship fields from source records."""

from __future__ import annotations

from typing import Any, Iterable


ALIASES = {
    "title": ("title", "headline", "display_name", "work_title", "name", "label"),
    "author": ("author", "authors", "creator", "byline", "author_name", "dc:creator"),
    "date": ("date", "published", "published_at", "pubdate", "created_at", "updated_at", "datepublished", "publication_year"),
    "license": ("license", "licence", "license_url", "rights"),
}


def _value(record: dict[str, Any], names: Iterable[str]) -> str | None:
    lowered = {str(key).lower(): value for key, value in record.items()}
    for name in names:
        value = lowered.get(name)
        if isinstance(value, str) and value.strip():
            return value.strip()
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return str(value)
        if isinstance(value, dict):
            nested = value.get("value") or value.get("name") or value.get("display_name")
            if isinstance(nested, str) and nested.strip():
                return nested.strip()
        if isinstance(value, list):
            authors = []
            for item in value:
                if isinstance(item, str):
                    authors.append(item.strip())
                elif isinstance(item, dict):
                    author = item.get("author") if isinstance(item.get("author"), dict) else item
                    name_value = author.get("name") or author.get("display_name") or author.get("value")
                    if isinstance(name_value, str) and name_value.strip():
                        authors.append(name_value.strip())
            if authors:
                return "; ".join(authors)
        isoformat = getattr(value, "isoformat", None)
        if callable(isoformat):
            return str(isoformat())
    return None


def extract_metadata(record: dict[str, Any]) -> dict[str, str | None]:
    return {field: _value(record, aliases) for field, aliases in ALIASES.items()}
