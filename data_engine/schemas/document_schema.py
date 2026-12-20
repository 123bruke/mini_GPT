"""Canonical document shapes shared by collectors, readers, and storage."""

from __future__ import annotations

from typing import Any, TypedDict


class SourceMetadata(TypedDict):
    id: str
    name: str
    url: str
    collected_at: str
    license: str


class Document(TypedDict):
    text: str
    source: SourceMetadata
    title: str | None
    author: str | None
    date: str | None
    license: str
    metadata: dict[str, Any]


DOCUMENT_FIELDS = frozenset({"text", "source", "title", "author", "date", "license", "metadata"})
SOURCE_FIELDS = ("id", "name", "url", "collected_at", "license")
