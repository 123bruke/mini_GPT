"""Canonical document shapes shared by collectors, readers, and storage."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal


# ---------------------------------------------------------------------------
# Product document schema
#
# Every document that enters the data engine must follow this schema. It is
# the single contract between collectors, readers, validators, storage and
# training export.
# ---------------------------------------------------------------------------


# Field roles
SOURCE_ROLE: Literal["required"] = "required"
TEXT_ROLE: Literal["required"] = "required"
TITLE_ROLE: Literal["optional"] = "optional"
AUTHOR_ROLE: Literal["optional"] = "optional"
DATE_ROLE: Literal["optional"] = "optional"
METADATA_ROLE: Literal["optional"] = "optional"


# Required fields – a document must always contain these.
REQUIRED_FIELDS = ("text", "source")

# Optional fields – may be None when the source does not provide them.
OPTIONAL_FIELDS = ("title", "author", "date", "metadata")

# Every top-level field in the canonical document.
DOCUMENT_FIELDS = frozenset(("text", "source", "title", "author", "date", "license", "metadata"))

# Fields that belong to the source block.
SOURCE_FIELDS = ("id", "name", "url", "collected_at", "license")


# ---------------------------------------------------------------------------
# Source metadata – provenance of the document.
# ---------------------------------------------------------------------------


class SourceMetadata:
    """Canonical source record attached to every document.

    Attributes:
        id: Stable identifier of the source (dataset, site, file, API).
        name: Human-readable source name.
        url: Origin URL of the document or dataset.
        collected_at: ISO 8601 timestamp when the record was collected.
        license: License string for the source, e.g. "CC-BY", "unknown".
    """

    __slots__ = ("id", "name", "url", "collected_at", "license")

    def __init__(
        self,
        id: str,
        name: str,
        url: str,
        collected_at: str,
        license: str,
    ) -> None:
        self.id = id
        self.name = name
        self.url = url
        self.collected_at = collected_at
        self.license = license

    def as_dict(self) -> dict[str, str]:
        return {
            "id": self.id,
            "name": self.name,
            "url": self.url,
            "collected_at": self.collected_at,
            "license": self.license,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SourceMetadata":
        return cls(
            id=str(data.get("id") or "unknown"),
            name=str(data.get("name") or data.get("id") or "unknown"),
            url=str(data.get("url") or "unknown"),
            collected_at=str(data.get("collected_at") or datetime.now().isoformat()),
            license=str(data.get("license") or "unknown"),
        )

    def __repr__(self) -> str:
        return (
            f"SourceMetadata(id={self.id!r}, name={self.name!r}, "
            f"url={self.url!r}, collected_at={self.collected_at!r}, "
            f"license={self.license!r})"
        )


# ---------------------------------------------------------------------------
# Canonical product document.
# ---------------------------------------------------------------------------


class Document:
    """A single training-ready document.

    All documents share the same shape so that validators, storage and the
    training export can treat them uniformly.

    Attributes:
        text: Main text content of the document (non-empty).
        source: Provenance metadata for the document.
        title: Document title, or None when unavailable.
        author: Author name, or None when unavailable.
        date: Publication/collect date, or None when unavailable.
        license: License string attached to this document.
        metadata: Free-form extra fields from the source record.
    """

    __slots__ = ("text", "source", "title", "author", "date", "license", "metadata")

    def __init__(
        self,
        text: str,
        source: SourceMetadata | dict[str, Any],
        title: str | None = None,
        author: str | None = None,
        date: str | None = None,
        license: str = "unknown",
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.text = text
        self.source = source if isinstance(source, SourceMetadata) else SourceMetadata.from_dict(source)
        self.title = title
        self.author = author
        self.date = date
        self.license = license
        self.metadata = dict(metadata or {})

    def as_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "source": self.source.as_dict(),
            "title": self.title,
            "author": self.author,
            "date": self.date,
            "license": self.license,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Document":
        source_data = data.get("source", {})
        if isinstance(source_data, dict):
            source = SourceMetadata.from_dict(source_data)
        else:
            source = SourceMetadata.from_dict({})
        metadata = data.get("metadata")
        if not isinstance(metadata, dict):
            metadata = {}
        return cls(
            text=str(data.get("text") or ""),
            source=source,
            title=data.get("title"),
            author=data.get("author"),
            date=data.get("date"),
            license=str(data.get("license") or "unknown"),
            metadata=metadata,
        )

    def __repr__(self) -> str:
        return (
            f"Document(text={self.text[:40]!r}..., "
            f"source={self.source!r}, "
            f"title={self.title!r}, author={self.author!r}, "
            f"date={self.date!r}, license={self.license!r})"
        )
