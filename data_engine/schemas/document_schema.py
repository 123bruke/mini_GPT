"""Canonical document shapes shared by collectors, readers, and storage."""

from __future__ import annotations

from datetime import datetime
from typing import Any


# ---------------------------------------------------------------------------
# Product document schema (v1).
#
# Every document that enters the data engine must follow this schema. It is
# the single contract between collectors, readers, validators, storage and
# training export.
#
# Structure:
#   Document
#   ├── document_id
#   ├── schema_version
#   ├── text
#   ├── source
#   │   ├── source_id
#   │   ├── source_name
#   │   ├── source_type
#   │   ├── source_url
#   │   ├── license
#   │   └── collected_at
#   ├── content
#   │   ├── title
#   │   ├── author
#   │   ├── language
#   │   ├── document_type
#   │   └── topics
#   ├── statistics
#   │   ├── word_count
#   │   ├── character_count
#   │   └── paragraph_count
#   ├── processing
#   │   ├── pipeline_version
#   │   ├── processed_at
#   │   └── extraction_method
#   └── metadata
# ---------------------------------------------------------------------------


SCHEMA_VERSION = "1.0.0"


# Top-level field sets used by validators and the normalizer.
DOCUMENT_FIELDS = frozenset({
    "document_id",
    "schema_version",
    "text",
    "source",
    "content",
    "statistics",
    "processing",
    "metadata",
})

SOURCE_FIELDS = (
    "source_id",
    "source_name",
    "source_type",
    "source_url",
    "license",
    "collected_at",
)

CONTENT_FIELDS = (
    "title",
    "author",
    "date",
    "language",
    "document_type",
    "topics",
)

STATISTICS_FIELDS = (
    "word_count",
    "character_count",
    "paragraph_count",
)

PROCESSING_FIELDS = (
    "pipeline_version",
    "processed_at",
    "extraction_method",
)


# ---------------------------------------------------------------------------
# Source block.
# ---------------------------------------------------------------------------


class Source:
    """Provenance of a document.

    Attributes:
        source_id: Stable identifier of the source.
        source_name: Human-readable source name.
        source_type: Kind of source, e.g. "dataset", "website", "file".
        source_url: Origin URL of the document or dataset.
        license: License string for the source, e.g. "CC-BY", "unknown".
        collected_at: ISO 8601 timestamp when the record was collected.
    """

    __slots__ = (
        "source_id",
        "source_name",
        "source_type",
        "source_url",
        "license",
        "collected_at",
    )

    def __init__(
        self,
        source_id: str,
        source_name: str,
        source_type: str,
        source_url: str,
        license: str,
        collected_at: str,
    ) -> None:
        self.source_id = source_id
        self.source_name = source_name
        self.source_type = source_type
        self.source_url = source_url
        self.license = license
        self.collected_at = collected_at

    def as_dict(self) -> dict[str, str]:
        return {
            "source_id": self.source_id,
            "source_name": self.source_name,
            "source_type": self.source_type,
            "source_url": self.source_url,
            "license": self.license,
            "collected_at": self.collected_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Source":
        return cls(
            source_id=str(data.get("source_id") or data.get("id") or "unknown"),
            source_name=str(data.get("source_name") or data.get("name") or data.get("source_id") or "unknown"),
            source_type=str(data.get("source_type") or "unknown"),
            source_url=str(data.get("source_url") or data.get("url") or "unknown"),
            license=str(data.get("license") or "unknown"),
            collected_at=str(data.get("collected_at") or datetime.now().isoformat()),
        )

    def __repr__(self) -> str:
        return (
            f"Source(source_id={self.source_id!r}, source_name={self.source_name!r}, "
            f"source_type={self.source_type!r}, source_url={self.source_url!r}, "
            f"license={self.license!r}, collected_at={self.collected_at!r})"
        )


# ---------------------------------------------------------------------------
# Content block.
# ---------------------------------------------------------------------------


class Content:
    """Extracted content fields of a document.

    Attributes:
        title: Document title, or None when unavailable.
        author: Author name, or None when unavailable.
        date: Publication/collect date, or None when unavailable.
        language: Detected language code, e.g. "en", or None.
        document_type: Type of document, e.g. "article", "paper", or None.
        topics: List of topic tags, or empty list when unavailable.
    """

    __slots__ = ("title", "author", "date", "language", "document_type", "topics")

    def __init__(
        self,
        title: str | None = None,
        author: str | None = None,
        date: str | None = None,
        language: str | None = None,
        document_type: str | None = None,
        topics: list[str] | None = None,
    ) -> None:
        self.title = title
        self.author = author
        self.date = date
        self.language = language
        self.document_type = document_type
        self.topics = list(topics or [])

    def as_dict(self) -> dict[str, Any]:
        return {
            "title": self.title,
            "author": self.author,
            "date": self.date,
            "language": self.language,
            "document_type": self.document_type,
            "topics": self.topics,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Content":
        topics = data.get("topics")
        if isinstance(topics, list):
            topics = [str(item) for item in topics]
        else:
            topics = []
        return cls(
            title=data.get("title"),
            author=data.get("author"),
            date=data.get("date"),
            language=data.get("language"),
            document_type=data.get("document_type"),
            topics=topics,
        )

    def __repr__(self) -> str:
        return (
            f"Content(title={self.title!r}, author={self.author!r}, "
            f"language={self.language!r}, document_type={self.document_type!r}, "
            f"topics={self.topics!r})"
        )


# ---------------------------------------------------------------------------
# Statistics block.
# ---------------------------------------------------------------------------


class Statistics:
    """Simple document statistics.

    Attributes:
        word_count: Number of words in the text.
        character_count: Number of characters in the text.
        paragraph_count: Number of paragraphs in the text.
    """

    __slots__ = ("word_count", "character_count", "paragraph_count")

    def __init__(
        self,
        word_count: int | None = None,
        character_count: int | None = None,
        paragraph_count: int | None = None,
    ) -> None:
        self.word_count = word_count
        self.character_count = character_count
        self.paragraph_count = paragraph_count

    def as_dict(self) -> dict[str, Any]:
        return {
            "word_count": self.word_count,
            "character_count": self.character_count,
            "paragraph_count": self.paragraph_count,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Statistics":
        def _int(value: Any) -> int | None:
            if value is None:
                return None
            try:
                return int(value)
            except (TypeError, ValueError):
                return None

        return cls(
            word_count=_int(data.get("word_count")),
            character_count=_int(data.get("character_count")),
            paragraph_count=_int(data.get("paragraph_count")),
        )

    def __repr__(self) -> str:
        return (
            f"Statistics(word_count={self.word_count!r}, "
            f"character_count={self.character_count!r}, "
            f"paragraph_count={self.paragraph_count!r})"
        )


# ---------------------------------------------------------------------------
# Processing block.
# ---------------------------------------------------------------------------


class Processing:
    """Processing provenance attached to a document.

    Attributes:
        pipeline_version: Version of the processing pipeline that produced this document.
        processed_at: ISO 8601 timestamp when the document was processed.
        extraction_method: Method used to extract the text, e.g. "parser", "api".
    """

    __slots__ = ("pipeline_version", "processed_at", "extraction_method")

    def __init__(
        self,
        pipeline_version: str,
        processed_at: str,
        extraction_method: str,
    ) -> None:
        self.pipeline_version = pipeline_version
        self.processed_at = processed_at
        self.extraction_method = extraction_method

    def as_dict(self) -> dict[str, str]:
        return {
            "pipeline_version": self.pipeline_version,
            "processed_at": self.processed_at,
            "extraction_method": self.extraction_method,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Processing":
        return cls(
            pipeline_version=str(data.get("pipeline_version") or SCHEMA_VERSION),
            processed_at=str(data.get("processed_at") or datetime.now().isoformat()),
            extraction_method=str(data.get("extraction_method") or "unknown"),
        )

    def __repr__(self) -> str:
        return (
            f"Processing(pipeline_version={self.pipeline_version!r}, "
            f"processed_at={self.processed_at!r}, "
            f"extraction_method={self.extraction_method!r})"
        )


# ---------------------------------------------------------------------------
# Canonical product document.
# ---------------------------------------------------------------------------


class Document:
    """A single training-ready document following the product schema.

    All documents share the same shape so that validators, storage and the
    training export can treat them uniformly.

    Structure:
      Document
      ├── document_id
      ├── schema_version
      ├── text
      ├── source  (Source)
      ├── content  (Content)
      ├── statistics  (Statistics)
      ├── processing  (Processing)
      └── metadata  (dict)
    """

    __slots__ = (
        "document_id",
        "schema_version",
        "text",
        "source",
        "content",
        "statistics",
        "processing",
        "metadata",
    )

    def __init__(
        self,
        text: str,
        source: Source | dict[str, Any],
        document_id: str | None = None,
        content: Content | dict[str, Any] | None = None,
        statistics: Statistics | dict[str, Any] | None = None,
        processing: Processing | dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.document_id = document_id or f"doc-{abs(hash(text)) % 10**12}"
        self.schema_version = SCHEMA_VERSION
        self.text = text
        self.source = source if isinstance(source, Source) else Source.from_dict(source)
        self.content = content if isinstance(content, Content) else Content.from_dict(content or {})
        self.statistics = statistics if isinstance(statistics, Statistics) else Statistics.from_dict(statistics or {})
        self.processing = processing if isinstance(processing, Processing) else Processing.from_dict(processing or {})
        self.metadata = dict(metadata or {})

    def as_dict(self) -> dict[str, Any]:
        return {
            "document_id": self.document_id,
            "schema_version": self.schema_version,
            "text": self.text,
            "source": self.source.as_dict(),
            "content": self.content.as_dict(),
            "statistics": self.statistics.as_dict(),
            "processing": self.processing.as_dict(),
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Document":
        source_data = data.get("source", {})
        if isinstance(source_data, dict):
            source = Source.from_dict(source_data)
        else:
            source = Source.from_dict({})
        content_data = data.get("content", {})
        if isinstance(content_data, dict):
            content = Content.from_dict(content_data)
        else:
            content = Content.from_dict({})
        statistics_data = data.get("statistics", {})
        if isinstance(statistics_data, dict):
            statistics = Statistics.from_dict(statistics_data)
        else:
            statistics = Statistics.from_dict({})
        processing_data = data.get("processing", {})
        if isinstance(processing_data, dict):
            processing = Processing.from_dict(processing_data)
        else:
            processing = Processing.from_dict({})
        metadata = data.get("metadata")
        if not isinstance(metadata, dict):
            metadata = {}
        return cls(
            text=str(data.get("text") or ""),
            source=source,
            document_id=data.get("document_id"),
            content=content,
            statistics=statistics,
            processing=processing,
            metadata=metadata,
        )

    def __repr__(self) -> str:
        return (
            f"Document(document_id={self.document_id!r}, text={self.text[:40]!r}..., "
            f"source={self.source!r}, content={self.content!r}, "
            f"statistics={self.statistics!r}, processing={self.processing!r})"
        )
