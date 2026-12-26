"""Shared document schema definitions.

This package defines the single canonical document shape used by all
collectors, readers, validators, storage and training export.

Schema contract:
  - text:       non-empty main content (required)
  - source:     provenance block with id, name, url, collected_at, license
  - title:      document title, or None (optional)
  - author:     author name, or None (optional)
  - date:       publication/collect date, or None (optional)
  - license:    license string attached to the document
  - metadata:   free-form extra fields from the source record (optional)
"""

from __future__ import annotations

from .document_schema import (
    DOCUMENT_FIELDS,
    OPTIONAL_FIELDS,
    REQUIRED_FIELDS,
    SOURCE_FIELDS,
    Document,
    SourceMetadata,
)

__all__ = (
    "DOCUMENT_FIELDS",
    "OPTIONAL_FIELDS",
    "REQUIRED_FIELDS",
    "SOURCE_FIELDS",
    "Document",
    "SourceMetadata",
)
