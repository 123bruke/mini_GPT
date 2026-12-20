"""Backward-compatible command-line entry point for the data engine."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any, Iterator

from data_engine.collectors.dataset_loader import (
    BUILTIN_SOURCES,
    collect,
    http_records,
    load_catalog,
    main,
    parse_params,
)
from data_engine.processing.deduplicator import content_hash
from data_engine.readers.base_reader import parse_payload
from data_engine.readers.parsers.json_reader import records_from_json
from data_engine.readers.text_extractor import extract_text as text_from_record
from data_engine.storage.raw_storage import RawStorage, load_documents, load_texts


def load_training_data(path: Path) -> Iterator[dict[str, Any]]:
    return load_documents(path)


if __name__ == "__main__":
    sys.exit(main())


__all__ = [
    "BUILTIN_SOURCES",
    "RawStorage",
    "collect",
    "content_hash",
    "http_records",
    "load_catalog",
    "load_texts",
    "load_training_data",
    "main",
    "parse_params",
    "parse_payload",
    "records_from_json",
    "text_from_record",
]
