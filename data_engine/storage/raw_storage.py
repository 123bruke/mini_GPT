"""Incremental SQLite raw storage with an atomic JSONL training export."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sqlite3
import tempfile
from typing import Any, Iterable, Iterator

from ..processing.deduplicator import content_hash
from ..readers.schema_normalizer import normalize_document
from ..readers.validator import validate_document


class RawStorage:
    def __init__(self, output_path: Path) -> None:
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.database_path = self.output_path.with_suffix(self.output_path.suffix + ".sqlite3")
        self.connection = sqlite3.connect(self.database_path)
        self.connection.execute(
            "CREATE TABLE IF NOT EXISTS records (content_hash TEXT PRIMARY KEY, payload TEXT NOT NULL)"
        )

    def add(self, document: dict[str, Any]) -> bool:
        document = validate_document(document)
        digest = content_hash(document["text"])
        cursor = self.connection.execute(
            "INSERT OR IGNORE INTO records (content_hash, payload) VALUES (?, ?)",
            (digest, json.dumps(document, ensure_ascii=False)),
        )
        return bool(cursor.rowcount)

    def add_many(self, documents: Iterable[dict[str, Any]]) -> int:
        added = sum(self.add(document) for document in documents)
        self.commit()
        return added

    def commit(self) -> None:
        self.connection.commit()

    def export_jsonl(self) -> None:
        temporary_path: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                "w",
                encoding="utf-8",
                newline="\n",
                dir=self.output_path.parent,
                delete=False,
            ) as temporary:
                temporary_path = temporary.name
                for (payload,) in self.connection.execute(
                    "SELECT payload FROM records ORDER BY rowid"
                ):
                    temporary.write(payload + "\n")
            os.replace(temporary_path, self.output_path)
        finally:
            if temporary_path and os.path.exists(temporary_path):
                os.unlink(temporary_path)

    def close(self) -> None:
        self.connection.close()

    def __enter__(self) -> RawStorage:
        return self

    def __exit__(self, exc_type, _exc_value, _traceback) -> None:
        if exc_type is None:
            self.connection.commit()
        else:
            self.connection.rollback()
        self.close()


def load_documents(path: Path) -> Iterator[dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_number}: {exc.msg}") from exc
            if not isinstance(record, dict):
                raise ValueError(f"Expected a JSON object at {path}:{line_number}.")
            source = record.get("source") if isinstance(record.get("source"), dict) else {}
            if not {"text", "source", "content", "statistics", "processing", "metadata", "schema_version"}.issubset(record):
                record = normalize_document(record, source)
            try:
                yield validate_document(record)
            except ValueError as exc:
                raise ValueError(f"Invalid document at {path}:{line_number}: {exc}") from exc


def load_texts(path: Path) -> Iterator[str]:
    for document in load_documents(path):
        yield document["text"]
