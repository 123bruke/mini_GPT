"""Incremental SQLite raw storage with a 6-table schema.

Tables:
- documents         – unique, normalized documents
- sources           – dataset and collection source metadata
- document_sources  – links documents to sources
- processing_runs   – pipeline execution records
- duplicate_relationships – duplicate document tracking
- processing_errors – documents that failed during collection or processing

The SQLite database is the system of record. JSONL export is still available
for training workflows.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Iterable, Iterator

import sqlite3

from ..processing.deduplicator import content_hash
from ..readers.schema_normalizer import normalize_document
from ..readers.validator import validate_document


class RawStorage:
    """SQLite storage with the 6-table document lifecycle schema."""

    def __init__(self, output_path: Path) -> None:
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.database_path = self.output_path.with_suffix(
            self.output_path.suffix + ".sqlite3"
        )
        self.connection = sqlite3.connect(self.database_path)
        self.connection.execute("PRAGMA journal_mode=WAL")
        self.connection.execute("PRAGMA foreign_keys=ON")
        self._create_tables()

    # ------------------------------------------------------------------
    # Table creation
    # ------------------------------------------------------------------

    def _create_tables(self) -> None:
        self.connection.executescript("""
            CREATE TABLE IF NOT EXISTS documents (
                document_id       TEXT PRIMARY KEY,
                content_hash      TEXT NOT NULL UNIQUE,
                text              TEXT NOT NULL,
                schema_version    TEXT NOT NULL,
                document_json     TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS sources (
                source_id    TEXT PRIMARY KEY,
                source_name  TEXT NOT NULL,
                source_type  TEXT NOT NULL,
                source_url   TEXT,
                license      TEXT
            );

            CREATE TABLE IF NOT EXISTS document_sources (
                document_id       TEXT NOT NULL REFERENCES documents(document_id) ON DELETE CASCADE,
                source_id         TEXT NOT NULL REFERENCES sources(source_id) ON DELETE CASCADE,
                collected_at      TEXT,
                original_record_id TEXT,
                PRIMARY KEY (document_id, source_id)
            );

            CREATE TABLE IF NOT EXISTS processing_runs (
                run_id         INTEGER PRIMARY KEY AUTOINCREMENT,
                pipeline_version TEXT NOT NULL,
                started_at     TEXT NOT NULL,
                completed_at   TEXT,
                status         TEXT NOT NULL DEFAULT 'running'
            );

            CREATE TABLE IF NOT EXISTS duplicate_relationships (
                duplicate_document_id TEXT NOT NULL REFERENCES documents(document_id) ON DELETE CASCADE,
                canonical_document_id TEXT NOT NULL REFERENCES documents(document_id) ON DELETE CASCADE,
                method                TEXT NOT NULL,
                PRIMARY KEY (duplicate_document_id, canonical_document_id)
            );

            CREATE TABLE IF NOT EXISTS processing_errors (
                error_id      INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id        INTEGER REFERENCES processing_runs(run_id) ON DELETE SET NULL,
                source_id     TEXT REFERENCES sources(source_id) ON DELETE SET NULL,
                stage         TEXT NOT NULL,
                error_message TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_documents_content_hash
                ON documents(content_hash);
            CREATE INDEX IF NOT EXISTS idx_document_sources_document_id
                ON document_sources(document_id);
            CREATE INDEX IF NOT EXISTS idx_document_sources_source_id
                ON document_sources(source_id);
            CREATE INDEX IF NOT EXISTS idx_processing_runs_status
                ON processing_runs(status);
            CREATE INDEX IF NOT EXISTS idx_processing_errors_run_id
                ON processing_errors(run_id);
            CREATE INDEX IF NOT EXISTS idx_processing_errors_source_id
                ON processing_errors(source_id);
        """)

    # ------------------------------------------------------------------
    # Documents
    # ------------------------------------------------------------------

    def add_document(self, document: dict[str, Any]) -> bool:
        """Store one normalized document. Returns True if it was new."""
        # Generate document_id if missing before validation.
        if not document.get("document_id"):
            digest = content_hash(document.get("text", ""))
            document["document_id"] = f"doc-{hashlib.md5(digest.encode()).hexdigest()[:12]}"

        # If the source only has source_id, look it up from the DB and
        # fill in the remaining source fields so validation passes.
        source = document.get("source") or {}
        if isinstance(source, dict) and source.get("source_id") and not source.get("source_name"):
            stored = self.get_source(source["source_id"])
            if stored:
                source["source_name"] = stored.get("source_name", source["source_id"])
                source["source_type"] = stored.get("source_type", source.get("source_type", "unknown"))
                source["source_url"] = stored.get("source_url") or source.get("source_url")
                source["license"] = stored.get("license") or source.get("license")
                if not source.get("collected_at"):
                    source["collected_at"] = stored.get("source_id", "")

        document = validate_document(document)
        digest = content_hash(document["text"])
        document_id = document["document_id"]
        document_json = json.dumps(document, ensure_ascii=False)

        try:
            self.connection.execute(
                """
                INSERT OR IGNORE INTO documents (document_id, content_hash, text, schema_version, document_json)
                VALUES (?, ?, ?, ?, ?)
                """,
                (document_id, digest, document["text"], document["schema_version"], document_json),
            )
            self.connection.commit()
            return bool(self.connection.execute(
                            "SELECT changes()").fetchone()[0] > 0)
        except sqlite3.IntegrityError:
            return False

    def add_documents(self, documents: Iterable[dict[str, Any]]) -> int:
        """Store many documents. Returns the count of newly added documents."""
        added = 0
        for document in documents:
            if self.add_document(document):
                added += 1
        self.connection.commit()
        return added

    def get_document(self, document_id: str) -> dict[str, Any] | None:
        """Load one document by id, or None."""
        row = self.connection.execute(
            "SELECT document_json FROM documents WHERE document_id = ?",
            (document_id,),
        ).fetchone()
        if row is None:
            return None
        return json.loads(row[0])

    def get_documents(self, limit: int = 0, offset: int = 0) -> Iterator[dict[str, Any]]:
        """Iterate all stored documents, newest first by rowid."""
        query = "SELECT document_json FROM documents ORDER BY rowid"
        if limit:
            query += " LIMIT ?"
        if offset:
            query += " OFFSET ?"
        params: list[Any] = []
        if limit:
            params.append(limit)
        if offset:
            params.append(offset)
        for (payload,) in self.connection.execute(query, params):
            yield json.loads(payload)

    def document_count(self) -> int:
        """Return the number of stored documents."""
        return self.connection.execute(
            "SELECT COUNT(*) FROM documents"
        ).fetchone()[0]

    # ------------------------------------------------------------------
    # Sources
    # ------------------------------------------------------------------

    def add_source(self, source: dict[str, Any]) -> bool:
        """Store one source. Returns True if it was new."""
        source_id = source.get("source_id") or source.get("id") or source.get("name", "").replace(" ", "_").lower()
        if not source_id:
            source_id = "source-unknown"

        try:
            self.connection.execute(
                """
                INSERT OR IGNORE INTO sources (source_id, source_name, source_type, source_url, license)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    source_id,
                    source.get("source_name") or source.get("name", ""),
                    source.get("source_type") or source.get("type", "unknown"),
                    source.get("source_url") or source.get("url"),
                    source.get("license"),
                ),
            )
            self.connection.commit()
            return bool(self.connection.execute("SELECT changes()").fetchone()[0] > 0)
        except sqlite3.IntegrityError:
            return False

    def add_sources(self, sources: Iterable[dict[str, Any]]) -> int:
        """Store many sources. Returns the count of newly added sources."""
        added = 0
        for source in sources:
            if self.add_source(source):
                added += 1
        self.connection.commit()
        return added

    def get_source(self, source_id: str) -> dict[str, Any] | None:
        """Load one source by id, or None."""
        row = self.connection.execute(
            "SELECT source_id, source_name, source_type, source_url, license FROM sources WHERE source_id = ?",
            (source_id,),
        ).fetchone()
        if row is None:
            return None
        return {
            "source_id": row[0],
            "source_name": row[1],
            "source_type": row[2],
            "source_url": row[3],
            "license": row[4],
        }

    def source_count(self) -> int:
        """Return the number of stored sources."""
        return self.connection.execute(
            "SELECT COUNT(*) FROM sources"
        ).fetchone()[0]

    # ------------------------------------------------------------------
    # Document → Source links
    # ------------------------------------------------------------------

    def link_document_source(
        self,
        document_id: str,
        source_id: str,
        collected_at: str | None = None,
        original_record_id: str | None = None,
    ) -> bool:
        """Link a document to a source. Returns True if the link was new."""
        try:
            self.connection.execute(
                """
                INSERT OR IGNORE INTO document_sources (document_id, source_id, collected_at, original_record_id)
                VALUES (?, ?, ?, ?)
                """,
                (document_id, source_id, collected_at, original_record_id),
            )
            self.connection.commit()
            return bool(self.connection.execute("SELECT changes()").fetchone()[0] > 0)
        except sqlite3.IntegrityError:
            return False

    def get_document_sources(self, document_id: str) -> list[dict[str, Any]]:
        """Return all source links for one document."""
        rows = self.connection.execute(
            """
            SELECT ds.source_id, s.source_name, s.source_type, s.source_url, s.license,
                   ds.collected_at, ds.original_record_id
            FROM document_sources ds
            JOIN sources s ON ds.source_id = s.source_id
            WHERE ds.document_id = ?
            """,
            (document_id,),
        ).fetchall()
        return [
            {
                "source_id": r[0],
                "source_name": r[1],
                "source_type": r[2],
                "source_url": r[3],
                "license": r[4],
                "collected_at": r[5],
                "original_record_id": r[6],
            }
            for r in rows
        ]

    # ------------------------------------------------------------------
    # Processing runs
    # ------------------------------------------------------------------

    def start_run(self, pipeline_version: str, started_at: str) -> int:
        """Record a new pipeline run. Returns the run_id."""
        cursor = self.connection.execute(
            """
            INSERT INTO processing_runs (pipeline_version, started_at, status)
            VALUES (?, ?, 'running')
            """,
            (pipeline_version, started_at),
        )
        self.connection.commit()
        return cursor.lastrowid

    def finish_run(self, run_id: int, completed_at: str, status: str = "completed") -> None:
        """Mark a pipeline run as finished."""
        self.connection.execute(
            """
            UPDATE processing_runs SET completed_at = ?, status = ?
            WHERE run_id = ?
            """,
            (completed_at, status, run_id),
        )
        self.connection.commit()

    def fail_run(self, run_id: int, completed_at: str, error_message: str) -> None:
        """Mark a pipeline run as failed and record the error."""
        self.connection.execute(
            """
            UPDATE processing_runs SET completed_at = ?, status = 'failed'
            WHERE run_id = ?
            """,
            (completed_at, run_id),
        )
        self.connection.execute(
            """
            INSERT INTO processing_errors (run_id, stage, error_message)
            VALUES (?, 'pipeline', ?)
            """,
            (run_id, error_message),
        )
        self.connection.commit()

    def get_run(self, run_id: int) -> dict[str, Any] | None:
        """Load one processing run by id."""
        row = self.connection.execute(
            "SELECT run_id, pipeline_version, started_at, completed_at, status FROM processing_runs WHERE run_id = ?",
            (run_id,),
        ).fetchone()
        if row is None:
            return None
        return {
            "run_id": row[0],
            "pipeline_version": row[1],
            "started_at": row[2],
            "completed_at": row[3],
            "status": row[4],
        }

    def list_runs(self, limit: int = 10) -> list[dict[str, Any]]:
        """List the most recent pipeline runs."""
        rows = self.connection.execute(
            """
            SELECT run_id, pipeline_version, started_at, completed_at, status
            FROM processing_runs
            ORDER BY run_id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
        return [
            {
                "run_id": r[0],
                "pipeline_version": r[1],
                "started_at": r[2],
                "completed_at": r[3],
                "status": r[4],
            }
            for r in rows
        ]

    # ------------------------------------------------------------------
    # Duplicate tracking
    # ------------------------------------------------------------------

    def record_duplicate(
        self,
        duplicate_document_id: str,
        canonical_document_id: str,
        method: str,
    ) -> bool:
        """Record a duplicate relationship. Returns True if new."""
        try:
            self.connection.execute(
                """
                INSERT OR IGNORE INTO duplicate_relationships
                    (duplicate_document_id, canonical_document_id, method)
                VALUES (?, ?, ?)
                """,
                (duplicate_document_id, canonical_document_id, method),
            )
            self.connection.commit()
            return bool(self.connection.execute("SELECT changes()").fetchone()[0] > 0)
        except sqlite3.IntegrityError:
            return False

    def get_duplicates(self, canonical_document_id: str) -> list[str]:
        """Return all duplicate document ids for a canonical document."""
        rows = self.connection.execute(
            """
            SELECT duplicate_document_id FROM duplicate_relationships
            WHERE canonical_document_id = ?
            """,
            (canonical_document_id,),
        ).fetchall()
        return [r[0] for r in rows]

    def get_canonical(self, duplicate_document_id: str) -> str | None:
        """Return the canonical document id for a duplicate, or None."""
        row = self.connection.execute(
            """
            SELECT canonical_document_id FROM duplicate_relationships
            WHERE duplicate_document_id = ?
            """,
            (duplicate_document_id,),
        ).fetchone()
        return row[0] if row else None

    # ------------------------------------------------------------------
    # Processing errors
    # ------------------------------------------------------------------

    def record_error(
        self,
        run_id: int | None = None,
        source_id: str | None = None,
        stage: str = "unknown",
        error_message: str = "",
    ) -> int:
        """Record a processing error. Returns the new error_id."""
        cursor = self.connection.execute(
            """
            INSERT INTO processing_errors (run_id, source_id, stage, error_message)
            VALUES (?, ?, ?, ?)
            """,
            (run_id, source_id, stage, error_message),
        )
        self.connection.commit()
        return cursor.lastrowid

    def get_errors(
        self,
        run_id: int | None = None,
        source_id: str | None = None,
        limit: int = 0,
    ) -> list[dict[str, Any]]:
        """Return processing errors, optionally filtered."""
        query = """
            SELECT e.error_id, e.run_id, e.source_id, e.stage, e.error_message,
                   r.pipeline_version, r.started_at, r.completed_at, r.status,
                   s.source_name, s.source_type
            FROM processing_errors e
            LEFT JOIN processing_runs r ON e.run_id = r.run_id
            LEFT JOIN sources s ON e.source_id = s.source_id
        """
        conditions: list[str] = []
        params: list[Any] = []
        if run_id is not None:
            conditions.append("e.run_id = ?")
            params.append(run_id)
        if source_id is not None:
            conditions.append("e.source_id = ?")
            params.append(source_id)
        if conditions:
            query += " WHERE " + " AND ".join(conditions)
        query += " ORDER BY e.error_id DESC"
        if limit:
            query += " LIMIT ?"
            params.append(limit)
        rows = self.connection.execute(query, params).fetchall()
        return [
            {
                "error_id": r[0],
                "run_id": r[1],
                "source_id": r[2],
                "stage": r[3],
                "error_message": r[4],
                "pipeline_version": r[5],
                "run_started_at": r[6],
                "run_completed_at": r[7],
                "run_status": r[8],
                "source_name": r[9],
                "source_type": r[10],
            }
            for r in rows
        ]

    # ------------------------------------------------------------------
    # Workflow helpers
    # ------------------------------------------------------------------

    def add(self, document: dict[str, Any]) -> bool:
        """Deprecated alias for add_document. Kept for backward compat."""
        return self.add_document(document)

    def add_many(self, documents: Iterable[dict[str, Any]]) -> int:
        """Deprecated alias for add_documents. Kept for backward compat."""
        return self.add_documents(documents)

    def commit(self) -> None:
        """Commit any pending transaction."""
        self.connection.commit()

    # ------------------------------------------------------------------
    # JSONL export (unchanged behavior)
    # ------------------------------------------------------------------

    def export_jsonl(self) -> None:
        """Export all stored documents as a JSONL file."""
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
                    "SELECT document_json FROM documents ORDER BY rowid"
                ):
                    temporary.write(payload + "\n")
            os.replace(temporary_path, self.output_path)
        finally:
            if temporary_path and os.path.exists(temporary_path):
                os.unlink(temporary_path)

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Close the database connection."""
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
    """Load documents from a JSONL file."""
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
    """Load document texts from a JSONL file."""
    for document in load_documents(path):
        yield document["text"]
