#!/usr/bin/env python3
"""Independent import checks and first run of the GPT data pipeline.

This is the entrypoint Freebuff should call at first run.
It checks each import in isolation and reports results on the terminal.
"""
from __future__ import annotations

import importlib
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Use Python's standard logging library for terminal output.
# INFO: everything is good.
# ERROR: something is wrong.
logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s | %(message)s",
    stream=sys.stdout,
)
LOG = logging.getLogger("gpt.pipeline")


def check_import(module_path: str, label: str) -> bool:
    """Try to import one module independently.

    Each import is isolated, so one failing import does not stop the
    others. Good results are logged as INFO, failing results as ERROR.
    """
    try:
        importlib.import_module(module_path)
        LOG.info("IMPORT OK | %s", label)
        return True
    except Exception as exc:
        LOG.error("IMPORT FAIL | %s: %s", label, exc)
        return False


def main() -> int:
    """Run import checks, then a small live pipeline check."""
    modules = [
        ("data_engine.schemas.document_schema", "schemas.document_schema"),
        ("data_engine.readers.text_extractor", "readers.text_extractor"),
        ("data_engine.readers.metadata_extractor", "readers.metadata_extractor"),
        ("data_engine.readers.schema_normalizer", "readers.schema_normalizer"),
        ("data_engine.readers.validator", "readers.validator"),
        ("data_engine.readers.format_detector", "readers.format_detector"),
        ("data_engine.readers.base_reader", "readers.base_reader"),
        ("data_engine.readers.file_reader", "readers.file_reader"),
        ("data_engine.readers.dataset_reader", "readers.dataset_reader"),
        ("data_engine.readers.parsers.json_reader", "readers.parsers.json_reader"),
        ("data_engine.readers.parsers.html_reader", "readers.parsers.html_reader"),
        ("data_engine.readers.parsers.csv_reader", "readers.parsers.csv_reader"),
        ("data_engine.readers.parsers.xml_reader", "readers.parsers.xml_reader"),
        ("data_engine.readers.parsers.text_reader", "readers.parsers.text_reader"),
        ("data_engine.readers.parsers.parquet_reader", "readers.parsers.parquet_reader"),
        ("data_engine.readers.parsers.pdf_reader", "readers.parsers.pdf_reader"),
        ("data_engine.readers.parsers.docx_reader", "readers.parsers.docx_reader"),
        ("data_engine.processing.cleaner", "processing.cleaner"),
        ("data_engine.processing.deduplicator", "processing.deduplicator"),
        ("data_engine.processing.quality_filter", "processing.quality_filter"),
        ("data_engine.processing.language_detector", "processing.language_detector"),
        ("data_engine.storage.raw_storage", "storage.raw_storage"),
        ("data_engine.collectors.web_crawler", "collectors.web_crawler"),
        ("data_engine.collectors.api_collector", "collectors.api_collector"),
        ("data_engine.collectors.dataset_loader", "collectors.dataset_loader"),
        ("data_engine.config_loader", "config_loader"),
    ]

    LOG.info("=== Independent import checks ===")
    results = {label: check_import(path, label) for path, label in modules}

    failed = [label for label, ok in results.items() if not ok]
    if failed:
        LOG.error("=== %d import check(s) failed ===", len(failed))
        LOG.error("FAILED: %s", ", ".join(failed))
        return 2

    LOG.info("=== Live pipeline sanity check ===")
    try:
        from data_engine.schemas.document_schema import Document
        from data_engine.readers.schema_normalizer import normalize_document
        from data_engine.readers.validator import validate_document
        from data_engine.readers.text_extractor import normalize_text

        sample = normalize_document(
            {"text": "Hello world.", "url": "https://example.com/hello"},
            {"id": "sample", "name": "sample", "url": "https://example.com/hello", "license": "unknown"},
        )
        validated = validate_document(sample)
        if not isinstance(validated, dict) or not normalize_text(validated.get("text", "")):
            LOG.error("PIPELINE FAIL | Sanity document did not validate cleanly.")
            return 3
        LOG.info("PIPELINE OK | Schema + normalize + validate round-trip succeeded.")
    except Exception as exc:
        LOG.error("PIPELINE FAIL | %s", exc)
        return 3

    LOG.info("=== Config loader sanity check ===")
    try:
        from data_engine.config_loader import get_config
        cfg = get_config()
        settings_version = cfg.get("settings.schema.version", "unknown")
        processing_version = cfg.get("processing.schema.version", "unknown")
        LOG.info("CONFIG OK | settings.schema.version=%s, processing.schema.version=%s", settings_version, processing_version)
    except Exception as exc:
        LOG.error("CONFIG FAIL | %s", exc)
        return 3

    LOG.info("=== All checks passed ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
