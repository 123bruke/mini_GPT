"""Streaming reader for Hugging Face Datasets."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Iterator

from .schema_normalizer import normalize_document
from .text_extractor import extract_text
from .validator import validate_document


class DatasetReader:
    def read(
        self,
        dataset_id: str,
        split: str = "train",
        limit: int = 0,
        source: dict[str, Any] | None = None,
    ) -> Iterator[dict[str, Any]]:
        try:
            from datasets import load_dataset
        except ImportError as exc:
            raise RuntimeError(
                "Hugging Face input needs datasets; install it with: pip install -r requirements.txt"
            ) from exc
        source_info = {
            "id": dataset_id,
            "name": dataset_id,
            "url": f"https://huggingface.co/datasets/{dataset_id}",
            "license": "unknown",
            "collected_at": datetime.now(timezone.utc).isoformat(),
            **(source or {}),
        }
        dataset = load_dataset(dataset_id, split=split, streaming=True)
        count = 0
        for record in dataset:
            if not isinstance(record, dict) or not extract_text(record):
                continue
            yield validate_document(normalize_document(record, source_info))
            count += 1
            if limit and count >= limit:
                return
