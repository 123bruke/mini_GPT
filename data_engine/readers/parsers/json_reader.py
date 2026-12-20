"""JSON and JSONL record decoding."""

from __future__ import annotations

import json
from typing import Any, Iterator

from ..text_extractor import TEXT_FIELDS


def records_from_json(value: Any) -> Iterator[dict[str, Any]]:
    if isinstance(value, list):
        for item in value:
            yield from records_from_json(item)
    elif isinstance(value, dict):
        lowered = {str(key).lower(): item for key, item in value.items()}
        for key in ("results", "items", "data", "works", "articles", "docs"):
            items = lowered.get(key)
            if isinstance(items, list):
                yield from (item for item in items if isinstance(item, dict))
                return
        if not any(isinstance(lowered.get(field), str) for field in TEXT_FIELDS):
            for item in value.values():
                if isinstance(item, (dict, list)):
                    yield from records_from_json(item)
            return
        yield value


def read_json(payload: bytes, filename: str = "") -> Iterator[dict[str, Any]]:
    text = payload.decode("utf-8-sig", errors="replace")
    if filename.lower().endswith((".jsonl", ".ndjson")):
        for line_number, line in enumerate(text.splitlines(), start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at line {line_number}: {exc.msg}") from exc
            if isinstance(record, dict):
                yield record
        return
    yield from records_from_json(json.loads(text))
