"""UTF-8 text file and payload reading."""

from __future__ import annotations

from typing import Any, Iterator


def read_text(payload: bytes, source_url: str = "") -> Iterator[dict[str, Any]]:
    text = payload.decode("utf-8-sig", errors="replace")
    if text.strip():
        yield {"text": text, "url": source_url}
