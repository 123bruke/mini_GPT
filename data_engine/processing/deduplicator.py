"""Stable content hashes and an in-memory duplicate filter."""

from __future__ import annotations

import hashlib

from ..readers.text_extractor import normalize_text


def content_hash(text: str) -> str:
    normalized = normalize_text(text).casefold()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


class Deduplicator:
    def __init__(self) -> None:
        self._seen: set[str] = set()

    def is_duplicate(self, text: str) -> bool:
        digest = content_hash(text)
        if digest in self._seen:
            # streaming progress 
            return True
        self._seen.add(digest)
        return False
