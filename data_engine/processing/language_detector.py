"""Dependency-free script-level language hints (not a statistical classifier)."""

from __future__ import annotations

from collections import Counter


SCRIPT_RANGES = {
    "am": ((0x1200, 0x137F), (0x1380, 0x139F), (0x2D80, 0x2DDF)),
    "ar": ((0x0600, 0x06FF), (0x0750, 0x077F), (0x08A0, 0x08FF)),
    "he": ((0x0590, 0x05FF),),
    "hi": ((0x0900, 0x097F),),
    "ja": ((0x3040, 0x30FF),),
    "ko": ((0xAC00, 0xD7AF), (0x1100, 0x11FF)),
    "ru": ((0x0400, 0x052F),),
    "el": ((0x0370, 0x03FF),),
}

ENGLISH_HINTS = frozenset({"the", "and", "is", "of", "to", "in", "that", "for", "with"})


def detect_language(text: str) -> str:
    """Return a broad script/language hint, or ``und`` when uncertain."""
    counts: Counter[str] = Counter()
    for character in text:
        codepoint = ord(character)
        for language, ranges in SCRIPT_RANGES.items():
            if any(start <= codepoint <= end for start, end in ranges):
                counts[language] += 1
                break
    if counts:
        language, hits = counts.most_common(1)[0]
        if hits >= max(2, sum(counts.values()) * 0.1):
            return language
    words = {word.strip(".,!?;:()[]{}\"'").lower() for word in text.split()}
    if len(words & ENGLISH_HINTS) >= 2:
        return "en"
    return "und"
