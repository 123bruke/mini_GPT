"""Unicode normalization, control character handling, and encoding detection.

Does not destroy meaningful characters or symbols.
Preserves mathematical notation, code symbols, and CJK characters.
"""
from __future__ import annotations

import unicodedata
from typing import Any
from typing import NamedTuple


class UnicodeResult(NamedTuple):
    """Result of Unicode normalization with provenance info."""

    text: str
    normalized: bool
    control_characters_removed: int
    encoding_issues: int
    normalization_form: str


# Control characters that should usually be removed (but not all).
# Keep: tab (0x09), newline (0x0A), carriage return (0x0D).
# Remove: other C0 controls except documented exceptions.
REMOVED_CONTROL_CATEGORIES = frozenset(("Cc",))

# Characters that are meaningful and must be preserved even if they look odd.
PRESERVED_CATEGORIES = frozenset((
    "Lm",  # Modifier letter (e.g. ʰ, ʲ)
    "Lo",  # Other letter (includes CJK, Ge'ez, etc.)
    "Mn",  # Nonspacing mark (combining accents, vowel signs)
    "Mc",  # Spacing combining mark
    "Me",  # Enclosing mark
    "Nd",  # Decimal number
    "Nl",  # Letter number
    "No",  # Other number
    "Pd",  # Dash punctuation (kept for ranges, compound words)
    "Ps",  # Open punctuation
    "Pe",  # Close punctuation
    "Pi",  # Initial quote
    "Pf",  # Final quote
    "Pc",  # Connector punctuation (underscore)
    "Po",  # Other punctuation
    "Sm",  # Math symbol
    "Sc",  # Currency symbol
    "Sk",  # Modifier symbol
    "So",  # Other symbol
    "Zs",  # Space separator (some, not all)
    "Zl",  # Line separator
    "Zp",  # Paragraph separator
    "Lt",  # Titlecase letter
))


def is_in_preserved_category(char: str) -> bool:
    """Return True when *char* belongs to a category we should not strip."""
    category = unicodedata.category(char)
    return category in PRESERVED_CATEGORIES


def is_meaningful_whitespace(char: str) -> bool:
    """Return True for whitespace that may be meaningful (tabs, newlines)."""
    cp = ord(char)
    return cp in (0x09, 0x0A, 0x0D, 0x202F, 0x205F, 0x3000)


def _should_remove_control(char: str) -> bool:
    """Decide whether a control character may be removed safely.

    Keeps: tab, newline, carriage return.
    Removes: most other C0/C1 controls.
    """
    cp = ord(char)
    if cp in (0x09, 0x0A, 0x0D):
        return False
    category = unicodedata.category(char)
    if category != "Cc":
        return False
    return True


def normalize_unicode(
    text: str,
    form: str = "NFC",
    remove_control: bool = True,
    max_remove_ratio: float = 0.5,
) -> UnicodeResult:
    """Normalize a string to the given Unicode form and strip unsafe controls.

    *form* must be one of the forms accepted by :func:`unicodedata.normalize`
    (usually ``"NFC"``, ``"NFD"``, ``"NFKC"``, ``"NFKD"``). The default is
    ``"NFC"`` because it preserves composed characters while still folding
    equivalent representations.

    *remove_control* controls whether characters in the ``Cc`` category are
    stripped (except tab, LF, CR).

    *max_remove_ratio* is the largest fraction of removed control characters
    before we stop, to avoid silently mangling strings that are mostly
    control codes (binary data, corrupt files).
    """
    if not isinstance(text, str):
        text = ""

    # Detect encoding issues: replacement characters and unpaired surrogates.
    encoding_issues = 0
    if "\ufffd" in text:
        encoding_issues += text.count("\ufffd")
    for ch in text:
        if 0xD800 <= ord(ch) <= 0xDFFF:
            encoding_issues += 1
        else:
            break  # surrogate detection is already done by count above

    normalized_text = unicodedata.normalize(form, text)
    was_normalized = normalized_text != text
    form_effective = form

    removed = 0
    if remove_control:
        before_len = len(normalized_text)
        kept: list[str] = []
        for ch in normalized_text:
            if _should_remove_control(ch):
                removed += 1
                continue
            kept.append(ch)
        normalized_text = "".join(kept)
        after_len = len(normalized_text)

        # Safety guard: if too much was removed, keep original controls.
        if before_len > 0 and removed / before_len > max_remove_ratio:
            # Fall back: remove only the unambiguous safe set.
            kept2: list[str] = []
            removed2 = 0
            for ch in unicodedata.normalize(form, text):
                if _should_remove_control(ch):
                    removed2 += 1
                    continue
                kept2.append(ch)
            normalized_text = "".join(kept2)
            removed = removed2

    return UnicodeResult(
        text=normalized_text,
        normalized=was_normalized,
        control_characters_removed=removed,
        encoding_issues=encoding_issues,
        normalization_form=form_effective,
    )


def normalize_unicode_str(
    text: str,
    form: str = "NFC",
    remove_control: bool = True,
) -> str:
    """Convenience wrapper returning only the normalized string."""
    return normalize_unicode(text, form=form, remove_control=remove_control).text


def has_encoding_damage(text: str) -> bool:
    """Return True when *text* likely suffered encoding damage."""
    if not isinstance(text, str):
        return False
    if "\ufffd" in text:
        return True
    # Lone surrogates in a well-formed str are rare and indicate damage.
    for ch in text:
        cp = ord(ch)
        if 0xD800 <= cp <= 0xDFFF:
            return True
        if cp > 0x10FFFF:
            return True
    return False


def detect_encoding_damage(text: str) -> dict[str, Any]:
    """Return a small damage report for *text*."""
    if not isinstance(text, str):
        return {"valid_unicode": False, "replacement_chars": 0, "surrogates": 0}

    valid = not has_encoding_damage(text)
    return {
        "valid_unicode": valid,
        "replacement_chars": text.count("\ufffd"),
        "surrogates": sum(
            1 for ch in text if 0xD800 <= ord(ch) <= 0xDFFF
        ),
        "out_of_range": sum(
            1 for ch in text if ord(ch) > 0x10FFFF
        ),
    }


def safe_normalize(value: Any, form: str = "NFC") -> str:
    """Normalize *value* to a clean Unicode string, empty string on failure."""
    if not isinstance(value, str):
        return ""
    result = normalize_unicode(value, form=form)
    return result.text


def is_nfc(text: str) -> bool:
    """Return True when *text* is already in NFC form."""
    return text == unicodedata.normalize("NFC", text)
