"""Text cleaning engine with configurable normalization steps.

Preserves meaningful content: paragraphs, code indentation, math symbols,
CJK characters, and special punctuation are not stripped blindly.
Original raw text is always preserved; this module produces a cleaned copy.
"""

from __future__ import annotations

import html as _html
import re
from typing import Any
from typing import NamedTuple

from .unicode_normalizer import normalize_unicode as normalize_unicode_fn, safe_normalize

# ------------------------------------------------------------------
# Configuration constants (tunable, also settable via processing.yaml)
# ------------------------------------------------------------------

DEFAULT_WHITESPACE_KEEP_CODE_INDENT = True
DEFAULT_WHITESPACE_MAX_BLANK_LINES = 1
DEFAULT_WHITESPACE_TRIM_EDGES = True
DEFAULT_WHITESPACE_NORMALIZE_NEWLINES = "unix"

DEFAULT_HTML_STRIP_TAGS = frozenset((
    "script", "style", "noscript", "head", "meta", "link", "iframe",
    "object", "embed", "applet", "form", "input", "button", "select",
    "textarea", "nav", "footer", "header",
))
DEFAULT_HTML_KEEP_STRUCTURE_TAGS = frozenset((
    "p", "div", "br", "h1", "h2", "h3", "h4", "h5", "h6",
    "blockquote", "pre", "code", "li", "td", "th", "tr",
))

# Whitespace normalization options.
_WS_UNIX = "unix"  # \n only
_WS_WINDOWS = "windows"  # \r\n
_WS_LEGACY = "legacy"  # keep \r\n and \r


def _normalize_line_endings(text: str, mode: str) -> str:
    """Normalize line endings to the requested mode."""
    if mode == _WS_UNIX:
        text = text.replace("\r\n", "\n").replace("\r", "\n")
    elif mode == _WS_WINDOWS:
        text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\n", "\r\n")
    elif mode == _WS_LEGACY:
        text = text.replace("\r\n", "\n")
    return text


def _collapse_blank_lines(text: str, max_blank_lines: int = 1) -> str:
    """Reduce runs of blank lines to at most *max_blank_lines*."""
    if max_blank_lines < 0:
        return text
    pattern = re.compile(r"\n[ \t]*(?:\n[ \t]*){%d,}" % (max_blank_lines + 1))
    return pattern.sub("\n\n", text)


def _strip_leading_trailing_wspace(text: str) -> str:
    """Remove leading and trailing whitespace and blank lines."""
    text = text.strip()
    # Trim blank lines at edges
    text = re.sub(r"^\n+", "", text)
    text = re.sub(r"\n+$", "", text)
    return text


def normalize_whitespace(
    text: str,
    keep_code_indent: bool = DEFAULT_WHITESPACE_KEEP_CODE_INDENT,
    max_blank_lines: int = DEFAULT_WHITESPACE_MAX_BLANK_LINES,
    trim_edges: bool = DEFAULT_WHITESPACE_TRIM_EDGES,
    normalize_newlines: str = DEFAULT_WHITESPACE_NORMALIZE_NEWLINES,
) -> str:
    """Normalize whitespace while preserving paragraph structure and code.

    *keep_code_indent* preserves leading spaces/tabs on lines that look like
    code (lines starting with whitespace followed by a non-word character).
    """
    return normalize_whitespace_text(
        text,
        keep_code_indent=keep_code_indent,
        max_blank_lines=max_blank_lines,
        trim_edges=trim_edges,
        normalize_newlines=normalize_newlines,
    )


def normalize_whitespace_text(
    text: str,
    keep_code_indent: bool = DEFAULT_WHITESPACE_KEEP_CODE_INDENT,
    max_blank_lines: int = DEFAULT_WHITESPACE_MAX_BLANK_LINES,
    trim_edges: bool = DEFAULT_WHITESPACE_TRIM_EDGES,
    normalize_newlines: str = DEFAULT_WHITESPACE_NORMALIZE_NEWLINES,
) -> str:
    """Normalize whitespace while preserving paragraph structure and code.

    *keep_code_indent* preserves leading spaces/tabs on lines that look like
    code (lines starting with whitespace followed by a non-word character).
    """
    if not isinstance(text, str) or not text:
        return ""

    normalized = normalize_unicode_fn(text, form="NFC", remove_control=True).text

    # Normalize line endings first.
    normalized = _normalize_line_endings(normalized, normalize_newlines)

    # Detect code blocks: lines inside <pre>...</pre> or lines starting with
    # common code indicators.
    has_code_fence = bool(re.search(r"^(```|~~~|    |    )", normalized, re.MULTILINE))
    has_pre_block = "<pre>" in normalized.lower() or "</pre>" in normalized.lower()

    has_code = has_code_fence or has_pre_block
    is_code = has_code or _is_code_block(normalized)
    
    # If keep_code_indent is False, don't preserve indentation even for code
    preserve_indent = keep_code_indent and is_code
    
    if preserve_indent:
        # Keep indentation on code-like lines.
        lines = normalized.split("\n")
        processed_lines: list[str] = []
        in_pre = False
        for line in lines:
            lower = line.strip().lower()
            if lower.startswith("<pre>") or lower.startswith("<pre "):
                in_pre = True
                processed_lines.append(line)
                continue
            if lower.startswith("</pre>"):
                in_pre = False
                processed_lines.append(line)
                continue

            if in_pre:
                # Keep indentation on pre block lines
                processed_lines.append(line)
            elif has_code or _is_code_block(line):
                # Keep indentation on code-like lines
                processed_lines.append(line)
            else:
                # Normalize internal whitespace but preserve paragraph structure
                processed_lines.append(re.sub(r"[ \t]+", " ", line))
        normalized = "\n".join(processed_lines)
    else:
        # Non-code: collapse multiple spaces, preserve newlines as paragraph breaks
        normalized = re.sub(r"[ \t]+", " ", normalized)
        # Collapse spaces around newlines
        normalized = re.sub(r" *\n *", "\n", normalized)
        # Collapse multiple spaces (after newline processing)
        while "  " in normalized:
            normalized = re.sub(r"  ", " ", normalized)

    # Collapse excessive blank lines.
    normalized = _collapse_blank_lines(normalized, max_blank_lines)

    if trim_edges:
        normalized = _strip_leading_trailing_wspace(normalized)

    # Fix punctuation spacing: remove space before punctuation
    normalized = re.sub(r' ([.,!?;:])', r'\1', normalized)

    return normalized


def decode_html_entities(text: str) -> str:
    """Decode HTML entities (numeric and named) in *text*."""
    if not isinstance(text, str):
        return ""
    try:
        return _html.unescape(text)
    except Exception:
        # Fallback: decode numeric entities manually
        return re.sub(r"&#(\d+);", lambda m: chr(int(m.group(1))), text)


def _extract_tag_text(tag_match: re.Match, keep_tags: frozenset) -> str:
    """Extract text content from an HTML tag, keeping allowed tags."""
    tag_name = tag_match.group(1).lower()
    inner = tag_match.group(2)
    if tag_name in keep_tags:
        # Preserve some structure: convert to newline for block tags
        if tag_name in frozenset(("p", "div", "h1", "h2", "h3", "h4", "h5", "h6",
                                   "blockquote", "li", "td", "th", "tr")):
            # Recursively process inner content
            inner_text = html_clean_text(inner, keep_block_tags=True)
            return inner_text + "\n"
        elif tag_name == "br":
            return "\n"
        elif tag_name == "pre" or tag_name == "code":
            return inner
        else:
            return inner
    return ""


def html_clean_text(text: str, keep_block_tags: bool = True) -> str:
    """Clean HTML text: decode entities, remove unwanted tags, preserve structure.

    *keep_block_tags* controls whether structural tags like <p>, <div>, <h1>
    are converted to paragraph breaks instead of being removed.
    """
    if not isinstance(text, str):
        return ""

    # First decode HTML entities
    cleaned = decode_html_entities(text)

    # Remove script and style tags with their content (these are not text)
    cleaned = re.sub(r"<script[^>]*>.*?</script>", "", cleaned, flags=re.DOTALL | re.IGNORECASE)
    cleaned = re.sub(r"<style[^>]*>.*?</style>", "", cleaned, flags=re.DOTALL | re.IGNORECASE)
    cleaned = re.sub(r"<noscript[^>]*>.*?</noscript>", "", cleaned, flags=re.DOTALL | re.IGNORECASE)

    # Remove comments
    cleaned = re.sub(r"<!--.*?-->", "", cleaned, flags=re.DOTALL)

    # Remove unwanted tags (keeping their inner text if safe)
    strip_tags = DEFAULT_HTML_STRIP_TAGS - frozenset(("head",))  # keep head removal aggressive
    for tag in sorted(strip_tags, key=len, reverse=True):
        # Remove tag with content for non-text tags
        if tag in frozenset(("script", "style", "head", "meta", "link", "iframe",
                            "object", "embed", "applet", "form", "input",
                            "button", "select", "textarea", "nav", "footer", "header")):
            cleaned = re.sub(rf"<{tag}[^>]*>.*?</{tag}>", "", cleaned, flags=re.DOTALL | re.IGNORECASE)
            # Also handle self-closing variants
            cleaned = re.sub(rf"<{tag}[^>]*/>", "", cleaned, flags=re.IGNORECASE)
        else:
            # For other tags, keep inner text
            cleaned = re.sub(rf"<{tag}[^>]*>", "", cleaned, flags=re.IGNORECASE)
            cleaned = re.sub(rf"</{tag}>", "", cleaned, flags=re.IGNORECASE)

    # Handle block tags: convert to newlines or preserve
    if keep_block_tags:
        block_tags = frozenset(("p", "div", "h1", "h2", "h3", "h4", "h5", "h6",
                                "blockquote", "li", "td", "th", "tr"))
        for tag in block_tags:
            # Replace closing tags with newline
            cleaned = re.sub(rf"</{tag}>", "\n", cleaned, flags=re.IGNORECASE)
            # Remove opening tags (keep content)
            cleaned = re.sub(rf"<{tag}[^>]*>", "", cleaned, flags=re.IGNORECASE)
            # Handle self-closing
            cleaned = re.sub(rf"<{tag}[^>]*/>", "\n", cleaned, flags=re.IGNORECASE)

        # Handle <br> as newline
        cleaned = re.sub(r"<br\s*/?>", "\n", cleaned, flags=re.IGNORECASE)

        # Handle <pre> and <code> by keeping content but removing tags
        for tag in ("pre", "code"):
            cleaned = re.sub(rf"<{tag}[^>]*>", "", cleaned, flags=re.IGNORECASE)
            cleaned = re.sub(rf"</{tag}>", "", cleaned, flags=re.IGNORECASE)
    else:
        # Remove all tags
        cleaned = re.sub(r"<[^>]+>", "", cleaned)

    # Decode entities again after tag removal (may have introduced new ones)
    cleaned = decode_html_entities(cleaned)

    # Clean up whitespace after HTML processing
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    cleaned = re.sub(r" *\n *", "\n", cleaned)
    cleaned = _collapse_blank_lines(cleaned, DEFAULT_WHITESPACE_MAX_BLANK_LINES)

    return cleaned.strip()


def clean_html(text: str) -> str:
    """Convenience: clean HTML content to plain text."""
    return html_clean_text(text)


def clean_text(
    text: str,
    normalize_unicode: bool = True,
    normalize_whitespace: bool = True,
    clean_html_content: bool = False,
    unicode_form: str = "NFC",
) -> str:
    """Full text cleaning pipeline.

    Steps (in order):
    1. Unicode normalization (NFC) + control character removal
    2. HTML entity decoding and tag cleaning (if *clean_html_content*)
    3. Whitespace normalization (paragraph preservation, code indent kept)
    """
    if not isinstance(text, str):
        return ""

    steps: list[tuple[str, str]] = []
    cleaned = text

    if normalize_unicode:
        result = normalize_unicode_fn(cleaned, form=unicode_form, remove_control=True)
        cleaned = result.text
        steps.append(("unicode_normalize", unicode_form))

    if clean_html_content:
        cleaned = html_clean_text(cleaned)
        steps.append(("html_clean", "strip_tags"))

    if normalize_whitespace:
        cleaned = normalize_whitespace_text(
            cleaned,
            keep_code_indent=DEFAULT_WHITESPACE_KEEP_CODE_INDENT,
            max_blank_lines=DEFAULT_WHITESPACE_MAX_BLANK_LINES,
            trim_edges=DEFAULT_WHITESPACE_TRIM_EDGES,
            normalize_newlines=DEFAULT_WHITESPACE_NORMALIZE_NEWLINES,
        )
        steps.append(("whitespace_normalize", "done"))

    return cleaned


def _is_code_block(text: str) -> bool:
    """Return True when *text* looks like a code block."""
    if not text or len(text) < 30:
        return False
    # Common code indicators
    code_indicators = (
        "def ", "function ", "class ", "import ", "from ", "return ",
        "if ", "for ", "while ", "print(", "console.log", "fn ",
        "pub ", "let ", "const ", "var ", "int ", "float ", "double ",
        "struct ", "enum ", "impl ", "=>", "->", "&&", "||", "<>",
        "/*", "//", "#", "`", "```", "~~~",
    )
    text_lower = text.lower()
    matches = sum(1 for indicator in code_indicators if indicator in text_lower)
    # Require at least 2 indicators or high density of indicators
    return matches >= 2 or (matches >= 1 and len(text) < 200)


def _is_mathematical_text(text: str) -> bool:
    """Return True when *text* likely contains significant math notation."""
    math_symbols = set("∫∂∇∑∏∏∞±√∝∠∡∢∣∤∥∦∧∨∩∪⊂⊃⊆⊇⊕⊗⊥⊿")
    math_count = sum(1 for c in text if c in math_symbols)
    return math_count > len(text) * 0.01  # > 1% math symbols


def _preserve_special_content(text: str) -> bool:
    """Return True if text should preserve its special formatting.

    This includes code blocks, mathematical notation, tables, and CJK text
    that should not be whitespace-normalized aggressively.
    """
    if _is_code_block(text):
        return True
    if _is_mathematical_text(text):
        return True
    # CJK text: high proportion of CJK characters
    cjk_count = sum(1 for c in text if _is_cjk_char(c))
    if cjk_count > len(text) * 0.3:
        return True
    return False


def _is_cjk_char(c: str) -> bool:
    """Return True if *c* is a CJK (Chinese/Japanese/Korean) character."""
    cp = ord(c)
    return (
        (0x4E00 <= cp <= 0x9FFF)  # CJK Unified Ideographs
        or (0x3400 <= cp <= 0x4DBF)  # CJK Extension A
        or (0x20000 <= cp <= 0x2A6DF)  # CJK Extension B
        or (0x3040 <= cp <= 0x309F)  # Hiragana
        or (0x30A0 <= cp <= 0x30FF)  # Katakana
        or (0xAC00 <= cp <= 0xD7AF)  # Hangul Syllables
        or (0x1100 <= cp <= 0x11FF)  # Hangul Jamo
        or (0x3130 <= cp <= 0x318F)  # Hangul Compatibility Jamo
    )


def clean_document(document: dict[str, Any] | object, text_field: str = "text") -> dict[str, Any]:
    """Clean a document dict or Document object, returning a new dict with cleaned text."""
    # Handle Document objects (from schemas.document_schema)
    if hasattr(document, 'to_dict'):
        document = document.to_dict()
    elif not isinstance(document, dict):
        try:
            document = dict(document)
        except (TypeError, ValueError):
            return {"text": "", "metadata": {"cleaning_error": "cannot_convert_to_dict"}}
    
    cleaned = dict(document)
    original_text = document.get(text_field, "")
    if isinstance(original_text, str):
        cleaned[text_field] = clean_text(original_text)
    
    # Ensure required fields exist (fill with defaults if missing)
    cleaned.setdefault("schema_version", "1.0.0")
    cleaned.setdefault("document_id", "doc-" + str(hash(str(cleaned))))
    cleaned.setdefault("source", {"source_id": "unknown", "source_name": "unknown", "source_type": "dataset", "source_url": "", "license": "unknown", "collected_at": ""})
    cleaned.setdefault("content", {"title": None, "author": None, "language": None, "document_type": None, "topics": []})
    cleaned.setdefault("statistics", {"word_count": None, "character_count": None, "paragraph_count": None})
    cleaned.setdefault("processing", {"pipeline_version": "1.0.0", "processed_at": "", "extraction_method": "cleaner"})
    cleaned.setdefault("metadata", {})
    
    # Store provenance
    cleaned["metadata"]["cleaning_applied"] = True
    cleaned["metadata"]["cleaning_steps"] = ["unicode_normalize", "whitespace_normalize"]
    if _preserve_special_content(original_text):
        cleaned["metadata"]["special_content_preserved"] = True
    return cleaned


class CleaningReport(NamedTuple):
    """Report for a single document cleaning operation."""
    original_length: int
    cleaned_length: int
    characters_removed: int
    unicode_normalized: bool
    html_tags_removed: int
    control_chars_removed: int
    blank_lines_collapsed: int
    code_indent_preserved: bool
    special_content_flag: bool


def cleaning_report(original: str, cleaned: str, html_tags_removed: int = 0) -> CleaningReport:
    """Generate a cleaning report comparing original and cleaned text."""
    orig = original if isinstance(original, str) else ""
    cln = cleaned if isinstance(cleaned, str) else ""
    return CleaningReport(
        original_length=len(orig),
        cleaned_length=len(cln),
        characters_removed=len(orig) - len(cln),
        unicode_normalized=normalize_unicode_fn(orig).normalized,
        html_tags_removed=html_tags_removed,
        control_chars_removed=len(orig) - len(normalize_unicode_fn(orig, remove_control=False).text),
        blank_lines_collapsed=orig.count("\n\n\n") if orig.count("\n\n\n") > 0 else 0,
        code_indent_preserved=_preserve_special_content(orig) or _is_code_block(orig),
        special_content_flag=_preserve_special_content(orig),
    )
