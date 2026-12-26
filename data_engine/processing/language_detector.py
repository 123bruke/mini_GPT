"""Language detection engine with confidence scores and multilingual support.

Supports: English, Amharic, Afaan Oromo, plus script-based fallback for
other languages where practical.

Uses lightweight approaches:
- Script range analysis (fast, no external deps)
- Stopword/word-pattern frequency analysis
- Character n-gram frequency for supported languages
- Short document heuristics
- Multilingual detection (dominant + secondary languages)

Does not load multiple large models unnecessarily.
"""
from __future__ import annotations

import re
from collections import Counter
from typing import Any
from typing import NamedTuple

# ------------------------------------------------------------------
# Script ranges for language detection (Unicode blocks)
# ------------------------------------------------------------------

SCRIPT_RANGES: dict[str, tuple[tuple[int, int], ...]] = {
    "am": ((0x1200, 0x137F), (0x1380, 0x139F), (0x2D80, 0x2DDF)),  # Ethiopic, Ge'ez
    "ar": ((0x0600, 0x06FF), (0x0750, 0x077F), (0x08A0, 0x08FF)),  # Arabic
    "he": ((0x0590, 0x05FF),),  # Hebrew
    "hi": ((0x0900, 0x097F),),  # Devanagari
    "bn": ((0x0980, 0x09FF),),  # Bengali
    "th": ((0x0E00, 0x0E7F),),  # Thai
    "ja": ((0x3040, 0x30FF), (0x4E00, 0x9FFF)),  # Japanese (Hiragana+Kanji)
    "ko": ((0xAC00, 0xD7AF), (0x1100, 0x11FF)),  # Korean (Hangul)
    "ru": ((0x0400, 0x052F),),  # Cyrillic
    "el": ((0x0370, 0x03FF),),  # Greek
    "zh": ((0x4E00, 0x9FFF), (0x3400, 0x4DBF)),  # Chinese
    "hy": ((0x0530, 0x058F),),  # Armenian
    "ka": ((0x10A0, 0x10FF),),  # Georgian
    "cy": ((0x0100, 0x024F),),  # Latin Extended (Welsh, etc.)
    "ta": ((0x0B80, 0x0BFF),),  # Tamil
    "te": ((0x0C00, 0x0C7F),),  # Telugu
    "mr": ((0x0E00, 0x0E7F), (0x0E80, 0x0EFF)),  # Marathi/Devanagari area
    "gu": ((0x0A80, 0x0AFF),),  # Gujarati
    "kn": ((0x0C80, 0x0CFF),),  # Kannada
    "ml": ((0x0D00, 0x0D7F),),  # Malayalam
    "pa": ((0x0A00, 0x0A7F),),  # Punjabi (Gurmukhi)
}

# Languages that share a script but can be distinguished by words
SCRIPT_ONLY_LANGUAGES = frozenset(("en", "fr", "de", "es", "it", "pt", "nl", "pl"))


# ------------------------------------------------------------------
# Language-specific word lists and patterns
# ------------------------------------------------------------------

# Common words for supported languages (lowercase, frequent lemmas/words)
COMMON_WORDS: dict[str, frozenset[str]] = {
    "en": frozenset({
        "the", "and", "is", "of", "to", "in", "that", "for", "with",
        "this", "it", "was", "on", "as", "are", "be", "by", "or",
        "an", "a", "from", "has", "have", "not", "but", "they", "he",
        "she", "we", "you", "his", "her", "its", "their", "our",
        "at", "which", "who", "what", "when", "where", "why", "how",
    }),
    "am": frozenset({  # Amharic common words
        "የ", "የሚ", "ነው", "በ", "ከ", "ሁለት", "ት", "ዳ", "ሆናን",
        "ይህ", "ነበረ", "እና", "ነበረው", "ነበሩት", "አለ", "አሉ",
        "ጥሩ", "ከምን", "እንደ", "ከሆነ", "ስለ", "እንግዲህ", "ከዚያ",
        "ጽሑፍ", "ልእለት", "ሀገር", "ኢትዮጵያ", "አማርኛ",
        "እንዴት", "ነው", "ነበረ", "አሉ", "እና", "ከፍት", "ጥሩ",
        "ድርጅት", "መንግስት", "ተፈጥሮ", "ደህና", "ከሰማይ",
    }),
    "or": frozenset({  # Afaan Oromo common words (approximate)
        "kan", "kana", "ta'a", "wwan", "fi", "hana", "geyyi",
        "tokkoon", "sadarkaan", "hundaa", "ykn", "heeddu", "dhokse",
        "baay'ee", "raagoo", "wal", "hamma", "meer", "deeman",
    }),
    "fr": frozenset({"le", "la", "les", "des", "du", "de", "un", "une", "et", "en",
                      "est", "pas", "son", "sur", "avec", "par", "pour", "dans", "que"}),
    "de": frozenset({"der", "die", "das", "und", "ist", "in", "zu", "von", "mit",
                      "auf", "für", "ein", "eine", "den", "dem", "des", "nicht"}),
    "es": frozenset({"el", "la", "los", "las", "de", "en", "y", "que", "se", "un",
                      "una", "por", "con", "para", "como", "está", "es", "son"}),
    "it": frozenset({"il", "lo", "la", "le", "i", "gli", "le", "di", "a", "da",
                      "in", "con", "su", "per", "tra", "fra", "che", "è", "sono"}),
    "pt": frozenset({"o", "a", "os", "as", "de", "do", "da", "em", "para", "com",
                      "que", "é", "se", "um", "uma", "no", "na", "por", "como"}),
    "nl": frozenset({"de", "het", "een", "en", "van", "dat", "is", "in", "op",
                      "te", "voor", "werd", "aan", "zijn", "had", "tegen"}),
    "pl": frozenset({"i", "w", "na", "do", "za", "ze", "z", "od", "przez", "ze",
                      "jest", "się", "nie", "to", "co", "po", "u", "zewnętrz"}),
}

# Script-to-language mapping for languages identifiable by script alone
SCRIPT_LANGUAGES: dict[str, str] = {
    "am": "am",  # Ethiopic → Amharic/Afaan Oromo (both use Ethiopic)
    "ar": "ar",
    "he": "he",
    "hi": "hi",
    "bn": "bn",
    "th": "th",
    "ja": "ja",
    "ko": "ko",
    "ru": "ru",
    "el": "el",
    "zh": "zh",
    "hy": "hy",
    "ka": "ka",
    "ta": "ta",
    "te": "te",
    "gu": "gu",
    "kn": "kn",
    "ml": "ml",
    "pa": "pa",
}

# ------------------------------------------------------------------
# Character n-gram frequency models (lightweight, built-in)
# ------------------------------------------------------------------

# Simple character bigram/trigram frequency indicators for supported languages.
# Higher frequency of these n-grams in text suggests that language.
# These are approximate, not full statistical models.
ENGLISH_BIGRAMS: frozenset[str] = frozenset({
    "th", "he", "in", "er", "an", "re", "on", "at", "en", "nd",
    "ti", "es", "or", "te", "of", "ed", "is", "it", "al", "ar",
    "st", "to", "nt", "ng", "se", "ha", "as", "ou", "io", "le",
})

AMHARIC_BIGRAMS: frozenset[str] = frozenset({
    "ከ", "በ", "የ", "ለ", "ዳ", "ሆ", "ን", "ሁ", "ለም", "ነ",
    "ጥ", "ረ", "ዲ", "ሚ", "ከም", "በቀ", "የተ", "በላ", "ለመ",
    "ጽ", "ሃ", "ፍ", "ገ", "ዝ", "ጊ", "ጠ", "ጦ", "መ", "ህ",
})

OROMO_BIGRAMS: frozenset[str] = frozenset({
    "ka", "na", "ta", "fi", "ma", "ga", "la", "sa", "ha", "wa",
    "to", "fo", "so", "bo", "me", "da", "ra", "ni", "bi",
})


# ------------------------------------------------------------------
# Result types
# ------------------------------------------------------------------


class LanguageResult(NamedTuple):
    """Result of language detection with confidence and metadata."""

    language: str  # Primary detected language code, "und" if unknown
    confidence: float  # 0.0 to 1.0, or 0.0 if unknown
    method: str  # Detection method used: "script", "word", "ngram", "mixed"
    is_multilingual: bool  # Whether text contains multiple languages
    secondary_languages: list[str]  # Other languages detected (if any)
    script: str | None  # Script detected, if identifiable
    notes: list[str]  # Debug/explanation notes


class LanguageDetectionConfig(NamedTuple):
    """Configuration for language detection behavior."""

    min_text_length: int = 20  # Minimum characters for reliable detection
    short_document_threshold: int = 100  # Text length below which short heuristics apply
    confidence_threshold: float = 0.3  # Minimum confidence for a "known" result
    multilingual_threshold: float = 0.2  # Ratio of secondary script chars to flag multilingual
    max_secondary_languages: int = 3  # Maximum secondary languages to report
    use_word_analysis: bool = True  # Enable word-based analysis
    use_ngram_analysis: bool = True  # Enable n-gram analysis
    use_script_analysis: bool = True  # Enable script-based analysis


# ------------------------------------------------------------------
# Core detection functions
# ------------------------------------------------------------------


def _get_script_profile(text: str) -> dict[str, int]:
    """Count characters in each script range for *text*."""
    counts: Counter[str] = Counter()
    letter_count = 0
    for char in text:
        if char.isalpha():
            letter_count += 1
            cp = ord(char)
            for lang, ranges in SCRIPT_RANGES.items():
                for start, end in ranges:
                    if start <= cp <= end:
                        counts[lang] += 1
                        break
    return dict(counts), letter_count


def _script_language_from_counts(counts: dict[str, int], letter_count: int) -> str | None:
    """Return language if one script dominates significantly."""
    if not counts or letter_count < 2:
        return None
    primary, hits = max(counts.items(), key=lambda x: x[1])
    if hits >= 2 and hits / letter_count >= 0.2:
        # Strong script signal
        if primary in SCRIPT_LANGUAGES:
            return SCRIPT_LANGUAGES[primary]
        # Default to script-only language code
        return primary
    return None


def _word_language_from_text(text: str) -> tuple[str | None, float]:
    """Detect language from common word frequency, return (lang, score)."""
    words = _extract_words(text)
    if not words:
        return None, 0.0

    scores: dict[str, float] = {}
    for lang, common in COMMON_WORDS.items():
        matches = sum(1 for w in words if w in common)
        scores[lang] = matches / len(words)

    if not scores:
        return None, 0.0

    best_lang = max(scores, key=scores.get)
    best_score = scores[best_lang]
    return (best_lang, best_score) if best_score > 0.05 else (None, 0.0)


def _ngram_language_from_text(text: str) -> tuple[str | None, float]:
    """Detect language from character n-gram frequency, return (lang, score)."""
    if len(text) < 10:
        return None, 0.0

    bigrams = _extract_bigrams(text)
    if not bigrams:
        return None, 0.0

    # Score each language by how many of its characteristic bigrams appear
    scores: dict[str, float] = {}
    for lang, ngrams in [("en", ENGLISH_BIGRAMS),
                          ("am", AMHARIC_BIGRAMS),
                          ("or", OROMO_BIGRAMS)]:
        matches = sum(1 for bg in bigrams if bg.lower() in ngrams)
        scores[lang] = matches / len(bigrams)

    if not scores:
        return None, 0.0

    best_lang = max(scores, key=scores.get)
    best_score = scores[best_lang]
    return (best_lang, best_score) if best_score > 0.03 else (None, 0.0)


def _extract_words(text: str) -> list[str]:
    """Extract lowercase words from text, stripping punctuation."""
    # Handle whitespace-separated tokens, then strip leading/trailing punctuation
    tokens = re.findall(r"[^\s]+", text.lower())
    words = []
    for token in tokens:
        # Strip common punctuation from edges
        stripped = re.sub(r"^[^\w]+|[^\w]+$", "", token)
        if stripped and len(stripped) >= 2:
            words.append(stripped)
    return words


def _extract_bigrams(text: str) -> list[str]:
    """Extract character bigrams from text (normalized to lowercase)."""
    if len(text) < 2:
        return []
    text_lower = text.lower()
    return [text_lower[i:i+2] for i in range(len(text_lower) - 1)]


def detect_language(
    text: str,
    config: LanguageDetectionConfig | None = None,
) -> LanguageResult:
    """Detect the dominant language of *text* with confidence and metadata.

    Returns a LanguageResult with:
    - language: best-guess language code ("und" if unknown)
    - confidence: 0.0 to 1.0
    - method: how the result was derived
    - is_multilingual: whether text contains multiple scripts/languages
    - secondary_languages: other detected languages (if any)
    - script: detected script (if identifiable)
    - notes: explanatory notes
    """
    if config is None:
        config = LanguageDetectionConfig()

    if not isinstance(text, str):
        return LanguageResult(
            language="und", confidence=0.0, method="none",
            is_multilingual=False, secondary_languages=[],
            script=None, notes=["Empty or non-string input"],
        )

    text_len = len(text)
    notes: list[str] = []

    # Short document handling
    if text_len < config.min_text_length:
        return LanguageResult(
            language="und",
            confidence=0.0,
            method="too_short",
            is_multilingual=False,
            secondary_languages=[],
            script=None,
            notes=[f"Text too short ({text_len} chars < {config.min_text_length})"],
        )

    is_short = text_len < config.short_document_threshold

    # Script analysis
    script_counts, letter_count = _get_script_profile(text)
    script_lang = None
    script_confidence = 0.0

    if config.use_script_analysis and script_counts:
        script_lang = _script_language_from_counts(script_counts, letter_count)
        if script_lang:
            script_confidence = max(
                script_counts[max(script_counts, key=script_counts.get)] / letter_count,
                0.0,
            )
            notes.append(f"Script analysis: {script_lang} ({script_confidence:.2f})")

    # Word analysis
    word_lang = None
    word_score = 0.0
    if config.use_word_analysis and not is_short:
        word_lang, word_score = _word_language_from_text(text)
        if word_lang:
            notes.append(f"Word analysis: {word_lang} ({word_score:.2f})")

    # N-gram analysis
    ngram_lang = None
    ngram_score = 0.0
    if config.use_ngram_analysis:
        ngram_lang, ngram_score = _ngram_language_from_text(text)
        if ngram_lang:
            notes.append(f"N-gram analysis: {ngram_lang} ({ngram_score:.2f})")

    # Multilingual detection
    is_multilingual = False
    secondary_languages: list[str] = []
    if len(script_counts) >= 2:
        # Multiple scripts detected
        sorted_scripts = sorted(script_counts.items(), key=lambda x: x[1], reverse=True)
        primary_script = sorted_scripts[0][0]
        primary_count = sorted_scripts[0][1]
        for secondary, count in sorted_scripts[1:]:
            ratio = count / letter_count if letter_count > 0 else 0
            if ratio >= config.multilingual_threshold:
                # Check if this maps to a known language
                sec_lang = SCRIPT_LANGUAGES.get(secondary, secondary)
                if sec_lang != script_lang and sec_lang not in secondary_languages:
                    secondary_languages.append(sec_lang)
                    is_multilingual = True
                    notes.append(f"Multilingual: secondary script {secondary} ({ratio:.2f})")
            if len(secondary_languages) >= config.max_secondary_languages:
                break

    # Combine results with confidence weighting
    candidates: list[tuple[str, float, str]] = []

    if script_lang:
        candidates.append((script_lang, script_confidence, "script"))
    if word_lang:
        # Word-based confidence: use word score but cap reasonably
        word_conf = min(word_score * 5, 1.0) if word_score > 0.05 else word_score
        candidates.append((word_lang, word_conf, "word"))
    if ngram_lang:
        ngram_conf = min(ngram_score * 5, 1.0) if ngram_score > 0.03 else ngram_score
        candidates.append((ngram_lang, ngram_conf, "ngram"))

    # If multiple methods agree, boost confidence
    if candidates:
        # Group by language
        lang_groups: dict[str, list[tuple[float, str]]] = {}
        for lang, conf, method in candidates:
            lang_groups.setdefault(lang, []).append((conf, method))

        best_lang = None
        best_confidence = 0.0
        best_method = "script" if script_lang else "word" if word_lang else "ngram" if ngram_lang else "none"

        for lang, confs in lang_groups.items():
            avg_conf = sum(c for c, _ in confs) / len(confs)
            # Boost if multiple methods agree
            if len(confs) >= 2:
                avg_conf = min(avg_conf * 1.3, 1.0)  # Agreement bonus
            if avg_conf > best_confidence:
                best_confidence = avg_conf
                best_lang = lang
                # Use the most reliable method
                if "word" in [m for _, m in confs]:
                    best_method = "word"
                elif "ngram" in [m for _, m in confs]:
                    best_method = "ngram"
                else:
                    best_method = "script"

        # Apply confidence threshold
        if best_confidence < config.confidence_threshold:
            best_lang = "und"
            best_confidence = 0.0

        if not best_lang:
            best_lang = "und"
            best_confidence = 0.0

        return LanguageResult(
            language=best_lang,
            confidence=best_confidence,
            method=best_method,
            is_multilingual=is_multilingual,
            secondary_languages=secondary_languages,
            script=script_lang,
            notes=notes if notes else ["Detection inconclusive"],
        )

    # Fallback: no detection possible
    return LanguageResult(
        language="und",
        confidence=0.0,
        method="none",
        is_multilingual=False,
        secondary_languages=[],
        script=script_lang,
        notes=notes if notes else ["No language signals detected"],
    )


def detect_language_safe(text: str) -> dict[str, Any]:
    """Return language detection as a dict (safe for serialization)."""
    result = detect_language(text)
    return {
        "language": result.language,
        "confidence": result.confidence,
        "method": result.method,
        "is_multilingual": result.is_multilingual,
        "secondary_languages": result.secondary_languages,
        "script": result.script,
        "notes": result.notes,
    }


def is_multilingual_document(text: str, threshold: float = 0.15) -> bool:
    """Return True if *text* contains significant multiple languages."""
    if not text or len(text) < 50:
        return False
    result = detect_language(text)
    return result.is_multilingual


def get_dominant_language(text: str) -> str:
    """Return the most likely language code for *text*, "und" if unknown."""
    return detect_language(text).language


def get_language_confidence(text: str) -> float:
    """Return confidence of language detection for *text*."""
    return detect_language(text).confidence


def detect_language_from_record(record: dict[str, Any], text_field: str = "text") -> dict[str, Any]:
    """Detect language from a record dict, returning detection metadata."""
    text = record.get(text_field, "")
    if not isinstance(text, str):
        text = str(text) if text else ""
    detection = detect_language_safe(text)
    return {
        "language": detection["language"],
        "language_confidence": detection["confidence"],
        "language_detection_method": detection["method"],
        "is_multilingual": detection["is_multilingual"],
        "secondary_languages": detection["secondary_languages"],
        "script": detection["script"],
        "notes": detection["notes"],
    }


# ------------------------------------------------------------------
# Afaan Oromo support
# ------------------------------------------------------------------

OROMO_ALPHABET = frozenset({
    'a', 'b', 'c', 'd', 'e', 'f', 'g', 'gg', 'h', 'i', 'j', 'k',
    'kh', 'l', 'm', 'n', 'ng', 'ny', 'o', 'p', 'q', 'r', 's',
    "sh", 't', 'ch', 'th', 'u', 'v', 'w', 'x', 'y', 'z',
    "dh", "nh", "ny", "rr", "s'", "x'",  # Oromo-specific
})

# Oromo vowels and common patterns
OROMO_VOWELS = frozenset({"a", "e", "i", "o", "u"})
OROMO_DIPHTHONGS = frozenset({"ay", "ey", "oy", "aw", "ew"})


def _hint_oromo_words(text: str) -> float:
    """Return a heuristic Oromo score for *text*."""
    words = _extract_words(text)
    if not words:
        return 0.0
    score = 0.0
    for word in words:
        w = word.lower()
        # Oromo often has consonant clusters like "dh", "sh", "ny", "ng"
        if "dh" in w or "sh" in w or "ny" in w or "ng" in w:
            score += 0.1
        # Common Oromo words
        if w in {"kan", "kana", "ta'a", "wwan", "fi", "hana", "geyyi",
                 "ykn", "heeddu", "dhokse", "baay'ee", "raagoo", "wal"}:
            score += 0.3
        # Oromo vowel patterns: words often end in vowels
        if w and w[-1] in OROOMO_VOWELS:
            score += 0.05
    return min(score / max(1, len(words)), 1.0)


def language_hints(text: str) -> dict[str, Any]:
    """Return language hints for debugging/tuning."""
    result = detect_language(text)
    hints: dict[str, Any] = {
        "language": result.language,
        "confidence": result.confidence,
        "method": result.method,
        "is_multilingual": result.is_multilingual,
        "secondary_languages": result.secondary_languages,
        "script": result.script,
        "notes": result.notes,
    }
    # Add Oromo-specific hints
    if result.script == "am":  # Could be Amharic or Afaan Oromo
        or_score = _hint_oromo_words(text)
        hints["oromo_heuristic_score"] = or_score
        if or_score > 0.3:
            hints["possible_oromo"] = True
            if result.confidence < 0.5:
                hints["suggested_language"] = "or"
    return hints
