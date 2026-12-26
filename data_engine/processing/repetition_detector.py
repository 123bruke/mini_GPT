"""Repetition detection for document quality assessment.

Detects multiple forms of repetition:
- Sentence frequency analysis
- Paragraph repetition
- N-gram repetition
- Character repetition ratios
- Token repetition statistics

All signals are explainable and individually available.
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from typing import Any
from typing import NamedTuple


# ------------------------------------------------------------------
# Result types
# ------------------------------------------------------------------


class RepetitionResult(NamedTuple):
    """Complete repetition analysis result."""

    sentence_repetition_ratio: float
    paragraph_repetition_ratio: float
    ngram_repetition_ratio: float
    character_repetition_ratio: float
    token_repetition_ratio: float
    repeated_sentences: list[str]
    repeated_paragraphs: list[str]
    repeated_ngrams: list[tuple[str, int, float]]
    character_repetition_spans: list[tuple[int, int, str]]
    token_repetition_spans: list[tuple[int, int, str]]
    flags: list[str]
    explanation: str


class RepetitionConfig(NamedTuple):
    """Configuration for repetition detection."""

    # Thresholds (ratio of repeated to total)
    sentence_threshold: float = 0.2  # > 20% repeated sentences is flagged
    paragraph_threshold: float = 0.3  # > 30% repeated paragraphs
    ngram_threshold: float = 0.15  # > 15% repeated ngrams
    character_threshold: float = 0.1  # > 10% character repetition
    token_threshold: float = 0.25  # > 25% token repetition

    # N-gram settings
    ngram_size: int = 3  # Trigram by default
    ngram_min_count: int = 3  # Minimum count to consider "repeated"

    # Minimum text length
    min_text_length: int = 50


# ------------------------------------------------------------------
# Public API
# ------------------------------------------------------------------


def repetition_report(text: str, config: RepetitionConfig | None = None) -> RepetitionResult:
    """Run full repetition analysis on *text*, returning a RepetitionResult."""
    if config is None:
        config = RepetitionConfig()

    if not isinstance(text, str):
        text = ""

    text_len = len(text.strip())
    if text_len < config.min_text_length:
        return RepetitionResult(
            sentence_repetition_ratio=0.0,
            paragraph_repetition_ratio=0.0,
            ngram_repetition_ratio=0.0,
            character_repetition_ratio=0.0,
            token_repetition_ratio=0.0,
            repeated_sentences=[],
            repeated_paragraphs=[],
            repeated_ngrams=[],
            character_repetition_spans=[],
            token_repetition_spans=[],
            flags=["too_short_for_repetition_analysis"],
            explanation=f"Text too short ({text_len} < {config.min_text_length})",
        )

    # Sentence repetition
    sentences = _extract_sentences(text)
    sent_result = _analyze_sentence_repetition(sentences, config)

    # Paragraph repetition
    paragraphs = _extract_paragraphs(text)
    para_result = _analyze_paragraph_repetition(paragraphs, config)

    # N-gram repetition
    ngrams = _extract_ngrams(text, config.ngram_size)
    ngram_result = _analyze_ngram_repetition(ngrams, config)

    # Character repetition
    char_result = _analyze_character_repetition(text, config)

    # Token repetition
    tokens = _extract_tokens(text)
    token_result = _analyze_token_repetition(tokens, config)

    # Combine flags
    all_flags = []
    if sent_result.flagged:
        all_flags.append(f"sentence_repetition: {sent_result.ratio:.2f}")
    if para_result.flagged:
        all_flags.append(f"paragraph_repetition: {para_result.ratio:.2f}")
    if ngram_result.flagged:
        all_flags.append(f"ngram_repetition: {ngram_result.ratio:.2f}")
    if char_result.flagged:
        all_flags.append(f"character_repetition: {char_result.ratio:.2f}")
    if token_result.flagged:
        all_flags.append(f"token_repetition: {token_result.ratio:.2f}")

    explanation_parts = []
    if all_flags:
        explanation_parts.append("Repetition detected:")
        explanation_parts.extend(all_flags)
    else:
        explanation_parts.append("No significant repetition detected")

    return RepetitionResult(
        sentence_repetition_ratio=sent_result.ratio,
        paragraph_repetition_ratio=para_result.ratio,
        ngram_repetition_ratio=ngram_result.ratio,
        character_repetition_ratio=char_result.ratio,
        token_repetition_ratio=token_result.ratio,
        repeated_sentences=sent_result.repeated,
        repeated_paragraphs=para_result.repeated,
        repeated_ngrams=ngram_result.repeated,
        character_repetition_spans=char_result.spans,
        token_repetition_spans=token_result.spans,
        flags=all_flags,
        explanation="\n".join(explanation_parts),
    )


def sentence_repetition_ratio(text: str) -> float:
    """Return the ratio of repeated sentences in *text*."""
    if not text or len(text.strip()) < 50:
        return 0.0
    sentences = _extract_sentences(text)
    if not sentences:
        return 0.0
    result = _analyze_sentence_repetition(sentences, RepetitionConfig())
    return result.ratio


def paragraph_repetition_ratio(text: str) -> float:
    """Return the ratio of repeated paragraphs in *text*."""
    if not text or len(text.strip()) < 50:
        return 0.0
    paragraphs = _extract_paragraphs(text)
    if not paragraphs:
        return 0.0
    result = _analyze_paragraph_repetition(paragraphs, RepetitionConfig())
    return result.ratio


def ngram_repetition_ratio(text: str, ngram_size: int = 3) -> float:
    """Return the ratio of repeated n-grams in *text*."""
    if not text or len(text.strip()) < 50:
        return 0.0
    ngrams = _extract_ngrams(text, ngram_size)
    if not ngrams:
        return 0.0
    config = RepetitionConfig()
    config_n = RepetitionConfig(ngram_size=ngram_size)  # Override ngram size
    result = _analyze_ngram_repetition(ngrams, config_n)
    return result.ratio


def character_repetition_ratio(text: str) -> float:
    """Return the ratio of character repetition in *text*."""
    if not text or len(text.strip()) < 50:
        return 0.0
    result = _analyze_character_repetition(text, RepetitionConfig())
    return result.ratio


def token_repetition_ratio(text: str) -> float:
    """Return the ratio of token repetition in *text*."""
    if not text or len(text.strip()) < 50:
        return 0.0
    tokens = _extract_tokens(text)
    if not tokens:
        return 0.0
    result = _analyze_token_repetition(tokens, RepetitionConfig())
    return result.ratio


# ------------------------------------------------------------------
# Internal analysis helpers
# ------------------------------------------------------------------


class _RepetitionAnalysis(NamedTuple):
    ratio: float
    repeated: list[Any]
    flagged: bool
    spans: list[Any] = []  # For character repetition spans


def _analyze_sentence_repetition(
    sentences: list[str],
    config: RepetitionConfig,
) -> _RepetitionAnalysis:
    """Analyze repetition among sentences."""
    if not sentences:
        return _RepetitionAnalysis(ratio=0.0, repeated=[], flagged=False)

    # Normalize sentences for comparison
    normalized = [_normalize_for_comparison(s) for s in sentences]

    # Count frequencies
    counter = Counter(normalized)
    total = len(sentences)
    repeated_count = sum(1 for count in counter.values() if count > 1)

    ratio = repeated_count / total if total > 0 else 0.0
    flagged = ratio >= config.sentence_threshold

    repeated_sentences = [
        sentences[i]
        for i, norm in enumerate(normalized)
        if counter[norm] > 1
    ]

    return _RepetitionAnalysis(
        ratio=ratio,
        repeated=repeated_sentences[:10],  # Top 10
        flagged=flagged,
        spans=[],
    )


def _analyze_paragraph_repetition(
    paragraphs: list[str],
    config: RepetitionConfig,
) -> _RepetitionAnalysis:
    """Analyze repetition among paragraphs."""
    if not paragraphs:
        return _RepetitionAnalysis(ratio=0.0, repeated=[], flagged=False)

    normalized = [_normalize_for_comparison(p) for p in paragraphs if p.strip()]
    if not normalized:
        return _RepetitionAnalysis(ratio=0.0, repeated=[], flagged=False)

    counter = Counter(normalized)
    total = len(normalized)
    repeated_count = sum(1 for count in counter.values() if count > 1)

    ratio = repeated_count / total if total > 0 else 0.0
    flagged = ratio >= config.paragraph_threshold

    # Find the original paragraphs that are repeated
    repeated_paragraphs = []
    for para in paragraphs:
        norm = _normalize_for_comparison(para)
        if counter.get(norm, 0) > 1 and para.strip():
            if para not in repeated_paragraphs:
                repeated_paragraphs.append(para)

    return _RepetitionAnalysis(
        ratio=ratio,
        repeated=repeated_paragraphs[:10],
        flagged=flagged,
        spans=[],
    )


def _analyze_ngram_repetition(
    ngrams: list[str],
    config: RepetitionConfig,
) -> _RepetitionAnalysis:
    """Analyze repetition among n-grams."""
    if not ngrams:
        return _RepetitionAnalysis(ratio=0.0, repeated=[], flagged=False)

    counter = Counter(ngrams)
    total = len(ngrams)
    repeated_count = sum(1 for ngram, count in counter.items() if count >= config.ngram_min_count)

    ratio = repeated_count / total if total > 0 else 0.0
    flagged = ratio >= config.ngram_threshold

    # Top repeated n-grams
    top_repeated = sorted(
        [(ngram, count, count / total) for ngram, count in counter.items() if count >= config.ngram_min_count],
        key=lambda x: x[1],
        reverse=True,
    )[:10]

    return _RepetitionAnalysis(
        ratio=ratio,
        repeated=top_repeated,
        flagged=flagged,
        spans=[],
    )


def _analyze_character_repetition(
    text: str,
    config: RepetitionConfig,
) -> _RepetitionAnalysis:
    """Analyze character-level repetition (consecutive identical characters)."""
    if not text:
        return _RepetitionAnalysis(ratio=0.0, repeated=[], flagged=False)

    spans: list[tuple[int, int, str]] = []
    total_repeated = 0
    total_chars = 0

    i = 0
    while i < len(text):
        start = i
        char = text[i]
        while i + 1 < len(text) and text[i + 1] == char:
            i += 1
        end = i + 1
        length = end - start

        if length >= 3:  # At least 3 consecutive identical
            spans.append((start, end, char))
            total_repeated += length

        total_chars += length
        i += 1

    ratio = total_repeated / max(1, total_chars)
    flagged = ratio >= config.character_threshold

    return _RepetitionAnalysis(
        ratio=ratio,
        repeated=[],
        flagged=flagged,
        spans=spans,
    )


def _analyze_token_repetition(
    tokens: list[str],
    config: RepetitionConfig,
) -> _RepetitionAnalysis:
    """Analyze repetition among tokens (words)."""
    if not tokens:
        return _RepetitionAnalysis(ratio=0.0, repeated=[], flagged=False)

    # Count token frequencies
    counter = Counter(tokens)
    total = len(tokens)
    repeated_count = sum(1 for count in counter.values() if count > 1)

    ratio = repeated_count / total if total > 0 else 0.0
    flagged = ratio >= config.token_threshold

    # Top repeated tokens
    top_repeated = sorted(
        [(token, count, count / total) for token, count in counter.items() if count > 1],
        key=lambda x: x[1],
        reverse=True,
    )[:10]

    return _RepetitionAnalysis(
        ratio=ratio,
        repeated=top_repeated,
        flagged=flagged,
        spans=[],
    )


# ------------------------------------------------------------------
# Text processing helpers
# ------------------------------------------------------------------


def _extract_sentences(text: str) -> list[str]:
    """Extract sentences from text."""
    if not text:
        return []

    # Simple sentence splitting: split on .!? followed by space or end
    # Keep the delimiters for context
    sentences = re.split(r'(?<=[.!?])\s+', text)
    # Filter empty ones
    sentences = [s.strip() for s in sentences if s.strip()]
    return sentences


def _extract_paragraphs(text: str) -> list[str]:
    """Extract paragraphs from text (split on double newlines)."""
    if not text:
        return []

    paragraphs = re.split(r'\n\s*\n', text)
    paragraphs = [p.strip() for p in paragraphs if p.strip()]
    return paragraphs


def _extract_ngrams(text: str, n: int = 3) -> list[str]:
    """Extract n-grams (character n-grams) from text."""
    if not text or len(text) < n:
        return []

    # Remove whitespace for n-gram analysis
    text_clean = re.sub(r'\s+', '', text)
    if len(text_clean) < n:
        return []

    ngrams = [text_clean[i:i+n] for i in range(len(text_clean) - n + 1)]
    return ngrams


def _extract_tokens(text: str) -> list[str]:
    """Extract tokens (words) from text for repetition analysis."""
    if not text:
        return []

    # Extract words (alphanumeric sequences)
    tokens = re.findall(r'[a-zA-Z0-9]+', text.lower())
    return tokens


def _normalize_for_comparison(text: str) -> str:
    """Normalize text for repetition comparison (lowercase, strip, collapse spaces)."""
    if not text:
        return ""
    normalized = text.lower()
    normalized = re.sub(r'\s+', ' ', normalized)
    normalized = normalized.strip()
    # Remove leading/trailing punctuation
    normalized = re.sub(r'^[^\w]+|[^\w]+$', '', normalized)
    return normalized


class RepetitionDetector:
    """A reusable repetition detector for batch processing."""

    def __init__(self, config: RepetitionConfig | None = None) -> None:
        self.config = config or RepetitionConfig()
        self._cache: dict[str, RepetitionResult] = {}

    def analyze(self, text: str) -> RepetitionResult:
        """Analyze repetition in *text*, using cache if available."""
        if not isinstance(text, str):
            text = ""

        # Use a hash-based cache key
        text_hash = hash(text)
        if text_hash in self._cache:
            return self._cache[text_hash]

        result = repetition_report(text, self.config)
        self._cache[text_hash] = result
        return result

    def is_repetitive(self, text: str, threshold: float | None = None) -> bool:
        """Return True if *text* has significant repetition."""
        if threshold is None:
            threshold = self.config.sentence_threshold

        # Quick check: sentence repetition is most indicative
        return sentence_repetition_ratio(text) >= threshold

    def clear_cache(self) -> None:
        """Clear the analysis cache."""
        self._cache.clear()
