"""Entropy analysis for document quality assessment.

Implements character-level and token-level entropy analysis as a quality
signal. Entropy is used as one indicator among many, not as an independent
rejection rule.

Programming code, tables, mathematical documents, and short texts can
naturally have unusual entropy distributions.
"""
from __future__ import annotations

import math
from collections import Counter
from typing import Any
from typing import NamedTuple


# ------------------------------------------------------------------
# Result types
# ------------------------------------------------------------------


class EntropyResult(NamedTuple):
    """Complete entropy analysis result."""

    character_entropy: float | None  # Shannon entropy of characters (bits/char)
    token_entropy: float | None  # Shannon entropy of tokens (bits/token)
    character_distribution: dict[str, float]  # Char frequencies
    token_distribution: dict[str, float]  # Token frequencies
    vocabulary_size: int  # Unique tokens
    total_tokens: int
    char_count: int
    flags: list[str]
    explanation: str


class EntropyConfig(NamedTuple):
    """Configuration for entropy analysis."""

    # Entropy thresholds (for flagging, not rejection)
    low_character_entropy_threshold: float = 2.0  # < 2.0 bits/char is unusual
    high_character_entropy_threshold: float = 5.5  # > 5.5 bits/char is unusual

    low_token_entropy_threshold: float = 2.0  # < 2.0 bits/token for long texts
    high_token_entropy_threshold: float = 10.0  # > 10.0 bits/token is unusual

    min_token_count_threshold: int = 10  # Minimum tokens for token entropy

    # Short text handling
    short_text_min_length: int = 50
    short_text_high_entropy_threshold: float = 4.5  # Short texts with high entropy are less suspicious

    # Vocabulary analysis
    unique_token_ratio_threshold: float = 0.8  # > 80% unique tokens = high diversity


# ------------------------------------------------------------------
# Public API
# ------------------------------------------------------------------


def entropy_result(text: str, config: EntropyConfig | None = None) -> EntropyResult:
    """Compute entropy metrics for *text*, returning an EntropyResult."""
    if config is None:
        config = EntropyConfig()

    if not isinstance(text, str):
        text = ""

    text_stripped = text.strip()
    if not text_stripped:
        return EntropyResult(
            character_entropy=None,
            token_entropy=None,
            character_distribution={},
            token_distribution={},
            vocabulary_size=0,
            total_tokens=0,
            char_count=0,
            flags=["empty_text"],
            explanation="Text is empty",
        )

    char_count = len(text_stripped)
    flags: list[str] = []

    # ----------------------------------------------------------
    # Character entropy
    # ----------------------------------------------------------
    char_counts = Counter(text_stripped)
    char_total = sum(char_counts.values())

    character_distribution: dict[str, float] = {}
    for char, count in char_counts.most_common(20):  # Top 20 chars
        character_distribution[char] = count / char_total

    # Shannon entropy: -sum(p * log2(p))
    if char_total > 0:
        char_entropy = 0.0
        for count in char_counts.values():
            p = count / char_total
            if p > 0:
                char_entropy -= p * math.log2(p)
    else:
        char_entropy = 0.0

    # Flag unusual character entropy
    if char_entropy < config.low_character_entropy_threshold:
        flags.append(f"low_character_entropy: {char_entropy:.2f}")
    elif char_entropy > config.high_character_entropy_threshold:
        # High entropy could be code, encrypted, or high diversity
        if char_count >= config.short_text_min_length:
            flags.append(f"high_character_entropy: {char_entropy:.2f}")
        else:
            # Short text with high entropy is less suspicious
            pass

    # ----------------------------------------------------------
    # Token entropy
    # ----------------------------------------------------------
    # Extract tokens (words)
    tokens = _extract_tokens(text_stripped)
    token_count = len(tokens)
    unique_tokens = len(set(tokens))

    token_distribution: dict[str, float] = {}
    if tokens:
        token_counts = Counter(tokens)
        for token, count in token_counts.most_common(20):  # Top 20 tokens
            token_distribution[token] = count / token_count

    # Token entropy
    if token_count > 0:
        token_entropy = 0.0
        for count in Counter(tokens).values():
            p = count / token_count
            if p > 0:
                token_entropy -= p * math.log2(p)
    else:
        token_entropy = 0.0

    # Flag unusual token entropy
    if token_count >= config.min_token_count_threshold:
        if token_entropy < config.low_token_entropy_threshold:
            flags.append(f"low_token_entropy: {token_entropy:.2f}")
        elif token_entropy > config.high_token_entropy_threshold:
            # High token entropy = many unique tokens = possibly code, foreign language, or noise
            flags.append(f"high_token_entropy: {token_entropy:.2f}")

    # Unique token ratio
    unique_ratio = unique_tokens / token_count if token_count > 0 else 0.0
    if unique_ratio > config.unique_token_ratio_threshold and token_count > 20:
        flags.append(f"high_unique_token_ratio: {unique_ratio:.2f}")

    # ----------------------------------------------------------
    # Build explanation
    # ----------------------------------------------------------
    explanation_parts = []
    if flags:
        explanation_parts.append("Entropy analysis:")
        explanation_parts.extend(flags)
    else:
        explanation_parts.append("Entropy within normal range")

    if char_entropy is not None:
        explanation_parts.append(f"Character entropy: {char_entropy:.3f} bits/char")
    if token_entropy is not None:
        explanation_parts.append(f"Token entropy: {token_entropy:.3f} bits/token")
    if token_count > 0:
        explanation_parts.append(f"Vocabulary: {unique_tokens}/{token_count} unique tokens ({unique_ratio:.2%})")

    return EntropyResult(
        character_entropy=char_entropy if char_entropy > 0 else None,
        token_entropy=token_entropy if token_count > 0 else None,
        character_distribution=character_distribution,
        token_distribution=token_distribution,
        vocabulary_size=unique_tokens,
        total_tokens=token_count,
        char_count=char_count,
        flags=flags,
        explanation="\n".join(explanation_parts),
    )


def character_entropy(text: str) -> float | None:
    """Return character-level Shannon entropy for *text*."""
    if not text:
        return None
    result = entropy_result(text)
    return result.character_entropy


def token_entropy(text: str) -> float | None:
    """Return token-level Shannon entropy for *text*."""
    if not text:
        return None
    result = entropy_result(text)
    return result.token_entropy


def is_unusual_entropy(text: str, config: EntropyConfig | None = None) -> bool:
    """Return True if *text* has unusual entropy (low or high)."""
    if not text:
        return False
    result = entropy_result(text, config)
    return len(result.flags) > 0


# ------------------------------------------------------------------
# Internal helpers
# ------------------------------------------------------------------


def _extract_tokens(text: str) -> list[str]:
    """Extract tokens (words) from text for entropy analysis."""
    if not text:
        return []

    # Split on whitespace and punctuation, keep alphanumeric sequences
    import re
    tokens = re.findall(r'[a-zA-Z0-9]+(?:\'[a-zA-Z0-9]+)?', text.lower())
    return tokens


class EntropyAnalyzer:
    """A reusable entropy analyzer for batch processing."""

    def __init__(self, config: EntropyConfig | None = None) -> None:
        self.config = config or EntropyConfig()
        self._cache: dict[str, EntropyResult] = {}

    def analyze(self, text: str) -> EntropyResult:
        """Analyze entropy for *text*, using cache if available."""
        if not isinstance(text, str):
            text = ""

        text_hash = hash(text)
        if text_hash in self._cache:
            return self._cache[text_hash]

        result = entropy_result(text, self.config)
        self._cache[text_hash] = result
        return result

    def get_character_entropy(self, text: str) -> float | None:
        """Return character entropy for *text*."""
        return self.analyze(text).character_entropy

    def get_token_entropy(self, text: str) -> float | None:
        """Return token entropy for *text*."""
        return self.analyze(text).token_entropy

    def has_unusual_entropy(self, text: str) -> bool:
        """Return True if *text* has unusual entropy."""
        return is_unusual_entropy(text, self.config)

    def clear_cache(self) -> None:
        """Clear the analysis cache."""
        self._cache.clear()
