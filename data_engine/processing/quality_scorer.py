"""Explainable quality scoring system for documents.

Implements the weighted scoring formula:
    Q = 0.20*L + 0.20*R + 0.20*D + 0.15*C + 0.15*S + 0.10*M

Where:
    L = Length suitability
    R = Readability
    D = Content diversity
    C = Character quality
    S = Structural quality
    M = Metadata and language confidence

Each dimension is normalized between 0 and 1.
Weights and thresholds are configurable.
Missing features are not silently treated as perfect scores.
"""
from __future__ import annotations

import math
from collections import Counter
from typing import Any
from typing import NamedTuple

from .repetition_detector import RepetitionDetector, repetition_report
from .spam_detector import SpamDetector, spam_report
from .pii_detector import PIIDetector, pii_report
from .entropy_analyzer import EntropyAnalyzer, entropy_result


# ------------------------------------------------------------------
# Default scoring weights (must sum to 1.0)
# ------------------------------------------------------------------

DEFAULT_WEIGHTS = {
    "length": 0.20,
    "readability": 0.20,
    "diversity": 0.20,
    "character_quality": 0.15,
    "structural_quality": 0.15,
    "metadata": 0.10,
}


# ------------------------------------------------------------------
# Quality dimension results
# ------------------------------------------------------------------


class QualityDimension(NamedTuple):
    """Result for a single quality dimension."""

    name: str
    score: float  # 0.0 to 1.0
    features: dict[str, float]  # Individual feature scores
    flags: list[str]  # Warning signals
    explanation: str  # Human-readable explanation


class QualityScoreResult(NamedTuple):
    """Complete quality scoring result for a document."""

    overall_score: float  # 0.0 to 1.0
    dimensions: dict[str, QualityDimension]  # Scores for each dimension
    individual_scores: dict[str, float]  # Flat dict of all dimension scores
    flags: list[str]  # All flags across dimensions
    rejection_reasons: list[str]  # Reasons for potential rejection
    weights_used: dict[str, float]  # Weights applied
    explanation: str  # Full explanation string


# ------------------------------------------------------------------
# Quality policy / thresholds
# ------------------------------------------------------------------


class QualityPolicy(NamedTuple):
    """Decision policy for quality scores."""

    # Score thresholds
    accept_threshold: float = 0.80  # Score >= this: accept
    review_threshold: float = 0.60  # Score >= this and < accept: review
    # Below review: reject/quarantine

    # Document-type-specific thresholds (optional)
    type_thresholds: dict[str, float] | None = None  # type -> custom accept threshold

    # Length constraints
    min_word_count: int = 10
    max_word_count: int = 500000
    min_character_count: int = 50
    max_character_count: int = 1000000
    min_paragraph_count: int = 1

    # Missing feature handling
    missing_feature_penalty: float = 0.1  # Penalty when a feature is missing
    missing_feature_on_perfect: bool = False  # If True, missing = 1.0 instead of penalty


# ------------------------------------------------------------------
# Quality scorer
# ------------------------------------------------------------------


class QualityScorer:
    """Computes explainable quality scores for documents."""

    def __init__(
        self,
        weights: dict[str, float] | None = None,
        policy: QualityPolicy | None = None,
    ) -> None:
        self.weights = weights or dict(DEFAULT_WEIGHTS)
        self.policy = policy or QualityPolicy()

        # Verify weights sum to ~1.0
        total = sum(self.weights.values())
        if abs(total - 1.0) > 0.01:
            # Normalize
            self.weights = {k: v / total for k, v in self.weights.items()}

        # Initialize sub-detectors
        self._repetition_detector = RepetitionDetector()
        self._spam_detector = SpamDetector()
        self._pii_detector = PIIDetector()
        self._entropy_analyzer = EntropyAnalyzer()

    def score_document(
        self,
        text: str,
        metadata: dict[str, Any] | None = None,
        statistics: dict[str, Any] | None = None,
        language: str | None = None,
        language_confidence: float | None = None,
        document_type: str | None = None,
        config: dict[str, Any] | None = None,
    ) -> QualityScoreResult:
        """Score a document's quality, returning a complete result.

        Args:
            text: The document text.
            metadata: Document metadata (for PII, type-specific rules).
            statistics: Pre-computed statistics (word_count, char_count, paragraph_count).
            language: Detected language code.
            language_confidence: Confidence of language detection.
            document_type: Classified document type.
            config: Optional override config for this scoring run.
        """
        if not isinstance(text, str):
            text = ""

        cfg = config or {}
        policy = cfg.get("policy", self.policy)

        # ----------------------------------------------------------
        # Length suitability (L)
        # ----------------------------------------------------------
        length_dim = self._score_length(
            text,
            statistics,
            policy,
            document_type,
        )

        # ----------------------------------------------------------
        # Readability (R)
        # ----------------------------------------------------------
        readability_dim = self._score_readability(
            text,
            statistics,
            policy,
        )

        # ----------------------------------------------------------
        # Content diversity (D)
        # ----------------------------------------------------------
        diversity_dim = self._score_diversity(
            text,
            statistics,
            policy,
        )

        # ----------------------------------------------------------
        # Character quality (C)
        # ----------------------------------------------------------
        character_dim = self._score_character_quality(
            text,
            policy,
        )

        # ----------------------------------------------------------
        # Structural quality (S)
        # ----------------------------------------------------------
        structural_dim = self._score_structural_quality(
            text,
            statistics,
            policy,
        )

        # ----------------------------------------------------------
        # Metadata and language (M)
        # ----------------------------------------------------------
        metadata_dim = self._score_metadata(
            language,
            language_confidence,
            document_type,
            policy,
        )

        # ----------------------------------------------------------
        # Combine into weighted score
        # ----------------------------------------------------------
        dimensions = {
            "length": length_dim,
            "readability": readability_dim,
            "diversity": diversity_dim,
            "character_quality": character_dim,
            "structural_quality": structural_dim,
            "metadata": metadata_dim,
        }

        # Weighted average
        weighted_score = 0.0
        total_weight = 0.0
        for dim_name, dim in dimensions.items():
            weight = self.weights.get(dim_name, 0.0)
            weighted_score += dim.score * weight
            total_weight += weight

        if total_weight > 0:
            overall_score = weighted_score / total_weight
        else:
            overall_score = 0.0

        # Clamp to [0, 1]
        overall_score = max(0.0, min(1.0, overall_score))

        # Collect all flags
        all_flags: list[str] = []
        all_reasons: list[str] = []
        for dim in dimensions.values():
            all_flags.extend(dim.flags)
            if dim.explanation:
                all_reasons.append(dim.explanation)

        # Build individual scores dict
        individual_scores = {name: dim.score for name, dim in dimensions.items()}

        # Build full explanation
        explanation_parts = [
            f"Quality score: {overall_score:.3f} (weighted: L={length_dim.score:.2f}, "
            f"R={readability_dim.score:.2f}, D={diversity_dim.score:.2f}, "
            f"C={character_dim.score:.2f}, S={structural_dim.score:.2f}, M={metadata_dim.score:.2f})"
        ]
        if all_reasons:
            explanation_parts.append("Details:")
            explanation_parts.extend(all_reasons)

        # Determine decision
        decision = self._make_decision(overall_score, document_type, policy)

        return QualityScoreResult(
            overall_score=overall_score,
            dimensions=dimensions,
            individual_scores=individual_scores,
            flags=all_flags,
            rejection_reasons=all_reasons,
            weights_used=dict(self.weights),
            explanation="\n".join(explanation_parts),
        )

    def score_document_safe(
        self,
        text: str,
        metadata: dict[str, Any] | None = None,
        statistics: dict[str, Any] | None = None,
        language: str | None = None,
        language_confidence: float | None = None,
        document_type: str | None = None,
    ) -> dict[str, Any]:
        """Score document, returning result as a serializable dict."""
        result = self.score_document(
            text=text,
            metadata=metadata,
            statistics=statistics,
            language=language,
            language_confidence=language_confidence,
            document_type=document_type,
        )
        return {
            "overall_score": result.overall_score,
            "dimensions": {
                name: {
                    "score": dim.score,
                    "features": dim.features,
                    "flags": dim.flags,
                    "explanation": dim.explanation,
                }
                for name, dim in result.dimensions.items()
            },
            "individual_scores": result.individual_scores,
            "flags": result.flags,
            "rejection_reasons": result.rejection_reasons,
            "weights_used": result.weights_used,
            "explanation": result.explanation,
        }

    # ----------------------------------------------------------
    # Dimension scorers
    # ----------------------------------------------------------

    def _score_length(
        self,
        text: str,
        statistics: dict[str, Any] | None,
        policy: QualityPolicy,
        document_type: str | None,
    ) -> QualityDimension:
        """Score length suitability."""
        features: dict[str, float] = {}
        flags: list[str] = []

        word_count = 0
        char_count = 0
        para_count = 0

        if statistics:
            word_count = int(statistics.get("word_count", 0) or 0)
            char_count = int(statistics.get("character_count", 0) or 0)
            para_count = int(statistics.get("paragraph_count", 0) or 0)
        else:
            # Compute from text
            char_count = len(text.strip())
            words = text.split()
            word_count = len(words)
            para_count = len([p for p in text.split("\n\n") if p.strip()])

        # Word count score
        min_words = policy.min_word_count
        max_words = policy.max_word_count
        if word_count < min_words:
            word_score = 0.0
            flags.append(f"too_short: {word_count} words < {min_words}")
        elif word_count > max_words:
            word_score = max(0.0, 1.0 - (word_count - max_words) / max(1, max_words))
            flags.append(f"too_long: {word_count} words > {max_words}")
        else:
            # Within range: partial credit for being in the middle zone
            mid_point = (min_words + max_words) / 2
            if word_count < mid_point:
                word_score = 0.5 + 0.5 * (word_count - min_words) / (mid_point - min_words)
            else:
                word_score = 0.5 + 0.5 * (max_words - word_count) / (max_words - mid_point)
            word_score = min(max(word_score, 0.0), 1.0)

        # Character count score (similar logic)
        min_chars = policy.min_character_count
        max_chars = policy.max_character_count
        if char_count < min_chars:
            char_score = 0.0
            flags.append(f"too_few_chars: {char_count} < {min_chars}")
        elif char_count > max_chars:
            char_score = max(0.0, 1.0 - (char_count - max_chars) / max(1, max_chars))
            flags.append(f"too_many_chars: {char_count} > {max_chars}")
        else:
            mid_point = (min_chars + max_chars) / 2
            if char_count < mid_point:
                char_score = 0.5 + 0.5 * (char_count - min_chars) / (mid_point - min_chars)
            else:
                char_score = 0.5 + 0.5 * (max_chars - char_count) / (max_chars - mid_point)
            char_score = min(max(char_score, 0.0), 1.0)

        # Paragraph count score
        min_paras = policy.min_paragraph_count
        if para_count < min_paras:
            para_score = 0.0
            flags.append(f"too_few_paragraphs: {para_count} < {min_paras}")
        else:
            # More paragraphs generally good, but cap at reasonable
            para_score = min(1.0, para_count / max(1, min_paras * 2))
            # If extremely many paragraphs, slight penalty
            if para_count > 1000:
                para_score = max(0.0, para_score - 0.1)

        features = {
            "word_count": word_count,
            "character_count": char_count,
            "paragraph_count": para_count,
            "word_score": word_score,
            "character_score": char_score,
            "paragraph_score": para_score,
        }

        # Combined length score: word count is most important
        length_score = (word_score * 0.4 + char_score * 0.3 + para_score * 0.3)

        # Document-type-specific adjustment
        if document_type == "programming":
            # Code can be short but high-quality
            length_score = max(length_score, 0.5) if word_count >= 20 else length_score
        elif document_type == "story":
            # Stories benefit from reasonable length
            if word_count < 50:
                length_score = min(length_score, 0.3)
        elif document_type == "conversation":
            # Conversations can be short
            length_score = max(length_score, 0.4) if word_count >= 10 else length_score

        explanation_parts = []
        if flags:
            explanation_parts.append("; ".join(flags))
        if word_count < policy.min_word_count:
            explanation_parts.append(f"Below minimum word count ({policy.min_word_count})")
        elif word_count > policy.max_word_count:
            explanation_parts.append(f"Above maximum word count ({policy.max_word_count})")

        return QualityDimension(
            name="length",
            score=min(max(length_score, 0.0), 1.0),
            features=features,
            flags=flags,
            explanation="; ".join(explanation_parts) if explanation_parts else "Length suitable",
        )

    def _score_readability(
        self,
        text: str,
        statistics: dict[str, Any] | None,
        policy: QualityPolicy,
    ) -> QualityDimension:
        """Score readability based on word/sentence patterns."""
        features: dict[str, float] = {}
        flags: list[str] = []

        if not text:
            return QualityDimension(
                name="readability",
                score=0.0,
                features={"empty": 1.0},
                flags=["empty_text"],
                explanation="Text is empty",
            )

        text_stripped = text.strip()
        if not text_stripped:
            return QualityDimension(
                name="readability",
                score=0.0,
                features={"empty": 1.0},
                flags=["empty_text_after_strip"],
                explanation="Text is empty after stripping",
            )

        # Word diversity (unique words / total words)
        words = text_stripped.split()
        if words:
            unique_words = set(words)
            word_diversity = len(unique_words) / len(words)
            features["word_diversity"] = word_diversity

            # Penalize low diversity but not for short texts
            if len(words) >= 20 and word_diversity < 0.3:
                flags.append(f"low_word_diversity: {word_diversity:.2f}")
        else:
            word_diversity = 0.0
            features["word_diversity"] = 0.0
            flags.append("no_words")

        # Sentence pattern analysis
        sentences = _split_sentences(text_stripped)
        sentence_count = max(1, len(sentences))

        features["sentence_count"] = sentence_count

        # Average sentence length
        avg_sentence_length = len(words) / sentence_count if sentence_count > 0 else 0
        features["avg_sentence_length"] = avg_sentence_length

        # Penalize extremely long or short sentences
        if avg_sentence_length > 200:
            flags.append(f"long_sentences: avg {avg_sentence_length:.0f} chars")
        elif avg_sentence_length < 3 and sentence_count > 2:
            flags.append(f"short_sentences: avg {avg_sentence_length:.0f} chars")

        # Character-to-whitespace ratio
        non_ws = sum(1 for c in text_stripped if not c.isspace())
        ws = sum(1 for c in text_stripped if c.isspace())
        ws_ratio = ws / max(1, non_ws)
        features["whitespace_ratio"] = ws_ratio

        # Abnormal word patterns (repeated characters within words)
        repeated_char_ratio = _detect_repeated_characters(text_stripped)
        features["repeated_char_ratio"] = repeated_char_ratio
        if repeated_char_ratio > 0.1:
            flags.append(f"repeated_characters: {repeated_char_ratio:.2f}")

        # Readability score from features
        readability_score = 0.5  # Base

        # Word diversity contribution
        readability_score += word_diversity * 0.3

        # Sentence structure contribution
        if 5 <= avg_sentence_length <= 150:
            readability_score += 0.1
        elif avg_sentence_length > 150:
            readability_score -= 0.05
        elif avg_sentence_length < 5 and sentence_count >= 5:
            readability_score -= 0.05

        # Penalize abnormal patterns
        if repeated_char_ratio > 0.1:
            readability_score -= 0.1
        if word_diversity < 0.2 and len(words) >= 30:
            readability_score -= 0.1

        # Clamp
        readability_score = max(0.0, min(1.0, readability_score))

        if not flags:
            flags.append("readable")  # Positive flag

        explanation_parts = []
        if word_diversity < 0.3:
            explanation_parts.append(f"Low word diversity ({word_diversity:.2f})")
        if avg_sentence_length > 200:
            explanation_parts.append(f"Long average sentence ({avg_sentence_length:.0f})")
        if repeated_char_ratio > 0.1:
            explanation_parts.append(f"Character repetition ({repeated_char_ratio:.2f})")

        return QualityDimension(
            name="readability",
            score=readability_score,
            features=features,
            flags=flags,
            explanation="; ".join(explanation_parts) if explanation_parts else "Readability normal",
        )

    def _score_diversity(
        self,
        text: str,
        statistics: dict[str, Any] | None,
        policy: QualityPolicy,
    ) -> QualityDimension:
        """Score content diversity (repetition detection)."""
        features: dict[str, float] = {}
        flags: list[str] = []

        if not text:
            return QualityDimension(
                name="diversity",
                score=0.0,
                features={"empty": 1.0},
                flags=["empty_text"],
                explanation="Text is empty",
            )

        # Run repetition detector
        rep_result = repetition_report(text)

        features.update({
            "sentence_repetition_ratio": rep_result.sentence_repetition_ratio,
            "paragraph_repetition_ratio": rep_result.paragraph_repetition_ratio,
            "ngram_repetition_ratio": rep_result.ngram_repetition_ratio,
            "character_repetition_ratio": rep_result.character_repetition_ratio,
            "token_repetition_ratio": rep_result.token_repetition_ratio,
        })

        # Flag significant repetition
        if rep_result.sentence_repetition_ratio > 0.4:
            flags.append(f"high_sentence_repetition: {rep_result.sentence_repetition_ratio:.2f}")
        if rep_result.paragraph_repetition_ratio > 0.5:
            flags.append(f"high_paragraph_repetition: {rep_result.paragraph_repetition_ratio:.2f}")
        if rep_result.ngram_repetition_ratio > 0.3:
            flags.append(f"high_ngram_repetition: {rep_result.ngram_repetition_ratio:.2f}")
        if rep_result.character_repetition_ratio > 0.2:
            flags.append(f"high_character_repetition: {rep_result.character_repetition_ratio:.2f}")
        if rep_result.token_repetition_ratio > 0.4:
            flags.append(f"high_token_repetition: {rep_result.token_repetition_ratio:.2f}")

        # Diversity score: lower repetition = higher score
        avg_repetition = (
            rep_result.sentence_repetition_ratio * 0.3 +
            rep_result.paragraph_repetition_ratio * 0.25 +
            rep_result.ngram_repetition_ratio * 0.2 +
            rep_result.character_repetition_ratio * 0.15 +
            rep_result.token_repetition_ratio * 0.1
        )

        diversity_score = max(0.0, 1.0 - avg_repetition)

        # Boost for high diversity
        if rep_result.sentence_repetition_ratio < 0.1 and rep_result.paragraph_repetition_ratio < 0.1:
            diversity_score = min(1.0, diversity_score + 0.1)

        explanation_parts = []
        if avg_repetition > 0.3:
            explanation_parts.append(f"High repetition detected ({avg_repetition:.2f})")
        elif avg_repetition < 0.1:
            explanation_parts.append("Low repetition, good diversity")

        return QualityDimension(
            name="diversity",
            score=diversity_score,
            features=features,
            flags=flags,
            explanation="; ".join(explanation_parts) if explanation_parts else "Diversity acceptable",
        )

    def _score_character_quality(
        self,
        text: str,
        policy: QualityPolicy,
    ) -> QualityDimension:
        """Score character-level quality."""
        features: dict[str, float] = {}
        flags: list[str] = []

        if not text:
            return QualityDimension(
                name="character_quality",
                score=0.0,
                features={"empty": 1.0},
                flags=["empty_text"],
                explanation="Text is empty",
            )

        text_stripped = text.strip()
        total_chars = len(text_stripped)

        # Alphanumeric ratio
        alpha_count = sum(1 for c in text_stripped if c.isalpha())
        digit_count = sum(1 for c in text_stripped if c.isdigit())
        alphanumeric_ratio = (alpha_count + digit_count) / max(1, total_chars)
        features["alphanumeric_ratio"] = alphanumeric_ratio

        # Punctuation ratio
        punct_count = sum(1 for c in text_stripped if c in ".,!?;:()[]{}\"'-")
        punct_ratio = punct_count / max(1, total_chars)
        features["punctuation_ratio"] = punct_ratio

        # Special character ratio (non-alphanumeric, non-punctuation, non-whitespace)
        special_count = sum(
            1 for c in text_stripped
            if not c.isalnum() and not c.isspace() and c not in ".,!?;:()[]{}\"'-"
        )
        special_ratio = special_count / max(1, total_chars)
        features["special_character_ratio"] = special_ratio

        # Control character ratio
        control_count = sum(1 for c in text_stripped if ord(c) < 32 and c not in "\n\r\t")
        control_ratio = control_count / max(1, total_chars)
        features["control_character_ratio"] = control_ratio

        if control_ratio > 0.01:
            flags.append(f"control_characters: {control_ratio:.4f}")

        # Broken encoding indicators
        replacement_chars = text_stripped.count("\ufffd")
        features["replacement_characters"] = replacement_chars / max(1, total_chars)
        if replacement_chars > 0:
            flags.append(f"replacement_chars: {replacement_chars}")

        # Surrogates
        surrogates = sum(1 for c in text_stripped if 0xD800 <= ord(c) <= 0xDFFF)
        features["surrogate_characters"] = surrogates / max(1, total_chars)
        if surrogates > 0:
            flags.append(f"surrogate_chars: {surrogates}")

        # Character quality score
        char_score = 0.5  # Base

        # Alphanumeric ratio: higher is generally better
        if alphanumeric_ratio < 0.3:
            char_score -= 0.2
        elif alphanumeric_ratio < 0.5:
            char_score -= 0.1
        elif alphanumeric_ratio > 0.8:
            char_score += 0.1

        # Special character ratio: moderate is fine, extreme is bad
        if special_ratio > 0.3:
            char_score -= 0.15
        elif special_ratio > 0.5:
            char_score -= 0.25

        # Punctuation ratio: very high is suspicious
        if punct_ratio > 0.4:
            char_score -= 0.1

        # Control/replacement/surrogate characters: penalties
        if control_ratio > 0:
            char_score -= min(0.3, control_ratio * 10)
        if replacement_chars > 0:
            char_score -= min(0.2, replacement_chars / total_chars * 5)
        if surrogates > 0:
            char_score -= min(0.15, surrogates / total_chars * 5)

        char_score = max(0.0, min(1.0, char_score))

        if not flags:
            flags.append("character_quality_ok")

        explanation_parts = []
        if control_ratio > 0.001:
            explanation_parts.append(f"Control character ratio: {control_ratio:.4f}")
        if replacement_chars > 0:
            explanation_parts.append(f"Replacement characters: {replacement_chars}")
        if surrogates > 0:
            explanation_parts.append(f"Surrogate characters: {surrogates}")
        if alphanumeric_ratio < 0.3:
            explanation_parts.append(f"Low alphanumeric ratio: {alphanumeric_ratio:.2f}")
        if special_ratio > 0.3:
            explanation_parts.append(f"High special character ratio: {special_ratio:.2f}")

        return QualityDimension(
            name="character_quality",
            score=char_score,
            features=features,
            flags=flags,
            explanation="; ".join(explanation_parts) if explanation_parts else "Character quality acceptable",
        )

    def _score_structural_quality(
        self,
        text: str,
        statistics: dict[str, Any] | None,
        policy: QualityPolicy,
    ) -> QualityDimension:
        """Score structural quality of the document."""
        features: dict[str, float] = {}
        flags: list[str] = []

        if not text:
            return QualityDimension(
                name="structural_quality",
                score=0.0,
                features={"empty": 1.0},
                flags=["empty_text"],
                explanation="Text is empty",
            )

        text_stripped = text.strip()
        if not text_stripped:
            return QualityDimension(
                name="structural_quality",
                score=0.0,
                features={"empty": 1.0},
                flags=["empty_text_after_strip"],
                explanation="Text is empty after stripping",
            )

        # Paragraph organization
        paragraphs = text_stripped.split("\n\n")
        paragraph_count = len(paragraphs)
        non_empty_paragraphs = sum(1 for p in paragraphs if p.strip())
        features["paragraph_count"] = paragraph_count
        features["non_empty_paragraph_count"] = non_empty_paragraphs
        features["paragraph_fill_ratio"] = non_empty_paragraphs / max(1, paragraph_count)

        if paragraph_count > 0 and non_empty_paragraphs == 0:
            flags.append("all_paragraphs_empty")

        # Sentence boundaries
        sentences = _split_sentences(text_stripped)
        features["sentence_count"] = len(sentences)

        # Structure broken indicators
        broken_structure = False

        # Check for excessive blank lines within paragraphs
        lines = text_stripped.split("\n")
        blank_line_sequences = _count_blank_line_sequences(lines)
        features["blank_line_sequence_ratio"] = blank_line_sequences / max(1, len(lines))
        if blank_line_sequences > len(lines) * 0.5:
            flags.append(f"excessive_blank_lines: {blank_line_sequences}/{len(lines)}")
            broken_structure = True

        # Check for inconsistent indentation (code-like documents)
        indented_lines = [l for l in lines if l.startswith(" ") or l.startswith("\t")]
        if indented_lines and not _is_code_document(text_stripped):
            inconsistent_indent = _check_inconsistent_indentation(lines)
            features["inconsistent_indentation"] = inconsistent_indent
            if inconsistent_indent > 0.3:
                flags.append(f"inconsistent_indentation: {inconsistent_indent:.2f}")

        # Very few sentences but long text
        words = text_stripped.split()
        if len(words) > 100 and len(sentences) < 3:
            flags.append("few_sentences_for_length")

        # Structural quality score
        struct_score = 0.5  # Base

        # Paragraph organization contribution
        if paragraph_count == 1 and len(words) > 200:
            # Single paragraph for long text is okay but not ideal
            struct_score -= 0.05
        elif paragraph_count < 1:
            struct_score -= 0.1
        elif paragraph_count >= 2 and non_empty_paragraphs >= 2:
            struct_score += 0.1

        # Sentence boundaries contribution
        if len(sentences) >= 3:
            struct_score += 0.05
        elif len(sentences) == 0:
            struct_score -= 0.1
        elif len(sentences) == 1 and len(words) > 50:
            struct_score -= 0.05

        # Penalize broken structure
        if broken_structure:
            struct_score -= 0.15

        # Penalize excessive blank lines
        if blank_line_sequences / max(1, len(lines)) > 0.3:
            struct_score -= 0.05

        struct_score = max(0.0, min(1.0, struct_score))

        if not flags:
            flags.append("structure_ok")

        explanation_parts = []
        if paragraph_count < 1:
            explanation_parts.append("No paragraphs")
        elif paragraph_count == 1 and len(words) > 200:
            explanation_parts.append("Single paragraph for long text")
        if len(sentences) < 3 and len(words) > 100:
            explanation_parts.append(f"Few sentences ({len(sentences)}) for text length ({len(words)} words)")
        if blank_line_sequences > len(lines) * 0.3:
            explanation_parts.append(f"Excessive blank lines ({blank_line_sequences}/{len(lines)})")

        return QualityDimension(
            name="structural_quality",
            score=struct_score,
            features=features,
            flags=flags,
            explanation="; ".join(explanation_parts) if explanation_parts else "Structure acceptable",
        )

    def _score_metadata(
        self,
        language: str | None,
        language_confidence: float | None,
        document_type: str | None,
        policy: QualityPolicy,
    ) -> QualityDimension:
        """Score metadata and language confidence."""
        features: dict[str, float] = {}
        flags: list[str] = []

        # Language confidence
        lang_conf = language_confidence if language_confidence is not None else 0.0
        features["language_confidence"] = lang_conf

        if language is None or language == "und":
            flags.append("unknown_language")
            lang_score = 0.3  # Unknown language reduces score
        elif lang_conf < 0.3:
            flags.append(f"low_language_confidence: {lang_conf:.2f}")
            lang_score = 0.4
        elif lang_conf < 0.5:
            lang_score = 0.6
        elif lang_conf < 0.7:
            lang_score = 0.8
        else:
            lang_score = 0.9

        # Language validity: check if it's a recognized code
        if language and language not in _VALID_LANGUAGE_CODES:
            flags.append(f"unrecognized_language_code: {language}")

        # Document type presence
        features["document_type_present"] = 1.0 if document_type and document_type != "unknown" else 0.0
        if document_type and document_type != "unknown":
            type_score = 0.8
        else:
            flags.append("no_document_type")
            type_score = 0.3

        # Combined metadata score
        metadata_score = lang_score * 0.6 + type_score * 0.4

        # Adjust for multilingual documents
        if language and language == "multilingual":
            flags.append("multilingual_document")
            metadata_score = max(0.0, metadata_score - 0.1)

        explanation_parts = []
        if lang_conf < 0.3:
            explanation_parts.append(f"Low language confidence ({lang_conf:.2f})")
        if not language or language == "und":
            explanation_parts.append("Unknown language")
        if not document_type:
            explanation_parts.append("No document type")

        return QualityDimension(
            name="metadata",
            score=metadata_score,
            features=features,
            flags=flags,
            explanation="; ".join(explanation_parts) if explanation_parts else "Metadata acceptable",
        )

    def _make_decision(
        self,
        score: float,
        document_type: str | None,
        policy: QualityPolicy,
    ) -> str:
        """Make accept/review/reject decision based on score and policy."""
        # Check document-type-specific threshold
        if policy.type_thresholds and document_type in policy.type_thresholds:
            accept_threshold = policy.type_thresholds[document_type]
        else:
            accept_threshold = policy.accept_threshold

        if score >= accept_threshold:
            return "accept"
        elif score >= policy.review_threshold:
            return "review"
        else:
            return "reject"


# ------------------------------------------------------------------
# Helper functions
# ------------------------------------------------------------------


_VALID_LANGUAGE_CODES = frozenset({
    "en", "es", "fr", "de", "it", "pt", "nl", "pl", "ru", "zh", "ja", "ko",
    "ar", "he", "hi", "bn", "th", "el", "am", "or", "hy", "ka", "cy", "ta",
    "te", "mr", "gu", "kn", "ml", "pa", "sv", "da", "no", "fi", "cs", "hu",
    "ro", "bg", "sr", "hr", "sk", "sl", "et", "lv", "lt", "sq", "mk", "bs",
    "tr", "uk", "be", "kk", "uz", "az", "kk", "tk", "ky", "tg", "mn", "ne",
    "si", "km", "lo", "my", "ka", "bo", "ti", "om", "ti", "so", "sw", "mg",
    "yo", "ha", "ig", "zu", "xh", "af", "st", "tn", "ts", "ss", "nd", "ng",
    "ve", "nr", "tw", "ts", "sn", "tn", "sg", "gn", "ay", "qu", "nv", "oc",
    "co", "gl", "eu", "ca", "is", "mt", "lb", "fur", "lij", "lmo", "nap",
    "pms", "rm", "frc", "pcd", "wa", "gsw", "vec", "lij", "pms", "sc", "co",
})


def _split_sentences(text: str) -> list[str]:
    """Split text into sentences, handling abbreviations and common patterns."""
    if not text:
        return []

    # Simple sentence splitting: split on .!?, but keep abbreviations together
    # This is a basic implementation; more sophisticated methods exist
    sentences = re.split(r'(?<=[.!?])\s+', text)
    # Filter out empty and whitespace-only sentences
    sentences = [s.strip() for s in sentences if s.strip()]
    return sentences


def _count_blank_line_sequences(lines: list[str]) -> int:
    """Count sequences of more than one consecutive blank line."""
    count = 0
    in_blank = False
    consecutive = 0

    for line in lines:
        if not line.strip():
            consecutive += 1
            if consecutive >= 2 and not in_blank:
                count += 1
                in_blank = True
        else:
            consecutive = 0
            in_blank = False

    return count


def _is_code_document(text: str) -> bool:
    """Return True if text appears to be a code document."""
    if not text or len(text) < 50:
        return False

    code_indicators = (
        "def ", "function ", "class ", "import ", "from ", "return ",
        "if ", "for ", "while ", "print(", "console.log", "fn ",
        "pub ", "let ", "const ", "var ", "int ", "float ", "double ",
        "struct ", "enum ", "impl ", "=>", "->", "&&", "||", "<>",
        "/*", "//", "#", "`", "```", "~~~",
    )
    text_lower = text.lower()
    matches = sum(1 for ind in code_indicators if ind in text_lower)

    return matches > len(text) * 0.01  # > 1% code indicators


def _check_inconsistent_indentation(lines: list[str]) -> float:
    """Check for inconsistent indentation in lines."""
    if not lines:
        return 0.0

    indent_levels: list[int] = []
    for line in lines:
        if line.strip() and (line.startswith(" ") or line.startswith("\t")):
            # Count leading whitespace
            indent = len(line) - len(line.lstrip())
            indent_levels.append(indent)

    if len(indent_levels) < 3:
        return 0.0

    # Check if indentation levels are consistent (mostly multiples of 2 or 4)
    from collections import Counter
    counter = Counter(indent_levels)
    most_common = counter.most_common(1)[0][1]
    consistency = most_common / len(indent_levels)

    return 1.0 - consistency  # Higher = more inconsistent


def _detect_repeated_characters(text: str) -> float:
    """Detect high ratio of repeated characters within words."""
    if not text:
        return 0.0

    words = text.split()
    if not words:
        return 0.0

    total_repeated = 0
    total_chars = 0

    for word in words:
        if len(word) < 3:
            continue
        total_chars += len(word)
        # Count consecutive repeated characters
        for i in range(len(word) - 2):
            if word[i] == word[i+1] == word[i+2]:
                total_repeated += 1

    return total_repeated / max(1, total_chars)


# ------------------------------------------------------------------
# Last import for regex
# ------------------------------------------------------------------
import re
