"""Processing pipeline orchestrating cleaning, language, classification, and quality.

Flow:
    Canonical Document
        |
        v
    Text Normalization
        |
        v
    Language Detection
        |
        v
    Document Classification
        |
        v
    Quality Feature Extraction
        |
        v
    Repetition and Spam Detection
        |
        v
    PII Detection
        |
        v
    Quality Scoring
        |
        v
    Decision Engine
        +---- Accepted
        +---- Review / Quarantine
        +---- Rejected
"""
from __future__ import annotations

import hashlib
import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from typing import NamedTuple

from .cleaner import clean_text, clean_document, cleaning_report
from .language_detector import detect_language, detect_language_safe, LanguageDetectionConfig
from .document_classifier import classify_document, classify_document_safe, DocumentClassifierConfig
from .quality_scorer import QualityScorer, QualityPolicy, quality_score_result
from .repetition_detector import repetition_report, RepetitionConfig
from .spam_detector import spam_report, SpamConfig
from .pii_detector import pii_report, PIIConfig
from .entropy_analyzer import entropy_result, EntropyConfig
from data_engine.schemas.document_schema import Document, Source, Content, Statistics, Processing


# ------------------------------------------------------------------
# Configuration
# ------------------------------------------------------------------


class ProcessingConfig(NamedTuple):
    """Top-level processing configuration."""

    # Cleaning
    cleaning: dict[str, Any] = {}

    # Language detection
    language: LanguageDetectionConfig = LanguageDetectionConfig()

    # Document classification
    classification: DocumentClassifierConfig = DocumentClassifierConfig()

    # Quality scoring
    quality_weights: dict[str, float] = {}
    quality_policy: QualityPolicy = QualityPolicy()

    # Repetition detection
    repetition: RepetitionConfig = RepetitionConfig()

    # Spam detection
    spam: SpamConfig = SpamConfig()

    # PII detection
    pii: PIIConfig = PIIConfig()

    # Entropy analysis
    entropy: EntropyConfig = EntropyConfig()

    # Decision thresholds
    accept_threshold: float = 0.80
    review_threshold: float = 0.60

    # Output paths
    output_dir: str = "data/processed"
    reports_dir: str = "data/reports"

    # Document-type-specific thresholds (optional)
    type_thresholds: dict[str, float] = {}


# ------------------------------------------------------------------
# Decision types
# ------------------------------------------------------------------


class Decision(NamedTuple):
    """Decision for a single document."""

    decision: str  # "accept", "review", "reject"
    score: float
    reasons: list[str]
    flags: list[str]
    pii_policy_action: str | None = None


# ------------------------------------------------------------------
# Processing result
# ------------------------------------------------------------------


class ProcessingResult(NamedTuple):
    """Complete processing result for a document."""

    document_id: str
    original_document: dict[str, Any]
    processed_document: dict[str, Any]
    decision: str  # "accept", "review", "reject"
    quality_score: float
    quality_dimensions: dict[str, float]
    language: str
    language_confidence: float
    language_method: str
    is_multilingual: bool
    document_type: str
    document_type_confidence: float
    pii_found: bool
    pii_count: int
    pii_types: dict[str, int]
    pii_policy_action: str | None
    spam_detected: bool
    spam_score: float
    spam_type: str | None
    repetition_score: float
    flags: list[str]
    rejection_reasons: list[str]
    processing_timestamp: str
    processing_version: str
    content_hash: str


# ------------------------------------------------------------------
# Pipeline
# ------------------------------------------------------------------


class ProcessingPipeline:
    """Orchestrates the full document processing pipeline.

    Steps:
    1. Text normalization (cleaning)
    2. Language detection
    3. Document classification
    4. Quality feature extraction (repetition, spam, PII, entropy)
    5. Quality scoring
    6. Decision
    """

    def __init__(
        self,
        config: ProcessingConfig | None = None,
        quality_scorer: QualityScorer | None = None,
    ) -> None:
        self.config = config or ProcessingConfig()
        self.quality_scorer = quality_scorer or QualityScorer(
            weights=self.config.quality_weights,
            policy=self.config.quality_policy,
        )

        self._start_time: float | None = None
        self._stats: dict[str, Any] = {}

    def process_document(
        self,
        document: Document | dict[str, Any],
        processing_version: str = "1.0.0",
    ) -> ProcessingResult:
        """Process a single document through the full pipeline.

        Args:
            document: The input document (Document object or dict).
            processing_version: Version string for provenance.
        """
        if isinstance(document, Document):
            original = document.as_dict()
            text = document.text
        elif isinstance(document, dict):
            original = dict(document)
            text = str(document.get("text", ""))
        else:
            raise ValueError(f"Unsupported document type: {type(document)}")

        self._start_time = time.time()
        document_id = original.get("document_id") or f"doc-{abs(hash(text)) % 10**12}"

        # ----------------------------------------------------------
        # Step 1: Text normalization
        # ----------------------------------------------------------
        cleaned_text = clean_text(
            text,
            normalize_unicode=True,
            normalize_whitespace=True,
            clean_html_content=False,  # HTML cleaning handled by extractors
        )
        clean_rep = cleaning_report(text, cleaned_text)
        text_for_processing = cleaned_text if cleaned_text.strip() else text

        # Update document with cleaned text
        processed_doc = dict(original)
        processed_doc["text"] = text_for_processing
        processed_doc.setdefault("metadata", {})
        processed_doc["metadata"]["cleaning_applied"] = True
        processed_doc["metadata"]["cleaning_steps"] = [
            "unicode_normalize",
            "whitespace_normalize",
        ]
        processed_doc["metadata"]["cleaning_report"] = {
            "original_length": clean_rep.original_length,
            "cleaned_length": clean_rep.cleaned_length,
            "characters_removed": clean_rep.characters_removed,
            "unicode_normalized": clean_rep.unicode_normalized,
            "control_chars_removed": clean_rep.control_chars_removed,
            "blank_lines_collapsed": clean_rep.blank_lines_collapsed,
        }

        # ----------------------------------------------------------
        # Step 2: Language detection
        # ----------------------------------------------------------
        lang_result = detect_language(
            text_for_processing,
            self.config.language,
        )
        processed_doc["content"]["language"] = lang_result.language
        processed_doc["content"]["language_confidence"] = lang_result.confidence
        processed_doc["content"]["language_detection_method"] = lang_result.method
        processed_doc["content"]["is_multilingual"] = lang_result.is_multilingual
        if lang_result.secondary_languages:
            processed_doc["content"]["secondary_languages"] = lang_result.secondary_languages

        # ----------------------------------------------------------
        # Step 3: Document classification
        # ----------------------------------------------------------
        class_result = classify_document(
            text_for_processing,
            processed_doc.get("content", {}).get("title"),
            processed_doc.get("metadata", {}),
            self.config.classification,
        )
        processed_doc["content"]["document_type"] = class_result.document_type
        processed_doc["content"]["document_type_confidence"] = class_result.confidence
        processed_doc["content"]["document_type_reasoning"] = class_result.reasoning
        processed_doc["metadata"]["document_type_classification"] = {
            "document_type": class_result.document_type,
            "confidence": class_result.confidence,
            "reasoning": class_result.reasoning,
            "manual_override": class_result.manual_override,
        }

        # ----------------------------------------------------------
        # Step 4: Quality feature extraction
        # ----------------------------------------------------------
        # Repetition detection
        rep_result = repetition_report(
            text_for_processing,
            self.config.repetition,
        )

        # Spam detection
        spam_result = spam_report(
            text_for_processing,
            self.config.spam,
        )

        # PII detection
        pii_result = pii_report(
            text_for_processing,
            self.config.pii,
        )

        # Entropy analysis
        entropy_result_obj = entropy_result(
            text_for_processing,
            self.config.entropy,
        )

        # Store results in document metadata
        processed_doc["metadata"]["repetition_analysis"] = {
            "sentence_repetition_ratio": rep_result.sentence_repetition_ratio,
            "paragraph_repetition_ratio": rep_result.paragraph_repetition_ratio,
            "ngram_repetition_ratio": rep_result.ngram_repetition_ratio,
            "character_repetition_ratio": rep_result.character_repetition_ratio,
            "token_repetition_ratio": rep_result.token_repetition_ratio,
            "flags": rep_result.flags,
        }
        processed_doc["metadata"]["spam_analysis"] = {
            "is_spam": spam_result.is_spam,
            "spam_score": spam_result.spam_score,
            "spam_type": spam_result.spam_type,
            "flags": spam_result.flags,
        }
        processed_doc["metadata"]["pii_analysis"] = {
            "pii_found": pii_result.pii_found,
            "pii_count": pii_result.pii_count,
            "pii_types": pii_result.pii_types,
            "pii_policy_action": pii_result.policy_action,
            "flags": pii_result.flags,
        }
        processed_doc["metadata"]["entropy_analysis"] = {
            "character_entropy": entropy_result_obj.character_entropy,
            "token_entropy": entropy_result_obj.token_entropy,
            "vocabulary_size": entropy_result_obj.vocabulary_size,
            "total_tokens": entropy_result_obj.total_tokens,
            "flags": entropy_result_obj.flags,
        }

        # ----------------------------------------------------------
        # Step 5: Quality scoring
        # ----------------------------------------------------------
        quality_result = self.quality_scorer.score_document(
            text=text_for_processing,
            metadata=processed_doc.get("metadata", {}),
            statistics=original.get("statistics", {}),
            language=lang_result.language,
            language_confidence=lang_result.confidence,
            document_type=class_result.document_type,
            config={
                "policy": self.config.quality_policy,
            },
        )

        processed_doc["metadata"]["quality_scoring"] = {
            "overall_score": quality_result.overall_score,
            "dimensions": {
                name: {
                    "score": dim.score,
                    "features": dim.features,
                    "flags": dim.flags,
                    "explanation": dim.explanation,
                }
                for name, dim in quality_result.dimensions.items()
            },
            "flags": quality_result.flags,
            "rejection_reasons": quality_result.rejection_reasons,
            "weights_used": quality_result.weights_used,
            "explanation": quality_result.explanation,
        }

        # ----------------------------------------------------------
        # Step 6: Decision
        # ----------------------------------------------------------
        # Consider PII policy in decision
        final_decision, final_reasons, final_flags = self._make_decision(
            quality_result,
            pii_result,
            spam_result,
            class_result.document_type,
        )

        processed_doc["metadata"]["decision"] = {
            "decision": final_decision,
            "score": quality_result.overall_score,
            "reasons": final_reasons,
            "flags": final_flags,
            "pii_policy_action": pii_result.policy_action,
        }

        # ----------------------------------------------------------
        # Compute content hash
        # ----------------------------------------------------------
        content_hash = _compute_content_hash(text_for_processing)

        # Update processing metadata
        processed_doc["metadata"]["processing"] = {
            "pipeline_version": processing_version,
            "processed_at": datetime.now(timezone.utc).isoformat(),
            "extraction_method": original.get("metadata", {}).get("extraction_method", "processing_pipeline"),
            "content_hash": content_hash,
        }

        # Build ProcessingResult
        result = ProcessingResult(
            document_id=document_id,
            original_document=original,
            processed_document=processed_doc,
            decision=final_decision,
            quality_score=quality_result.overall_score,
            quality_dimensions={
                name: dim.score
                for name, dim in quality_result.dimensions.items()
            },
            language=lang_result.language,
            language_confidence=lang_result.confidence,
            language_method=lang_result.method,
            is_multilingual=lang_result.is_multilingual,
            document_type=class_result.document_type,
            document_type_confidence=class_result.confidence,
            pii_found=pii_result.pii_found,
            pii_count=pii_result.pii_count,
            pii_types=pii_result.pii_types,
            pii_policy_action=pii_result.policy_action,
            spam_detected=spam_result.is_spam,
            spam_score=spam_result.spam_score,
            spam_type=spam_result.spam_type,
            repetition_score=rep_result.sentence_repetition_ratio,
            flags=final_flags,
            rejection_reasons=final_reasons,
            processing_timestamp=datetime.now(timezone.utc).isoformat(),
            processing_version=processing_version,
            content_hash=content_hash,
        )

        # Update stats
        self._stats["processed"] = self._stats.get("processed", 0) + 1
        self._stats[f"decision_{final_decision}"] = self._stats.get(f"decision_{final_decision}", 0) + 1

        return result

    def process_documents(
        self,
        documents: list[Document | dict[str, Any]],
        processing_version: str = "1.0.0",
    ) -> list[ProcessingResult]:
        """Process multiple documents, returns list of results."""
        results: list[ProcessingResult] = []
        for doc in documents:
            try:
                result = self.process_document(doc, processing_version)
                results.append(result)
            except Exception as e:
                logging.error(f"Error processing document: {e}")
                # Create a failed result
                results.append(ProcessingResult(
                    document_id="error",
                    original_document={},
                    processed_document={},
                    decision="reject",
                    quality_score=0.0,
                    quality_dimensions={},
                    language="und",
                    language_confidence=0.0,
                    language_method="error",
                    is_multilingual=False,
                    document_type="unknown",
                    document_type_confidence=0.0,
                    pii_found=False,
                    pii_count=0,
                    pii_types={},
                    pii_policy_action=None,
                    spam_detected=False,
                    spam_score=0.0,
                    spam_type=None,
                    repetition_score=0.0,
                    flags=[f"processing_error: {str(e)}"],
                    rejection_reasons=[f"Processing error: {str(e)}"],
                    processing_timestamp=datetime.now(timezone.utc).isoformat(),
                    processing_version=processing_version,
                    content_hash="",
                ))
        return results

    def _make_decision(
        self,
        quality_result: Any,
        pii_result: Any,
        spam_result: Any,
        document_type: str | None,
    ) -> tuple[str, list[str], list[str]]:
        """Make accept/review/reject decision."""
        reasons: list[str] = []
        flags: list[str] = []

        score = quality_result.overall_score
        decision = "accept"

        # Base decision on quality score
        if score >= self.config.accept_threshold:
            decision = "accept"
        elif score >= self.config.review_threshold:
            decision = "review"
            reasons.append(f"Score {score:.2f} in review range ({self.config.review_threshold:.2f}-{self.config.accept_threshold:.2f})")
        else:
            decision = "reject"
            reasons.append(f"Score {score:.2f} below review threshold ({self.config.review_threshold:.2f})")

        # PII policy override
        if pii_result.policy_action == "reject":
            decision = "reject"
            reasons.append("PII policy requires rejection")
            flags.append("pii_reject")
        elif pii_result.policy_action == "quarantine":
            if decision == "accept":
                decision = "review"
            reasons.append("PII policy requires quarantine")
            flags.append("pii_quarantine")

        # Spam override
        if spam_result.is_spam and spam_result.spam_score > 0.7:
            if decision == "accept":
                decision = "review"
            reasons.append("Spam detection flagged high-confidence spam")
            flags.append("spam_high_confidence")

        # Collect quality flags
        for dim_name, dim in quality_result.dimensions.items():
            for flag in dim.flags:
                if flag not in flags:
                    flags.append(flag)

        # Add PII flags
        if pii_result.pii_found:
            flags.append(f"pii_found: {pii_result.pii_count} items")
        if spam_result.is_spam:
            flags.append(f"spam_detected: {spam_result.spam_type}")
        if pii_result.pii_policy_action:
            flags.append(f"pii_policy: {pii_result.pii_policy_action}")

        # Document-type-specific considerations
        if document_type == "programming":
            # Don't reject programming docs for low readability
            if any("readability" in f for f in flags):
                pass  # Keep the flag but don't let it drive rejection
        elif document_type == "scientific":
            # Scientific docs may have unusual entropy
            pass  # Don't reject for entropy alone

        return decision, reasons, flags

    def get_stats(self) -> dict[str, Any]:
        """Return processing statistics."""
        return dict(self._stats)

    def reset_stats(self) -> None:
        """Reset processing statistics."""
        self._stats = {}


# ------------------------------------------------------------------
# Batch processing with output
# ------------------------------------------------------------------


class BatchProcessor:
    """Process documents in batches, writing accepted/review/rejected outputs."""

    def __init__(
        self,
        pipeline: ProcessingPipeline,
        output_dir: str | None = None,
        reports_dir: str | None = None,
    ) -> None:
        self.pipeline = pipeline
        self.output_dir = Path(output_dir or pipeline.config.output_dir)
        self.reports_dir = Path(reports_dir or pipeline.config.reports_dir)

        # Ensure directories exist
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.reports_dir.mkdir(parents=True, exist_ok=True)

        # Output files
        self.accepted_file = self.output_dir / "accepted_documents.jsonl"
        self.review_file = self.output_dir / "review_documents.jsonl"
        self.rejected_file = self.output_dir / "rejected_documents.jsonl"

        # Stats
        self.stats: dict[str, Any] = {
            "total_processed": 0,
            "accepted": 0,
            "review": 0,
            "rejected": 0,
            "pii_detected": 0,
            "spam_detected": 0,
            "avg_quality_score": 0.0,
            "quality_scores": [],
            "languages": Counter(),
            "document_types": Counter(),
            "rejection_reasons": Counter(),
            "processing_start": None,
            "processing_end": None,
            "processing_duration_seconds": 0,
        }

    def process_batch(
        self,
        documents: list[Document | dict[str, Any]],
        processing_version: str = "1.0.0",
    ) -> list[ProcessingResult]:
        """Process a batch of documents, writing outputs and computing stats."""
        self.stats["processing_start"] = datetime.now(timezone.utc).isoformat()
        start_time = time.time()

        results = self.pipeline.process_documents(documents, processing_version)

        # Write outputs and compute stats
        for result in results:
            self.stats["total_processed"] += 1
            self.stats["quality_scores"].append(result.quality_score)
            self.stats["languages"][result.language] += 1
            self.stats["document_types"][result.document_type] += 1

            if result.pii_found:
                self.stats["pii_detected"] += 1
            if result.spam_detected:
                self.stats["spam_detected"] += 1

            for reason in result.rejection_reasons:
                if reason:
                    self.stats["rejection_reasons"][reason] += 1

            # Write to appropriate file
            output_line = json.dumps(result.processed_document, ensure_ascii=False)

            if result.decision == "accept":
                self._write_line(self.accepted_file, output_line)
                self.stats["accepted"] += 1
            elif result.decision == "review":
                self._write_line(self.review_file, output_line)
                self.stats["review"] += 1
            else:  # reject
                self._write_line(self.rejected_file, output_line)
                self.stats["rejected"] += 1

        # Compute final stats
        end_time = time.time()
        self.stats["processing_end"] = datetime.now(timezone.utc).isoformat()
        self.stats["processing_duration_seconds"] = end_time - start_time

        if self.stats["quality_scores"]:
            self.stats["avg_quality_score"] = sum(self.stats["quality_scores"]) / len(self.stats["quality_scores"])

        return results

    def _write_line(self, file_path: Path, line: str) -> None:
        """Append a line to a JSONL file."""
        with open(file_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    def generate_reports(self) -> dict[str, Any]:
        """Generate processing, quality, and language reports."""
        # Quality report
        quality_report = {
            "total_processed": self.stats["total_processed"],
            "accepted_count": self.stats["accepted"],
            "review_count": self.stats["review"],
            "rejected_count": self.stats["rejected"],
            "average_quality_score": self.stats["avg_quality_score"],
            "quality_score_distribution": self._compute_distribution(self.stats["quality_scores"]),
            "pii_detection_statistics": {
                "documents_with_pii": self.stats["pii_detected"],
                "percentage": self.stats["pii_detected"] / max(1, self.stats["total_processed"]),
            },
            "spam_detection_statistics": {
                "documents_with_spam": self.stats["spam_detected"],
                "percentage": self.stats["spam_detected"] / max(1, self.stats["total_processed"]),
            },
            "processing_duration_seconds": self.stats["processing_duration_seconds"],
            "processing_timestamp": self.stats["processing_end"],
        }

        # Language report
        language_report = {
            "total_documents": self.stats["total_processed"],
            "language_distribution": dict(self.stats["languages"]),
            "language_percentages": {
                lang: count / max(1, self.stats["total_processed"])
                for lang, count in self.stats["languages"].items()
            },
            "most_common_language": self.stats["languages"].most_common(1)[0] if self.stats["languages"] else None,
            "multilingual_documents": sum(
                1 for _ in range(self.stats["total_processed"])
                if _  # Placeholder: would need actual data
                False
            ),
        }

        # Processing report
        processing_report = {
            "total_processed": self.stats["total_processed"],
            "accepted": self.stats["accepted"],
            "review": self.stats["review"],
            "rejected": self.stats["rejected"],
            "average_quality_score": self.stats["avg_quality_score"],
            "quality_score_distribution": quality_report["quality_score_distribution"],
            "language_distribution": language_report["language_distribution"],
            "document_type_distribution": dict(self.stats["document_types"]),
            "most_common_rejection_reasons": self.stats["rejection_reasons"].most_common(10),
            "pii_detection_statistics": quality_report["pii_detection_statistics"],
            "spam_detection_statistics": quality_report["spam_detection_statistics"],
            "processing_duration_seconds": self.stats["processing_duration_seconds"],
            "processing_timestamp": self.stats["processing_end"],
        }

        # Write reports
        self._write_report(self.reports_dir / "quality_report.json", quality_report)
        self._write_report(self.reports_dir / "language_report.json", language_report)
        self._write_report(self.reports_dir / "processing_report.json", processing_report)

        return {
            "quality_report": quality_report,
            "language_report": language_report,
            "processing_report": processing_report,
        }

    def _compute_distribution(self, scores: list[float]) -> dict[str, int]:
        """Compute score distribution buckets."""
        if not scores:
            return {}

        buckets = {
            "0.0-0.2": 0,
            "0.2-0.4": 0,
            "0.4-0.6": 0,
            "0.6-0.8": 0,
            "0.8-1.0": 0,
        }

        for score in scores:
            if score < 0.2:
                buckets["0.0-0.2"] += 1
            elif score < 0.4:
                buckets["0.2-0.4"] += 1
            elif score < 0.6:
                buckets["0.4-0.6"] += 1
            elif score < 0.8:
                buckets["0.6-0.8"] += 1
            else:
                buckets["0.8-1.0"] += 1

        return buckets

    def _write_report(self, file_path: Path, report: dict[str, Any]) -> None:
        """Write a JSON report file."""
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------


def _compute_content_hash(text: str) -> str:
    """Compute SHA-256 hash of text content."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def process_single_document(
    document: Document | dict[str, Any],
    config: ProcessingConfig | None = None,
    processing_version: str = "1.0.0",
) -> ProcessingResult:
    """Convenience function to process a single document."""
    pipeline = ProcessingPipeline(config)
    return pipeline.process_document(document, processing_version)
