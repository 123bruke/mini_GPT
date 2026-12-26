"""Document type classification using lightweight, explainable rules.

Supports initial categories: Story, Educational, Scientific, Programming,
Conversation, General web text, News, Reference material, Unknown.

Classification is rule-based and explainable: each category has specific
signals (patterns, keywords, structural features) that contribute to
the classification decision.

Manual classification overrides are supported via document metadata.
"""
from __future__ import annotations

import re
from collections import Counter
from typing import Any
from typing import NamedTuple

# ------------------------------------------------------------------
# Document type categories
# ------------------------------------------------------------------

DOCUMENT_TYPES: tuple[str, ...] = (
    "story",
    "educational",
    "scientific",
    "programming",
    "conversation",
    "general_web",
    "news",
    "reference",
    "unknown",
)

DEFAULT_DOCUMENT_TYPE = "unknown"


# ------------------------------------------------------------------
# Category-specific signals
# ------------------------------------------------------------------

# Story signals: narrative indicators
STORY_SIGNALS = {
    "patterns": [
        r"\b(once upon a time|whenever|meanwhile|as if|as though)\b",
        r"\b(character|protagonist|hero|villain|tale|story|fable|myth|legend)\b",
        r"\b(he said|she said|they said|asked|replied|whispered|shouted)\b",
        r"\b(introduced|arrived|suddenly|unexpectedly|finally|eventually)\b",
    ],
    "keywords": [
        "story", "tale", "narrative", "fable", "myth", "legend", "hero",
        "villain", "character", "protagonist", "adventure", "quest",
    ],
    "structure": "narrative",
}

# Educational signals: teaching/learning indicators
EDUCATIONAL_SIGNALS = {
    "patterns": [
        r"\b(introduction|overview|summary|key points|definition|example)\b",
        r"\b(learning|study|lesson|tutorial|guide|how to|understanding)\b",
        r"\b(exercise|quiz|question|answer|exercise|assignment|homework)\b",
        r"\b(step by step|first|second|third|finally|in conclusion)\b",
    ],
    "keywords": [
        "education", "learning", "study", "lesson", "tutorial", "guide",
        "how to", "explanation", "definition", "example", "exercise",
        "quiz", "question", "answer", "homework", "assignment",
        "teach", "course", "lesson", "lecture", "class",
    ],
    "structure": "expository",
}

# Scientific signals: academic/scientific indicators
SCIENTIFIC_SIGNALS = {
    "patterns": [
        r"\b(methods|results|conclusion|discussion|introduction)\b",
        r"\b(p-value|confidence interval|significant|hypothesis|experiment)\b",
        r"\b(et al|fig\.|figure|table|reference|bibliography|citation)\b",
        r"\b[\(\)\[\]\{\}]",  # Parentheses/brackets (citations, equations)
        r"\b(α|β|γ|δ|π|Σ|Δ|θ|λ|μ|σ)\b",  # Greek letters
    ],
    "keywords": [
        "research", "study", "study", "experiment", "hypothesis",
        "methodology", "results", "conclusion", "discussion",
        "abstract", "introduction", "literature review",
        "p-value", "confidence interval", "significant",
        "theory", "model", "analysis", "data", "sample",
        "figure", "table", "reference", "citation", "bibliography",
        "journal", "paper", "article", "review",
    ],
    "structure": "academic",
}

# Programming signals: code and technical indicators
PROGRAMMING_SIGNALS = {
    "patterns": [
        r"\b(def |function |class |import |from |return |if |else|elif|while|for |print|console\.log)\b",
        r"\b(var |let |const |int |float |double |string |boolean |void |public |private |static )\b",
        r"\b(==|!=|<=|>=|&&|\|\||!|\+\+|--|\+=|-=|\*=|\/=|%=|<<|>>|&|\||\^|~)\b",
        r"\b(\/\/|\/\*|\*\/|\#|```|~~~)\b",  # Comments and code fences
        r"\b([a-zA-Z_][a-zA-Z0-9_]*\s*\(.*\)\s*\{)",  # Function calls
    ],
    "keywords": [
        "code", "programming", "script", "function", "class", "method",
        "variable", "array", "object", "algorithm", "data structure",
        "loop", "iteration", "recursion", "module", "library", "api",
        "debug", "compile", "execute", "runtime", "syntax",
        "python", "javascript", "java", "c++", "c#", "ruby", "go",
        "rust", "php", "swift", "kotlin", "typescript",
    ],
    "structure": "code",
}

# Conversation signals: dialogue indicators
CONVERSATION_SIGNALS = {
    "patterns": [
        r"\b(speaker|participant|user|agent|assistant|client|customer)\b",
        r"\b(hello|hi|hey|greetings|good morning|good afternoon|good evening)\b",
        r"\b(how can|how do|what is|where is|when is|why is|who is)\b",
        r"\b(I|you|we|they|he|she|it|my|your|our|their|his|her)\b",
    ],
    "keywords": [
        "conversation", "dialogue", "chat", "discussion", "talk",
        "speaker", "participant", "user", "agent", "assistant",
        "question", "answer", "response", "reply", "message",
        "hello", "hi", "hey", "greetings",
    ],
    "structure": "dialogue",
}

# News signals: journalistic indicators
NEWS_SIGNALS = {
    "patterns": [
        r"\b(who|what|where|when|why|how|breaking|update|latest|just in)\b",
        r"\b(source|according to|reported|announced|revealed|stated|confirmed)\b",
        r"\b(year|month|day|date|time|hour|minute|second)\b",
        r"\b(city|city|town|village|country|nation|state|county|province)\b",
    ],
    "keywords": [
        "news", "report", "article", "story", "breaking", "update",
        "latest", "just in", "source", "according to", "reported",
        "announced", "revealed", "stated", "confirmed",
        "headline", "lead", "body", "editor", "journalist",
        "press", "media", "broadcast", "coverage",
    ],
    "structure": "journalistic",
}

# Reference material signals: factual/reference indicators
REFERENCE_SIGNALS = {
    "patterns": [
        r"\b(definitions?|glossary|terminology|vocabulary|encyclopedia)\b",
        r"\b(facts|statistics|data|information|notes|details)\b",
        r"\b(reference|manual|guide|handbook|catalog|directory|index)\b",
        r"\b(version|edition|release|update|revision)\b",
    ],
    "keywords": [
        "reference", "manual", "guide", "handbook", "catalog",
        "directory", "index", "glossary", "definitions", "terminology",
        "encyclopedia", "dictionary", "facts", "statistics", "data",
        "information", "notes", "details", "version", "edition",
        "release", "update", "revision", "specification",
    ],
    "structure": "reference",
}

# General web text: fallback for typical web content
GENERAL_WEB_SIGNALS = {
    "patterns": [
        r"\b(about|contact|privacy|policy|terms|conditions|help|support)\b",
        r"\b(page|site|website|blog|article|post)\b",
    ],
    "keywords": [
        "web", "site", "website", "blog", "article", "post",
        "page", "content", "text", "information", "about",
        "contact", "privacy", "policy", "terms", "conditions",
        "help", "support", "faq", "guide",
    ],
    "structure": "web",
}


# ------------------------------------------------------------------
# Classification result
# ------------------------------------------------------------------


class DocumentClassificationResult(NamedTuple):
    """Result of document type classification."""

    document_type: str  # Primary type from DOCUMENT_TYPES
    confidence: float  # 0.0 to 1.0
    signals_matched: list[str]  # Which signals contributed
    reasoning: list[str]  # Human-readable reasoning
    all_scores: dict[str, float]  # Scores for all types
    manual_override: bool  # Whether this was manually overridden


# ------------------------------------------------------------------
# Classification config
# ------------------------------------------------------------------


class DocumentClassifierConfig(NamedTuple):
    """Configuration for document classification."""

    # Thresholds
    minimum_confidence: float = 0.3  # Below this, classify as "unknown"
    boost_threshold: float = 0.5  # Score to consider for boost
    tiebreaker_margin: float = 0.05  # Margin to declare clear winner

    # Word/character counts
    min_words_for_classification: int = 50
    min_chars_for_classification: int = 200

    # Weightings
    pattern_weight: float = 1.0
    keyword_weight: float = 1.0
    structure_weight: float = 0.5

    # Manual override handling
    manual_override_field: str = "document_type"  # Field name for manual override
    trust_manual_override: bool = True  # If True, use manual override always


# Pre-compiled regex patterns for efficiency
COMPILED_PATTERNS: dict[str, list[re.Pattern[str]]] = {
    "story": [re.compile(p, re.IGNORECASE) for p in STORY_SIGNALS["patterns"]],
    "educational": [re.compile(p, re.IGNORECASE) for p in EDUCATIONAL_SIGNALS["patterns"]],
    "scientific": [re.compile(p, re.IGNORECASE) for p in SCIENTIFIC_SIGNALS["patterns"]],
    "programming": [re.compile(p, re.IGNORECASE) for p in PROGRAMMING_SIGNALS["patterns"]],
    "conversation": [re.compile(p, re.IGNORECASE) for p in CONVERSATION_SIGNALS["patterns"]],
    "news": [re.compile(p, re.IGNORECASE) for p in NEWS_SIGNALS["patterns"]],
    "reference": [re.compile(p, re.IGNORECASE) for p in REFERENCE_SIGNALS["patterns"]],
    "general_web": [re.compile(p, re.IGNORECASE) for p in GENERAL_WEB_SIGNALS["patterns"]],
}

# Keyword sets
KEYWORD_SETS: dict[str, frozenset[str]] = {
    "story": frozenset(STORY_SIGNALS["keywords"]),
    "educational": frozenset(EDUCATIONAL_SIGNALS["keywords"]),
    "scientific": frozenset(SCIENTIFIC_SIGNALS["keywords"]),
    "programming": frozenset(PROGRAMMING_SIGNALS["keywords"]),
    "conversation": frozenset(CONVERSATION_SIGNALS["keywords"]),
    "news": frozenset(NEWS_SIGNALS["keywords"]),
    "reference": frozenset(REFERENCE_SIGNALS["keywords"]),
    "general_web": frozenset(GENERAL_WEB_SIGNALS["keywords"]),
}


# ------------------------------------------------------------------
# Classification functions
# ------------------------------------------------------------------


def _extract_words_for_classification(text: str) -> list[str]:
    """Extract lowercase words for classification, filtering noise."""
    if not text:
        return []
    # Simple tokenizer: split on whitespace/punctuation, filter short tokens
    tokens = re.findall(r"[a-zA-Z][a-zA-Z0-9']*", text.lower())
    # Filter out common stop words and short tokens
    stopwords = frozenset({
        "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for",
        "of", "with", "by", "from", "as", "is", "are", "was", "were", "be",
        "have", "has", "had", "do", "does", "did", "will", "would", "could",
        "should", "may", "might", "must", "shall", "can", "need", "dare",
        "ought", "used", "it", "its", "this", "that", "these", "those",
        "i", "you", "he", "she", "we", "they", "me", "him", "her", "us", "them",
        "my", "your", "his", "her", "our", "their", "what", "which", "who",
        "whom", "whose", "where", "when", "why", "how", "all", "each", "every",
        "both", "few", "many", "much", "some", "any", "no", "not", "only",
        "own", "same", "so", "than", "too", "very", "just", "also", "now",
    })
    return [
        t for t in tokens
        if len(t) >= 3 and t not in stopwords
    ]


def _compute_pattern_score(text: str, patterns: list[re.Pattern[str]], weight: float = 1.0) -> float:
    """Compute a pattern-based score (0.0 to 1.0)."""
    if not patterns or not text:
        return 0.0
    matches = sum(1 for pat in patterns if pat.search(text))
    # Normalize: cap at 1.0, scale by number of patterns
    max_patterns = len(patterns)
    if max_patterns == 0:
        return 0.0
    raw_score = matches / max_patterns
    return min(raw_score * weight, 1.0)


def _compute_keyword_score(text: str, keywords: frozenset[str], weight: float = 1.0) -> float:
    """Compute a keyword-based score (0.0 to 1.0)."""
    if not keywords or not text:
        return 0.0
    words = _extract_words_for_classification(text)
    if not words:
        return 0.0
    # Count keyword matches in text
    text_lower = text.lower()
    matches = sum(1 for kw in keywords if kw in text_lower)
    # Normalize by possible matches and text length
    max_possible = len(keywords)
    if max_possible == 0:
        return 0.0
    raw_score = matches / max_possible
    return min(raw_score * weight, 1.0)


def _compute_structure_score(text: str, structure_hint: str, weight: float = 0.5) -> float:
    """Compute a structure-based score (0.0 to 1.0)."""
    if not text or not structure_hint:
        return 0.0
    text_lower = text.lower()

    if structure_hint == "narrative":
        # Story structure: dialogue markers, past tense, character actions
        dialogue_markers = len(re.findall(
            r"\b(said|asked|replied|whispered|shouted|thought|felt)\b",
            text_lower,
        ))
        narrative_markers = len(re.findall(
            r"\b(once upon a time|meanwhile|as if|then|yet|but|however|therefore)\b",
            text_lower,
        ))
        score = (dialogue_markers + narrative_markers) / max(1, len(text) / 100)
        return min(score * weight, 1.0)

    elif structure_hint == "expository":
        # Educational structure: list markers, definitions, examples
        list_markers = len(re.findall(
            r"\b(first|second|third|fourth|fifth|finally|next|then|step)\b",
            text_lower,
        ))
        definition_markers = len(re.findall(
            r"\b(is defined as|means|refers to|is a|is an|is the)\b",
            text_lower,
        ))
        score = (list_markers + definition_markers) / max(1, len(text) / 150)
        return min(score * weight, 1.0)

    elif structure_hint == "academic":
        # Scientific structure: section headers, citations, formal language
        section_headers = len(re.findall(
            r"\b(introduction|methods|results|conclusion|discussion|references)\b",
            text_lower,
        ))
        citation_markers = len(re.findall(
            r"\b(\d{4}|\(.*?\)|et al|i\.e|e\.g|cf\.|viz\.)\b",
            text_lower,
        ))
        score = (section_headers + citation_markers) / max(1, len(text) / 200)
        return min(score * weight, 1.0)

    elif structure_hint == "code":
        # Code structure: function definitions, control structures, syntax
        code_lines = len(re.findall(
            r"^\s*(def |function |class |import |from |return |if |for |while |print|console\.log|//|#|\/\*|\*\/|```)",
            text,
            re.MULTILINE,
        ))
        score = code_lines / max(1, len(text) / 50)
        return min(score * weight, 1.0)

    elif structure_hint == "dialogue":
        # Conversation structure: speaker turns, greetings, questions
        speak_patterns = len(re.findall(
            r"\b(speaker|participant|user|agent|assistant|client|customer)\b",
            text_lower,
        ))
        greeting_patterns = len(re.findall(
            r"\b(hello|hi|hey|greetings|good morning|good afternoon|good evening)\b",
            text_lower,
        ))
        question_patterns = len(re.findall(
            r"\b(how can|how do|what is|where is|when is|why is|who is|is it|are you|can you|will you)\b",
            text_lower,
        ))
        score = (speak_patterns + greeting_patterns + question_patterns) / max(1, len(text) / 80)
        return min(score * weight, 1.0)

    elif structure_hint == "journalistic":
        # News structure: datelines, attribution, factual reporting
        dateline = len(re.findall(
            r"\b(cnn|bbc|reuters|associated press|ap|news|report|article)\b",
            text_lower,
        ))
        attribution = len(re.findall(
            r"\b(source|according to|reported|announced|revealed|stated|confirmed|told|said)\b",
            text_lower,
        ))
        score = (dateline + attribution) / max(1, len(text) / 100)
        return min(score * weight, 1.0)

    elif structure_hint == "reference":
        # Reference structure: definitions, indexes, factual statements
        definition_markers = len(re.findall(
            r"\b(definitions?|glossary|terminology|vocabulary|encyclopedia)\b",
            text_lower,
        ))
        factual_markers = len(re.findall(
            r"\b(facts|statistics|data|information|notes|details|reference|manual)\b",
            text_lower,
        ))
        score = (definition_markers + factual_markers) / max(1, len(text) / 150)
        return min(score * weight, 1.0)

    elif structure_hint == "web":
        # General web text: standard page elements
        page_elements = len(re.findall(
            r"\b(about|contact|privacy|policy|terms|conditions|help|support|faq)\b",
            text_lower,
        ))
        score = page_elements / max(1, len(text) / 200)
        return min(score * weight, 1.0)

    return 0.0


def classify_document(
    text: str,
    title: str | None = None,
    metadata: dict[str, Any] | None = None,
    config: DocumentClassifierConfig | None = None,
) -> DocumentClassificationResult:
    """Classify a document into one of the supported types.

    Returns a DocumentClassificationResult with:
    - document_type: best-guess type from DOCUMENT_TYPES
    - confidence: 0.0 to 1.0
    - signals_matched: which signals contributed
    - reasoning: human-readable reasoning
    - all_scores: scores for all types (for debugging/analysis)
    - manual_override: whether classification was manually overridden
    """
    if config is None:
        config = DocumentClassifierConfig()

    if not isinstance(text, str):
        text = ""

    text_len = len(text)
    words = _extract_words_for_classification(text)
    word_count = len(words)

    # Check for manual override first
    manual_override_value = None
    manual_override = False
    if metadata and config.trust_manual_override:
        manual_override_value = metadata.get(config.manual_override_field)
        if manual_override_value and manual_override_value in DOCUMENT_TYPES:
            manual_override = True

    reasoning: list[str] = []
    signals_matched: list[str] = []
    all_scores: dict[str, float] = {}

    # Check minimum size for classification
    if text_len < config.min_chars_for_classification and word_count < config.min_words_for_classification:
        reasoning.append(
            f"Text too short for classification ({text_len} chars, {word_count} words)"
        )
        return DocumentClassificationResult(
            document_type="unknown",
            confidence=0.0,
            signals_matched=[],
            reasoning=reasoning,
            all_scores={t: 0.0 for t in DOCUMENT_TYPES},
            manual_override=False,
        )

    # Score each type
    type_configs = [
        ("story", STORY_SIGNALS, COMPILED_PATTERNS["story"], KEYWORD_SETS["story"], STORY_SIGNALS["structure"]),
        ("educational", EDUCATIONAL_SIGNALS, COMPILED_PATTERNS["educational"], KEYWORD_SETS["educational"], EDUCATIONAL_SIGNALS["structure"]),
        ("scientific", SCIENTIFIC_SIGNALS, COMPILED_PATTERNS["scientific"], KEYWORD_SETS["scientific"], SCIENTIFIC_SIGNALS["structure"]),
        ("programming", PROGRAMMING_SIGNALS, COMPILED_PATTERNS["programming"], KEYWORD_SETS["programming"], PROGRAMMING_SIGNALS["structure"]),
        ("conversation", CONVERSATION_SIGNALS, COMPILED_PATTERNS["conversation"], KEYWORD_SETS["conversation"], CONVERSATION_SIGNALS["structure"]),
        ("news", NEWS_SIGNALS, COMPILED_PATTERNS["news"], KEYWORD_SETS["news"], NEWS_SIGNALS["structure"]),
        ("reference", REFERENCE_SIGNALS, COMPILED_PATTERNS["reference"], KEYWORD_SETS["reference"], REFERENCE_SIGNALS["structure"]),
        ("general_web", GENERAL_WEB_SIGNALS, COMPILED_PATTERNS["general_web"], KEYWORD_SETS["general_web"], GENERAL_WEB_SIGNALS["structure"]),
    ]

    for type_name, signals, patterns, keywords, structure in type_configs:
        pattern_score = _compute_pattern_score(text, patterns, config.pattern_weight)
        keyword_score = _compute_keyword_score(text, keywords, config.keyword_weight)
        structure_score = _compute_structure_score(text, structure, config.structure_weight)

        # Combined score (weighted average)
        total = (pattern_score * config.pattern_weight +
                 keyword_score * config.keyword_weight +
                 structure_score * config.structure_weight) / (
            config.pattern_weight + config.keyword_weight + config.structure_weight
        )

        all_scores[type_name] = total

        if total >= config.boost_threshold:
            signals_matched.append(type_name)
            reasoning.append(
                f"{type_name}: pattern={pattern_score:.2f}, keyword={keyword_score:.2f}, structure={structure_score:.2f}"
            )

    # Determine final classification
    if manual_override and manual_override_value:
        # Manual override takes precedence
        manual_type = manual_override_value
        manual_confidence = 1.0  # Manual override is certain
        reasoning.insert(0, f"Manual override: {manual_type}")
        return DocumentClassificationResult(
            document_type=manual_type,
            confidence=manual_confidence,
            signals_matched=signals_matched,
            reasoning=reasoning,
            all_scores=all_scores,
            manual_override=True,
        )

    # Find best non-"unknown" type
    best_type = "unknown"
    best_score = 0.0
    for type_name, score in all_scores.items():
        if type_name != "unknown" and score > best_score:
            best_score = score
            best_type = type_name

    # Apply minimum confidence threshold
    if best_score < config.minimum_confidence:
        best_type = "unknown"
        best_score = 0.0
        reasoning.append(
            f"No type exceeded minimum confidence ({config.minimum_confidence})"
        )
    elif len([s for s in all_scores.values() if s >= config.minimum_confidence]) > 1:
        # Multiple types qualify: check if there's a clear winner
        sorted_scores = sorted(
            [(t, s) for t, s in all_scores.items() if t != "unknown" and s >= config.minimum_confidence],
            key=lambda x: x[1],
            reverse=True,
        )
        if len(sorted_scores) >= 2:
            top_score = sorted_scores[0][1]
            second_score = sorted_scores[1][1]
            if top_score - second_score < config.tiebreaker_margin:
                reasoning.append(
                    f"Tie between {sorted_scores[0][0]} ({top_score:.2f}) and "
                    f"{sorted_scores[1][0]} ({second_score:.2f}), no clear winner"
                )
                # Keep the top-scoring type but note the tie

    # Add title-based cues if available
    if title:
        title_lower = title.lower()
        title_signals: list[tuple[str, float]] = []
        for type_name, keywords in KEYWORD_SETS.items():
            title_matches = sum(1 for kw in keywords if kw in title_lower)
            if title_matches > 0:
                title_signals.append((type_name, title_matches / len(keywords)))
        if title_signals:
            top_title_signal = max(title_signals, key=lambda x: x[1])
            if top_title_signal[1] > 0.5:
                reasoning.append(f"Title suggests {top_title_signal[0]} ({top_title_signal[1]:.2f})")

    return DocumentClassificationResult(
        document_type=best_type,
        confidence=best_score,
        signals_matched=signals_matched,
        reasoning=reasoning,
        all_scores=all_scores,
        manual_override=False,
    )


def classify_document_safe(
    document: dict[str, Any],
    text_field: str = "text",
    title_field: str = "title",
    metadata_field: str = "metadata",
    config: DocumentClassifierConfig | None = None,
) -> dict[str, Any]:
    """Classify a document dict, returning classification as a dict."""
    text = document.get(text_field, "")
    if not isinstance(text, str):
        text = str(text) if text else ""

    title = document.get(title_field)
    if not isinstance(title, str):
        title = str(title) if title else None

    metadata = document.get(metadata_field)
    if not isinstance(metadata, dict):
        metadata = metadata if isinstance(metadata, dict) else {}

    result = classify_document(text, title, metadata, config)

    return {
        "document_type": result.document_type,
        "document_type_confidence": result.confidence,
        "document_type_signals": result.signals_matched,
        "document_type_reasoning": result.reasoning,
        "document_type_all_scores": result.all_scores,
        "document_type_manual_override": result.manual_override,
    }


def set_document_type_on_record(
    record: dict[str, Any],
    classification_result: DocumentClassificationResult | dict[str, Any],
    content_field: str = "content",
) -> dict[str, Any]:
    """Set the document_type field on a record based on classification."""
    updated = dict(record)
    content = updated.get(content_field, {})
    if not isinstance(content, dict):
        content = {}

    if isinstance(classification_result, DocumentClassificationResult):
        doc_type = classification_result.document_type
        confidence = classification_result.confidence
        reasoning = classification_result.reasoning
    else:
        doc_type = classification_result.get("document_type", "unknown")
        confidence = classification_result.get("document_type_confidence", 0.0)
        reasoning = classification_result.get("document_type_reasoning", [])

    content["document_type"] = doc_type
    content["document_type_confidence"] = confidence
    content["document_type_reasoning"] = reasoning

    updated[content_field] = content

    # Also store in metadata for provenance
    updated.setdefault("metadata", {})
    updated["metadata"]["document_type_classification"] = {
        "document_type": doc_type,
        "confidence": confidence,
        "reasoning": reasoning,
        "manual_override": classification_result.get("manual_override", False, ) if isinstance(classification_result, dict) else classification_result.manual_override,
    }

    return updated


def classify_with_title_boost(
    text: str,
    title: str | None,
    existing_type: str | None = None,
    config: DocumentClassifierConfig | None = None,
) -> DocumentClassificationResult:
    """Classify with optional title-based boost.

    If *existing_type* is provided (e.g., from metadata), it gets a boost
    but can still be overridden by strong signals.
    """
    if config is None:
        config = DocumentClassifierConfig()

    result = classify_document(text, title, {}, config)

    # If there's an existing type and it scored reasonably, boost it
    if existing_type and existing_type in result.all_scores:
        existing_score = result.all_scores[existing_type]
        if existing_score >= config.minimum_confidence * 0.5:
            # Boost existing type by 20%
            boosted_score = min(existing_score * 1.2, 1.0)
            result.all_scores[existing_type] = boosted_score

            # Re-rank
            sorted_types = sorted(
                [(t, s) for t, s in result.all_scores.items() if t != "unknown"],
                key=lambda x: x[1],
                reverse=True,
            )
            if sorted_types and sorted_types[0][1] >= config.minimum_confidence:
                result = DocumentClassificationResult(
                    document_type=sorted_types[0][0],
                    confidence=sorted_types[0][1],
                    signals_matched=result.signals_matched,
                    reasoning=[f"Title/reuse boost applied"] + result.reasoning,
                    all_scores=result.all_scores,
                    manual_override=False,
                )

    return result
