"""Spam and boilerplate detection for document quality assessment.

Uses explainable rule-based detection for:
- Advertisements
- SEO keyword stuffing
- Repeated links
- Website navigation
- Cookie notices
- Repeated headers/footers
- Automated spam patterns

All detections are explainable and individually available.
"""
from __future__ import annotations

import re
from collections import Counter
from typing import Any
from typing import NamedTuple


# ------------------------------------------------------------------
# Result types
# ------------------------------------------------------------------


class SpamResult(NamedTuple):
    """Complete spam/boilerplate detection result."""

    is_spam: bool
    is_boilerplate: bool
    spam_score: float  # 0.0 to 1.0 (higher = more likely spam)
    spam_type: str | None  # Type of spam detected
    spam_indicators: list[str]  # Matched spam patterns
    boilerplate_indicators: list[str]  # Matched boilerplate patterns
    link_density: float  # Ratio of link-like content
    keyword_stuffing_score: float  # SEO keyword stuffing indicator
    flags: list[str]
    explanation: str


class SpamConfig(NamedTuple):
    """Configuration for spam detection."""

    # Spam detection thresholds
    spam_score_threshold: float = 0.5  # Above this: flagged as spam
    boilerplate_score_threshold: float = 0.6

    # Link density
    max_link_density: float = 0.3  # > 30% links is suspicious

    # Keyword stuffing
    keyword_stuffing_threshold: float = 0.15  # > 15% keyword repetition

    # URL patterns
    url_pattern: str = r'https?://[^\s<>"{}|\\^`\[\]]+'
    domain_pattern: str = r'https?://([a-zA-Z0-9.-]+)'

    # Spam keywords (common in ads, SEO spam, etc.)
    spam_keywords: tuple[str, ...] = (
        "click here", "buy now", "order now", "free", "limited time",
        "act now", "don't miss", "exclusive", "special offer", "discount",
        "save big", "best price", "cheap", "deal", "promo", "coupon",
        "subscribe", "sign up", "register", "join now", "get started",
        "learn more", "shop now", "add to cart", "checkout", "purchase",
        "win", "prize", "contest", "giveaway", "lucky", "winner",
        "earn money", "make money", "cash", "bonuses", "reward",
        "guaranteed", "risk-free", "no credit card", "instant",
        "sexy", "hot", "amazing", "incredible", "unbelievable", "shocking",
        "you won", "congratulations", "claim", "verify", "confirm",
        "update", "security", "alert", "suspended", "locked", "blocked",
        "virginia", "orange county", "los angeles", "new york", "san diego",
        # Common spam patterns
        "casino", "gambling", "poker", "betting", "sportsbook",
        "pharmacy", "medication", "prescription", "viagra", "cialis",
        "weight loss", "diet pill", "fat burner", "detox",
        "crypto", "bitcoin", "investment", "trading", "forex",
    )

    # Boilerplate patterns (common website elements)
    boilerplate_patterns: tuple[str, ...] = (
        r'<meta\s+name="viewport"',
        r'<!DOCTYPE\s+html',
        r'</html>\s*$',
        r'<header',
        r'<footer',
        r'<nav',
        r'<div\s+class="[a-z-]*nav',
        r'<div\s+class="[a-z-]*footer',
        r'<div\s+class="[a-z-]*header',
        r'<div\s+class="[a-z-]*sidebar',
        r'<div\s+class="[a-z-]*menu',
        r'<div\s+class="[a-z-]*widget',
        r'<div\s+class="[a-z-]*advert',
        r'<div\s+class="[a-z-]*banner',
        r'<div\s+class="[a-z-]*popup',
        r'<div\s+class="[a-z-]*modal',
        r'cookie\s+notice',
        r'cookie\s+consent',
        r'privacy\s+policy',
        r'terms\s+of\s+service',
        r'terms\s+and\s+conditions',
        r'all\s+rights\s+reserved',
        r'copyright\s+\d{4}',
        r'powered\s+by',
        r'site\s+map',
        r'contact\s+us',
        r'about\s+us',
        r'help\s+center',
        r'faq\b',
        r'loading\s*\.\.\.',
        r'please\s+wait',
        r'error\s+\d{3,4}',
        r'404\s+not\s+found',
        r'server\s+error',
        r'coming\s+soon',
        r'under\s+construction',
        r'href="//',
        r'href=\'//',
        r'<a\s+href="https?://',
        r'Click here',
        r'click below',
    )

    # SEO stuffing patterns
    seo_patterns: tuple[str, ...] = (
        r'\bkeyword\s+:\s*\S+',  # keyword: xxx
        r'\bmeta\s+keywords',  # meta keywords tag
        r'\bseo\s+services\b',
        r'\bsearch\s+engine\s+optimization\b',
        r'\bbacklink\b',
        r'\b SERP\b',
        r'\bbuy\s+backlinks\b',
        r'\blink\s+building\b',
        r'\barticle\s+submission\b',
        r'\bweb\s+directory\b',
        r'\bdirectory\s+submission\b',
        r'\bpress\s+release\s+distribution\b',
    )

    # Repeated link patterns
    repeated_link_threshold: int = 3  # Same domain repeated this many times

    # Navigation patterns (menu items)
    navigation_patterns: tuple[str, ...] = (
        r'\bhome\b',
        r'\babout\b',
        r'\bcontact\b',
        r'\bservices\b',
        r'\bproducts\b',
        r'\bcatalog\b',
        r'\bportfolio\b',
        r'\bblog\b',
        r'\bnews\b',
        r'\bevents\b',
        r'\bcareers\b',
        r'\blogin\b',
        r'\bsign\s*in\b',
        r'\bsign\s*up\b',
        r'\bregister\b',
        r'\bmy\s+account\b',
        r'\bcart\b',
        r'\bcheckout\b',
        r'\bsearch\b',
        r'\bsitemap\b',
        r'\bprivacy\b',
        r'\bterms\b',
        r'\bhelp\b',
        r'\bfaq\b',
        r'\bcustomer\s+service\b',
        r'\bsupport\b',
        r'\bfeedback\b',
        r'\btestimonials\b',
        r'\breviews\b',
        r'\bratings\b',
    )

    # Advertisement indicators
    ad_patterns: tuple[str, ...] = (
        r'\b(advertisement|ad|sponsored|sponsor)\b',
        r'\bbanner\s+ad\b',
        r'\bpop[- ]?up\s+ad\b',
        r'\bpromo\s+code\b',
        r'\bdiscount\s+code\b',
        r'\bcoupon\s+code\b',
        r'\bsale\s+ends\b',
        r'\bact\s+now\b',
        r'\blimited\s+offer\b',
        r'\bonly\s+\d+\s*left\b',
        r'\bdon\'?t\s+miss\s+out\b',
        r'\btime\s+sensitive\b',
        r'\bexclusive\s+deal\b',
        r'\bbest\s+offer\b',
        r'\blowest\s+price\b',
        r'\bguaranteed\b',
    )

    # Empty or placeholder content
    empty_content_patterns: tuple[str, ...] = (
        r'\bno\s+content\b',
        r'\blorem\s+ipsum\b',
        r'\bplaceholder\b',
        r'\bsample\s+text\b',
        r'\btest\s+content\b',
        r'\btemp\s+content\b',
        r'\bdummy\s+text\b',
        r'\bexample\s+content\b',
    )

    # Automated/spam-bot patterns
    bot_patterns: tuple[str, ...] = (
        r'\bsubscribe\s+to\s+our\b',
        r'\bfollow\s+us\b',
        r'\blike\s+us\b',
        r'\bshare\s+this\b',
        r'\bposted\s+by\b',
        r'\bcategory:\s*',
        r'\btag:\s*',
        r'\bauthor:\s*',
        r'\bupdated:\s*',
        r'\bpublished:\s*',
        r'\bread\s+more\b',
        r'\bcontinue\s+reading\b',
        r'\bview\s+all\b',
        r'\bsee\s+more\b',
        r'\bclick\s+to\s+expand\b',
        r'\bclick\s+to\s+collapse\b',
    )


# ------------------------------------------------------------------
# Public API
# ------------------------------------------------------------------


def spam_report(text: str, config: SpamConfig | None = None) -> SpamResult:
    """Run spam/boilerplate detection on *text*, returning a SpamResult."""
    if config is None:
        config = SpamConfig()

    if not isinstance(text, str):
        text = ""

    text_stripped = text.strip()
    if not text_stripped:
        return SpamResult(
            is_spam=False,
            is_boilerplate=False,
            spam_score=0.0,
            spam_type=None,
            spam_indicators=[],
            boilerplate_indicators=[],
            link_density=0.0,
            keyword_stuffing_score=0.0,
            flags=["empty_text"],
            explanation="Text is empty",
        )

    text_lower = text_stripped.lower()
    total_len = len(text_stripped)

    # ----------------------------------------------------------
    # 1. Spam keyword detection
    # ----------------------------------------------------------
    spam_keywords_matched: list[str] = []
    for keyword in config.spam_keywords:
        if keyword in text_lower:
            spam_keywords_matched.append(keyword)

    spam_keyword_count = len(spam_keywords_matched)
    spam_keyword_ratio = spam_keyword_count / max(1, len(config.spam_keywords))

    # ----------------------------------------------------------
    # 2. Link density
    # ----------------------------------------------------------
    urls = re.findall(config.url_pattern, text_stripped, re.IGNORECASE)
    link_chars = sum(len(url) for url in urls)
    link_density = link_chars / total_len if total_len > 0 else 0.0

    # Extract domains for repeated link detection
    domains = re.findall(config.domain_pattern, text_stripped, re.IGNORECASE)
    domain_counts = Counter(domains)
    repeated_domains = {d: c for d, c in domain_counts.items() if c >= config.repeated_link_threshold}

    # ----------------------------------------------------------
    # 3. Boilerplate detection
    # ----------------------------------------------------------
    boilerplate_matched: list[str] = []
    for pattern in config.boilerplate_patterns:
        if re.search(pattern, text_lower, re.IGNORECASE):
            boilerplate_matched.append(pattern)

    boilerplate_ratio = len(boilerplate_matched) / len(config.boilerplate_patterns)

    # ----------------------------------------------------------
    # 4. SEO keyword stuffing
    # ----------------------------------------------------------
    seo_matched: list[str] = []
    for pattern in config.seo_patterns:
        if re.search(pattern, text_lower, re.IGNORECASE):
            seo_matched.append(pattern)

    seo_ratio = len(seo_matched) / len(config.seo_patterns)

    # Keyword stuffing: repeated keywords in content
    words = text_lower.split()
    if words:
        word_counts = Counter(words)
        # Check for high-frequency single words (potential stuffing)
        max_word_freq = max(word_counts.values())
        keyword_stuffing_score = max_word_freq / len(words)
    else:
        keyword_stuffing_score = 0.0

    if keyword_stuffing_score > config.keyword_stuffing_threshold:
        keyword_stuffing_score = min(keyword_stuffing_score, 1.0)
    else:
        keyword_stuffing_score = 0.0

    # ----------------------------------------------------------
    # 5. Navigation content detection
    # ----------------------------------------------------------
    nav_matched: list[str] = []
    for pattern in config.navigation_patterns:
        if re.search(r'\b' + pattern + r'\b', text_lower, re.IGNORECASE):
            nav_matched.append(pattern)

    nav_ratio = len(nav_matched) / len(config.navigation_patterns)

    # ----------------------------------------------------------
    # 6. Advertisement detection
    # ----------------------------------------------------------
    ad_matched: list[str] = []
    for pattern in config.ad_patterns:
        if re.search(pattern, text_lower, re.IGNORECASE):
            ad_matched.append(pattern)

    ad_ratio = len(ad_matched) / len(config.ad_patterns)

    # ----------------------------------------------------------
    # 7. Empty/placeholder content
    # ----------------------------------------------------------
    empty_matched: list[str] = []
    for pattern in config.empty_content_patterns:
        if re.search(pattern, text_lower, re.IGNORECASE):
            empty_matched.append(pattern)

    # ----------------------------------------------------------
    # 8. Bot/spam automation patterns
    # ----------------------------------------------------------
    bot_matched: list[str] = []
    for pattern in config.bot_patterns:
        if re.search(pattern, text_lower, re.IGNORECASE):
            bot_matched.append(pattern)

    # ----------------------------------------------------------
    # Compute overall spam score
    # ----------------------------------------------------------
    spam_indicators = spam_keywords_matched + ad_matched + bot_matched

    # Spam score components
    keyword_score = min(spam_keyword_ratio * 5, 1.0) if spam_keywords_matched else 0.0
    link_score = min(link_density * 3, 1.0) if link_density > config.max_link_density else 0.0
    seo_score = min(seo_ratio * 4, 1.0) if seo_matched else 0.0
    ad_score = min(ad_ratio * 3, 1.0) if ad_matched else 0.0
    nav_score = min(nav_ratio * 2, 1.0) if nav_ratio > 0.3 else 0.0
    bot_score = min(len(bot_matched) / len(config.bot_patterns) * 3, 1.0) if bot_matched else 0.0
    empty_score = 1.0 if empty_matched else 0.0

    # Weighted spam score
    spam_score = (
        keyword_score * 0.3 +
        link_score * 0.2 +
        seo_score * 0.15 +
        ad_score * 0.2 +
        nav_score * 0.05 +
        bot_score * 0.05 +
        empty_score * 0.05
    )

    # Boilerplate score
    boilerplate_score = (
        boilerplate_ratio * 0.6 +
        nav_score * 0.2 +
        empty_score * 0.2
    )
    boilerplate_score = min(boilerplate_score, 1.0)

    # Determine if spam/boilerplate
    is_spam = spam_score >= config.spam_score_threshold
    is_boilerplate = boilerplate_score >= config.boilerplate_score_threshold

    # Determine spam type
    spam_type = None
    if is_spam or spam_score > 0.3:
        if seo_matched:
            spam_type = "seo_spam"
        elif ad_matched:
            spam_type = "advertisement"
        elif spam_keywords_matched:
            spam_type = "spam_keywords"
        elif bot_matched:
            spam_type = "automated_spam"
        elif empty_matched:
            spam_type = "empty_content"
        elif repeated_domains:
            spam_type = "repeated_links"

    # Build flags
    flags: list[str] = []
    if is_spam:
        flags.append(f"spam_detected: {spam_type or 'general'}")
    if is_boilerplate:
        flags.append("boilerplate_detected")
    if link_density > config.max_link_density:
        flags.append(f"high_link_density: {link_density:.2f}")
    if keyword_stuffing_score > config.keyword_stuffing_threshold:
        flags.append(f"keyword_stuffing: {keyword_stuffing_score:.2f}")
    if spam_keywords_matched:
        flags.append(f"spam_keywords: {len(spam_keywords_matched)} matched")
    if ad_matched:
        flags.append(f"ad_patterns: {len(ad_matched)} matched")
    if seo_matched:
        flags.append(f"seo_patterns: {len(seo_matched)} matched")
    if nav_matched:
        flags.append(f"navigation_content: {len(nav_matched)} matched")
    if bot_matched:
        flags.append(f"bot_patterns: {len(bot_matched)} matched")
    if empty_matched:
        flags.append(f"empty_content_patterns: {len(empty_matched)} matched")
    if repeated_domains:
        flags.append(f"repeated_domains: {len(repeated_domains)} ({', '.join(repeated_domains.keys())})")

    # Explanation
    explanation_parts = []
    if spam_type:
        explanation_parts.append(f"Spam type: {spam_type}")
    if is_spam:
        explanation_parts.append(f"Spam score: {spam_score:.2f} (threshold: {config.spam_score_threshold})")
    if is_boilerplate:
        explanation_parts.append(f"Boilerplate score: {boilerplate_score:.2f} (threshold: {config.boilerplate_score_threshold})")
    if link_density > config.max_link_density:
        explanation_parts.append(f"Link density: {link_density:.2f}")
    if keyword_stuffing_score > config.keyword_stuffing_threshold:
        explanation_parts.append(f"Keyword stuffing score: {keyword_stuffing_score:.2f}")
    if not explanation_parts:
        explanation_parts.append("No spam or boilerplate detected")

    return SpamResult(
        is_spam=is_spam,
        is_boilerplate=is_boilerplate,
        spam_score=spam_score,
        spam_type=spam_type,
        spam_indicators=spam_indicators,
        boilerplate_indicators=boilerplate_matched,
        link_density=link_density,
        keyword_stuffing_score=keyword_stuffing_score,
        flags=flags,
        explanation="\n".join(explanation_parts),
    )


def is_spam_content(text: str) -> bool:
    """Quick check: is *text* likely spam?"""
    if not text:
        return False
    result = spam_report(text)
    return result.is_spam


def is_boilerplate_content(text: str) -> bool:
    """Quick check: is *text* likely boilerplate?"""
    if not text:
        return False
    result = spam_report(text)
    return result.is_boilerplate


def get_spam_score(text: str) -> float:
    """Return spam score for *text* (0.0 to 1.0)."""
    if not text:
        return 0.0
    result = spam_report(text)
    return result.spam_score


class SpamDetector:
    """A reusable spam detector for batch processing."""

    def __init__(self, config: SpamConfig | None = None) -> None:
        self.config = config or SpamConfig()
        self._cache: dict[str, SpamResult] = {}

    def analyze(self, text: str) -> SpamResult:
        """Analyze *text* for spam, using cache if available."""
        if not isinstance(text, str):
            text = ""

        text_hash = hash(text)
        if text_hash in self._cache:
            return self._cache[text_hash]

        result = spam_report(text, self.config)
        self._cache[text_hash] = result
        return result

    def is_spam(self, text: str) -> bool:
        """Return True if *text* is likely spam."""
        return self.analyze(text).is_spam

    def is_boilerplate(self, text: str) -> bool:
        """Return True if *text* is likely boilerplate."""
        return self.analyze(text).is_boilerplate

    def get_score(self, text: str) -> float:
        """Return spam score for *text*."""
        return self.analyze(text).spam_score

    def clear_cache(self) -> None:
        """Clear the analysis cache."""
        self._cache.clear()
