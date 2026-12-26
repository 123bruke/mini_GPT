"""PII (Personally Identifiable Information) detection and handling.

Detects:
- Email addresses
- Telephone numbers
- Physical addresses (basic)
- Personal identifiers
- Credential-like strings

Provides configurable policies: flag, mask, quarantine, reject.

Does not expose actual secrets in logs.
"""
from __future__ import annotations

import re
from typing import Any
from typing import NamedTuple


# ------------------------------------------------------------------
# Result types
# ------------------------------------------------------------------


class PIIResult(NamedTuple):
    """Complete PII detection result."""

    pii_found: bool
    pii_count: int
    pii_types: dict[str, int]  # type -> count
    pii_matches: list[dict[str, Any]]  # Detailed matches (without exposing sensitive data)
    masked_text: str | None  # Text with PII masked (if masking requested)
    policy_action: str | None  # Action based on policy: "flag", "mask", "quarantine", "reject", "none"
    flags: list[str]
    explanation: str


class PIIConfig(NamedTuple):
    """Configuration for PII detection and handling."""

    # Detection
    detect_email: bool = True
    detect_phone: bool = True
    detect_address: bool = True
    detect_identifiers: bool = True
    detect_credentials: bool = True

    # Policies (per type, override with type_policies)
    default_policy: str = "flag"  # "flag", "mask", "quarantine", "reject", "none"
    flag_action: str = "flag"
    mask_action: str = "mask"
    quarantine_action: str = "quarantine"
    reject_action: str = "reject"

    # Type-specific policies (override default)
    type_policies: dict[str, str] = {}  # e.g., {"email": "mask", "phone": "flag"}

    # Masking
    mask_char: str = "X"
    mask_email_local: bool = True  # Mask local part: x***@domain.com
    mask_email_domain: bool = False  # Keep domain visible unless policy says otherwise
    mask_phone_pattern: str = "XXX-XXX-XXXX"
    mask_address_pattern: str = "XXXX XXXXXX XXXXX"

    # Quarantine/reject thresholds
    quarantine_threshold: int = 5  # PII items above this: quarantine
    reject_threshold: int = 10  # PII items above this: reject
    credential_threshold: int = 2  # Credential-like strings above this: reject

    # Patterns
    email_pattern: str = r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}'
    phone_pattern: str = r'(\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}'
    address_pattern: str = r'\d+\s+[a-zA-Z0-9\s]+(?:street|st|avenue|ave|road|rd|boulevard|blvd|drive|dr|lane|ln|way|court|ct|place|pl|circle|ctr)[,\s]*'
    credential_patterns: tuple[str, ...] = (
        r'password\s*[:=]\s*\S+',
        r'passwd\s*[:=]\s*\S+',
        r'pwd\s*[:=]\s*\S+',
        r'secret\s*[:=]\s*\S+',
        r'token\s*[:=]\s*\S+',
        r'api[_-]?key\s*[:=]\s*\S+',
        r'api[_-]?secret\s*[:=]\s*\S+',
        r'auth\s*[:=]\s*\S+',
        r'bearer\s+\S+',
        r'access[_-]?key\s*[:=]\s*\S+',
        r'private[_-]?key\s*[:=]\s*\S+',
        r'client[_-]?secret\s*[:=]\s*\S+',
    )


# ------------------------------------------------------------------
# Public API
# ------------------------------------------------------------------


def pii_report(text: str, config: PIIConfig | None = None) -> PIIResult:
    """Run PII detection on *text*, returning a PIIResult."""
    if config is None:
        config = PIIConfig()

    if not isinstance(text, str):
        text = ""

    text_stripped = text.strip()
    if not text_stripped:
        return PIIResult(
            pii_found=False,
            pii_count=0,
            pii_types={},
            pii_matches=[],
            masked_text=None,
            policy_action=None,
            flags=["empty_text"],
            explanation="Text is empty",
        )

    matches: list[dict[str, Any]] = []
    pii_types: dict[str, int] = {}
    total_pii = 0

    # ----------------------------------------------------------
    # 1. Email detection
    # ----------------------------------------------------------
    if config.detect_email:
        emails = re.findall(config.email_pattern, text_stripped)
        for email in emails:
            matches.append({
                "type": "email",
                "match": _mask_value(email, "email", config),
                "position": text_stripped.find(email),
            })
            pii_types["email"] = pii_types.get("email", 0) + 1
            total_pii += 1

    # ----------------------------------------------------------
    # 2. Phone detection
    # ----------------------------------------------------------
    if config.detect_phone:
        phones = re.findall(config.phone_pattern, text_stripped)
        for phone in phones:
            # Clean up the match
            clean_phone = phone.strip("()")
            matches.append({
                "type": "phone",
                "match": _mask_value(clean_phone, "phone", config),
                "position": text_stripped.find(clean_phone),
            })
            pii_types["phone"] = pii_types.get("phone", 0) + 1
            total_pii += 1

    # ----------------------------------------------------------
    # 3. Address detection (basic)
    # ----------------------------------------------------------
    if config.detect_address:
        addresses = re.findall(config.address_pattern, text_stripped, re.IGNORECASE)
        for addr in addresses:
            matches.append({
                "type": "address",
                "match": _mask_value(addr, "address", config),
                "position": text_stripped.find(addr),
            })
            pii_types["address"] = pii_types.get("address", 0) + 1
            total_pii += 1

    # ----------------------------------------------------------
    # 4. Personal identifier patterns (SSN-like, ID numbers)
    # ----------------------------------------------------------
    if config.detect_identifiers:
        # SSN pattern: XXX-XX-XXXX
        ssn_matches = re.findall(r'\b\d{3}-\d{2}-\d{4}\b', text_stripped)
        for ssn in ssn_matches:
            matches.append({
                "type": "ssn",
                "match": "XXX-XX-XXXX",
                "position": text_stripped.find(ssn),
            })
            pii_types["ssn"] = pii_types.get("ssn", 0) + 1
            total_pii += 1

        # ID number patterns (generic)
        id_matches = re.findall(r'\b(id|identifier|patient|account|member)[_\-]?\s*#?\s*:?\s*\d{5,}\b', text_stripped, re.IGNORECASE)
        for id_match in id_matches:
            matches.append({
                "type": "identifier",
                "match": _mask_value(id_match, "identifier", config),
                "position": text_stripped.find(id_match),
            })
            pii_types["identifier"] = pii_types.get("identifier", 0) + 1
            total_pii += 1

    # ----------------------------------------------------------
    # 5. Credential-like strings
    # ----------------------------------------------------------
    if config.detect_credentials:
        for pattern in config.credential_patterns:
            cred_matches = re.findall(pattern, text_stripped, re.IGNORECASE)
            for match in cred_matches:
                matches.append({
                    "type": "credential",
                    "match": _mask_value(match, "credential", config),
                    "position": text_stripped.find(match),
                })
                pii_types["credential"] = pii_types.get("credential", 0) + 1
                total_pii += 1

    # ----------------------------------------------------------
    # Determine policy action
    # ----------------------------------------------------------
    policy_action = _determine_policy_action(total_pii, pii_types, matches, config)

    # ----------------------------------------------------------
    # Masking (if requested)
    # ----------------------------------------------------------
    masked_text = None
    if config.default_policy == "mask" or any(
        config.type_policies.get(t, config.default_policy) == "mask"
        for t in pii_types.keys()
    ):
        masked_text = _mask_text(text_stripped, matches, config)

    # ----------------------------------------------------------
    # Build flags
    # ----------------------------------------------------------
    flags: list[str] = []
    if total_pii > 0:
        flags.append(f"pii_detected: {total_pii} items")
        for pii_type, count in pii_types.items():
            flags.append(f"pii_type_{pii_type}: {count}")

    if policy_action == "quarantine":
        flags.append("pii_quarantine_threshold_reached")
    elif policy_action == "reject":
        flags.append("pii_reject_threshold_reached")

    if config.detect_credentials and pii_types.get("credential", 0) >= config.credential_threshold:
        flags.append("credential_like_strings_exceed_threshold")

    # Explanation
    explanation_parts = []
    if total_pii > 0:
        explanation_parts.append(f"PII detected: {total_pii} items")
        for pii_type, count in pii_types.items():
            explanation_parts.append(f"  - {pii_type}: {count}")
        explanation_parts.append(f"Policy action: {policy_action}")
    else:
        explanation_parts.append("No PII detected")

    return PIIResult(
        pii_found=total_pii > 0,
        pii_count=total_pii,
        pii_types=pii_types,
        pii_matches=matches,
        masked_text=masked_text,
        policy_action=policy_action,
        flags=flags,
        explanation="\n".join(explanation_parts),
    )


def detect_pii(text: str) -> list[dict[str, Any]]:
    """Quick check: find all PII in *text*, return list of matches."""
    if not text:
        return []
    result = pii_report(text)
    return result.pii_matches


def get_pii_count(text: str) -> int:
    """Return count of PII items in *text*."""
    if not text:
        return 0
    result = pii_report(text)
    return result.pii_count


def mask_pii(text: str, config: PIIConfig | None = None) -> str:
    """Return *text* with PII masked."""
    if not text:
        return ""
    result = pii_report(text, config)
    if result.masked_text:
        return result.masked_text
    return text


def is_pii_sensitive(text: str, threshold: int = 1) -> bool:
    """Return True if *text* contains sensitive PII above threshold."""
    if not text:
        return False
    result = pii_report(text)
    return result.pii_count >= threshold


# ------------------------------------------------------------------
# Internal helpers
# ------------------------------------------------------------------


def _mask_value(value: str, pii_type: str, config: PIIConfig) -> str:
    """Mask a PII value based on type and config."""
    if pii_type == "email":
        if config.mask_email_local:
            parts = value.split("@")
            if len(parts) == 2:
                local, domain = parts
                if len(local) > 1:
                    masked_local = local[0] + config.mask_char * (len(local) - 1)
                else:
                    masked_local = config.mask_char
                if config.mask_email_domain:
                    domain_parts = domain.split(".")
                    masked_domain = ".".join(
                        p if len(p) <= 2 else config.mask_char * len(p)
                        for p in domain_parts
                    )
                    return f"{masked_local}@{masked_domain}"
                return f"{masked_local}@{domain}"
            return f"{config.mask_char}@{value.split('@')[1] if '@' in value else 'domain.com'}"
        return f"{config.mask_char}@{config.mask_char}"

    if pii_type == "phone":
        # Simple masking: show pattern only
        digits = re.sub(r'\D', '', value)
        if len(digits) >= 10:
            return config.mask_phone_pattern
        return f"{config.mask_char} * {len(digits)} digits"

    if pii_type == "address":
        return config.mask_address_pattern

    if pii_type == "ssn":
        return "XXX-XX-XXXX"

    if pii_type == "credential":
        # Mask everything after the label
        colon_pos = value.find(":")
        if colon_pos > 0:
            label = value[:colon_pos + 1]
            return f"{label} {config.mask_char} *"
        return f"{config.mask_char} *"

    if pii_type == "identifier":
        digits = re.sub(r'\D', '', value)
        if digits:
            return f"{value[:3]} {config.mask_char} * {len(digits)} digits"
        return f"{config.mask_char} *"

    # Default: mask with X
    return config.mask_char * len(value)


def _mask_text(text: str, matches: list[dict[str, Any]], config: PIIConfig) -> str:
    """Mask all PII matches in text, working from end to start to preserve positions."""
    if not matches:
        return text

    # Sort by position, descending
    sorted_matches = sorted(matches, key=lambda m: m["position"], reverse=True)

    masked = text
    for match in sorted_matches:
        # Find the actual span in the text (the match may have been shortened)
        start = match.get("position", 0)
        # Find the actual PII text by searching from position
        # Use the masked value to replace
        original_value = match.get("original", "")
        if original_value:
            masked = masked[:start] + _mask_value(original_value, match["type"], config) + masked[start + len(original_value):]
        else:
            # Fallback: find and mask
            idx = masked.find(match["match"])
            if idx >= 0:
                masked = masked[:idx] + _mask_value(match["match"], match["type"], config) + masked[idx + len(match["match"]):]

    return masked


def _determine_policy_action(
    total_pii: int,
    pii_types: dict[str, int],
    matches: list[dict[str, Any]],
    config: PIIConfig,
) -> str:
    """Determine the policy action based on PII count and types."""
    # Check credential threshold first (especially sensitive)
    if config.detect_credentials and pii_types.get("credential", 0) >= config.credential_threshold:
        policy = config.type_policies.get("credential", config.reject_action)
        return policy if policy else config.reject_action

    # High PII count -> quarantine or reject
    if total_pii >= config.reject_threshold:
        return config.reject_action
    elif total_pii >= config.quarantine_threshold:
        return config.quarantine_action

    # Per-type policies
    for pii_type, count in pii_types.items():
        type_policy = config.type_policies.get(pii_type)
        if type_policy:
            if type_policy == "reject":
                return "reject"
            elif type_policy == "quarantine":
                return "quarantine"
            elif type_policy == "mask":
                return "mask"

    # Default policy
    return config.default_policy


class PIIDetector:
    """A reusable PII detector for batch processing."""

    def __init__(self, config: PIIConfig | None = None) -> None:
        self.config = config or PIIConfig()
        self._cache: dict[str, PIIResult] = {}

    def analyze(self, text: str) -> PIIResult:
        """Analyze *text* for PII, using cache if available."""
        if not isinstance(text, str):
            text = ""

        text_hash = hash(text)
        if text_hash in self._cache:
            return self._cache[text_hash]

        result = pii_report(text, self.config)
        self._cache[text_hash] = result
        return result

    def has_pii(self, text: str) -> bool:
        """Return True if *text* contains PII."""
        return self.analyze(text).pii_found

    def get_pii_count(self, text: str) -> int:
        """Return count of PII items in *text*."""
        return self.analyze(text).pii_count

    def mask(self, text: str) -> str:
        """Return *text* with PII masked."""
        return mask_pii(text, self.config)

    def get_policy_action(self, text: str) -> str:
        """Return the policy action for *text*."""
        return self.analyze(text).policy_action

    def clear_cache(self) -> None:
        """Clear the analysis cache."""
        self._cache.clear()
