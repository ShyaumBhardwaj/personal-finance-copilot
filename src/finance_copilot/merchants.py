"""Merchant-name normalization.

Bank descriptors are noisy ("SQ *BLUE BOTTLE COFFEE #0423 OAKLAND CA", "NETFLIX.COM 866-579-7172").
A stable normalized key is what makes rules, learned merchant memory, caching, and
recurring-charge detection work, so this runs once at ingestion time.
"""

from __future__ import annotations

import re

_PROCESSOR_PREFIXES = re.compile(
    r"^(?:SQ\s*\*|TST\*\s*|SP\s*\*|PAYPAL\s*\*|PP\*|POS\s+(?:DEBIT\s+)?|DEBIT\s+CARD\s+PURCHASE\s*-?\s*|"
    r"CHECKCARD\s+\d*\s*|PURCHASE\s+AUTHORIZED\s+ON\s+\d{2}/\d{2}\s+|ACH\s+(?:DEBIT|CREDIT)\s+|"
    r"RECURRING\s+PAYMENT\s+|GOOGLE\s*\*|DD\s*\*?|IC\*\s*)",
    re.IGNORECASE,
)
_PHONE = re.compile(r"\+?\d?[\s.-]?\(?\d{3}\)?[\s.-]\d{3}[\s.-]\d{4}")
_STORE_NUMBER = re.compile(r"(?:#|NO\.?\s*|STORE\s*)\d+", re.IGNORECASE)
_LONG_DIGITS = re.compile(r"\b[\dX*]{4,}\b", re.IGNORECASE)
_URL_TLD = re.compile(r"\.(?:COM|NET|ORG|IO|CO)\b", re.IGNORECASE)
_TRAILING_STATE = re.compile(
    r"\s+(?:AL|AK|AZ|AR|CA|CO|CT|DE|FL|GA|HI|ID|IL|IN|IA|KS|KY|LA|ME|MD|MA|MI|MN|MS|MO|MT|NE|NV|"
    r"NH|NJ|NM|NY|NC|ND|OH|OK|OR|PA|RI|SC|SD|TN|TX|UT|VT|VA|WA|WV|WI|WY|DC)$"
)
_NON_WORD = re.compile(r"[^A-Za-z0-9&' ]+")
_SPACES = re.compile(r"\s+")

# Known aliases where the descriptor differs a lot from the brand.
_ALIASES = {
    "AMZN": "Amazon",
    "APPLE BILL": "Apple Services",
    "AMAZON MKTPLACE": "Amazon",
    "AMAZON PRIME": "Amazon Prime",
    "WHOLEFDS": "Whole Foods",
    "WHOLE FOODS MARKET": "Whole Foods",
    "TRADER JOE S": "Trader Joe's",
    "UBER EATS": "Uber Eats",
    "UBER TRIP": "Uber",
    "LYFT RIDE": "Lyft",
}


def normalize_merchant(raw_name: str, merchant_name: str | None = None) -> str:
    """Return a stable, human-readable merchant key.

    Prefers the provider's cleaned ``merchant_name`` when present, otherwise cleans the raw descriptor.
    """
    source = merchant_name or raw_name or ""
    text = source.strip()
    # Processor prefixes can stack ("POS DEBIT SQ *FOO"), so strip repeatedly.
    for _ in range(3):
        stripped = _PROCESSOR_PREFIXES.sub("", text).strip()
        if stripped == text:
            break
        text = stripped
    text = _PHONE.sub(" ", text)
    text = _URL_TLD.sub(" ", text)
    text = _STORE_NUMBER.sub(" ", text)
    text = _LONG_DIGITS.sub(" ", text)
    text = _NON_WORD.sub(" ", text)
    text = _SPACES.sub(" ", text).strip()
    if not merchant_name:
        upper = text.upper()
        # Drop a trailing two-letter state code (raw descriptors only).
        upper = _TRAILING_STATE.sub("", upper).strip()
        text = upper
    upper = text.upper()
    for alias, canonical in _ALIASES.items():
        if upper.startswith(alias):
            return canonical
    if not text:
        return (source or "Unknown").strip()[:60] or "Unknown"
    if text.isupper() or text.islower():
        text = " ".join(w.upper() if "&" in w else w.capitalize() for w in text.split())
    return text[:120]
