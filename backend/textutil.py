# textutil.py
# Small text helpers shared by the interview, consistency check and scoring.
# It exists so "does this quote really appear in that text?" is answered the same way everywhere.

import re


def normalize(text: str) -> str:
    """Lower-case text and collapse all whitespace, so quotes match despite spacing or case."""
    return re.sub(r"\s+", " ", text or "").strip().lower()


def quote_in(text: str, quote: str, min_chars: int = 6) -> bool:
    """True if `quote` appears word for word in `text` (ignoring case and spacing).

    Quotes shorter than `min_chars` never count, because a tiny quote such as "I" proves nothing.
    """
    needle = normalize(quote)
    return len(needle) >= min_chars and needle in normalize(text)


def clip(text: str, limit: int) -> str:
    """Cut text to at most `limit` characters."""
    return text if len(text) <= limit else text[:limit]
