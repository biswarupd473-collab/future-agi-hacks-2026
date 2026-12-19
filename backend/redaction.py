# redaction.py
# Blind screening: removes name, email, phone, links, age, gender words, college names and photo
# references from candidate text, and keeps the original separately in the database.
# It exists so the scorer only ever sees a copy that cannot reveal who the person is (fairness rule).

import re
import sqlite3
from dataclasses import dataclass, field

from db.database import get_row, update_row

# A capitalised word, used to build the name and college patterns below.
CAP = r"[A-Z][\w&'-]*"

# Order matters: links and emails go first so later patterns do not cut them in half.
PATTERNS: list[tuple[str, str, re.Pattern]] = [
    ("email", "[EMAIL]", re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")),
    ("link", "[LINK]", re.compile(r"(?:https?://|www\.)\S+|\b(?:linkedin|github|instagram|facebook)\.com/\S+", re.I)),
    ("photo", "[PHOTO]", re.compile(
        r"!\[[^\]]*\]\([^)]*\)|\b(?:photo|photograph|headshot|selfie|profile (?:pic|picture))s?\b", re.I)),
    ("phone", "[PHONE]", re.compile(r"(?<![\w/])\+?\d[\d\s().-]{7,}\d(?![\w/])")),
    ("age", "[AGE]", re.compile(
        r"\b(?:age[d]?\s*[:\-]?\s*\d{1,2}|\d{1,2}[\s-]*(?:years?|yrs?)[\s-]*old|"
        r"(?:date of birth|d\.?o\.?b\.?)\s*[:\-]?\s*[\w/ ,.-]{4,20}|born\s+(?:in|on)\s+[\w/ ,.-]{4,20})", re.I)),
    # College goes before gender: names like "Women's College" contain a gender word.
    ("college", "[COLLEGE]", re.compile(
        # A single place name right after a college name ("Sunrise Institute, Bhagalpur") goes too,
        # because the place gives the college away. It must end at a comma, full stop or line end,
        # so "Institute, Diploma in Electronics" keeps its degree.
        rf"\b(?:(?:University|College|Institute|School)\s+of\s+{CAP}(?:\s+(?:and|of|&)?\s*{CAP}){{0,3}}|"
        rf"(?:{CAP}\s+){{1,4}}(?:University|College|Institute(?:\s+of\s+Technology(?:\s+{CAP})?)?|Academy)\b)"
        rf"(?:,\s*[A-Z][a-z]{{2,}}(?=\s*(?:[,.]|\n|\Z)))?|"
        r"\b(?:IIT|NIT|IIM|IIIT|BITS|AIIMS|MIT|ISI)\b(?:[\s-]+[A-Z][a-z]+)?")),
    # Titles are case-sensitive on purpose, so "MS Excel" is not treated as "Ms.".
    ("gender", "[GENDER]", re.compile(
        r"(?-i:\b(?:Mr|Mrs|Ms|Miss|Shri|Smt)\b\.?(?=\s+[A-Z]))|"
        r"\b(?:gender|sex)\s*[:\-]\s*\w+|"
        r"\b(?:male|female|man|woman|men|women|boy|girl|gentleman|lady|husband|wife|"
        r"he|she|him|her|his|hers|himself|herself)\b", re.I)),
    # "My name is X Y" or "Name: X Y".
    ("name", "[NAME]", re.compile(
        rf"(?<=my name is )\s*{CAP}(?:\s+{CAP}){{0,2}}|(?<=name: )\s*{CAP}(?:\s+{CAP}){{0,2}}", re.I)),
]

# A resume usually starts with the person's name alone on the first line.
FIRST_LINE_NAME = re.compile(rf"\A\s*({CAP}(?:\s+{CAP}){{1,3}})\s*(?:\n|\Z)")


@dataclass
class RedactionResult:
    """The redacted text and how many items of each kind were removed (for audit, never the values)."""
    text: str
    counts: dict[str, int] = field(default_factory=dict)


def redact(text: str, known_names: list[str] | None = None,
           known_colleges: list[str] | None = None, first_line_name: bool = True) -> RedactionResult:
    """Remove identifying details from text.

    Input: the original text, and optional exact names or colleges to remove (for example from a form).
    first_line_name=False turns off the "resume starts with the name" rule, for short chat answers.
    Output: RedactionResult with the cleaned text and counts per kind.
    Running it again on its own output changes nothing.
    """
    counts: dict[str, int] = {}

    def apply(kind: str, replacement: str, pattern: re.Pattern, source: str) -> str:
        cleaned, n = pattern.subn(replacement, source)
        if n:
            counts[kind] = counts.get(kind, 0) + n
        return cleaned

    cleaned = text or ""
    # Exact known values first: they are the most certain matches.
    for kind, replacement, values in (("name", "[NAME]", known_names or []),
                                      ("college", "[COLLEGE]", known_colleges or [])):
        for value in sorted((v.strip() for v in values if v and v.strip()), key=len, reverse=True):
            cleaned = apply(kind, replacement, re.compile(re.escape(value), re.I), cleaned)

    first_line = FIRST_LINE_NAME.match(cleaned) if first_line_name else None
    if first_line:
        cleaned = apply("name", "[NAME]", re.compile(re.escape(first_line.group(1))), cleaned)

    for kind, replacement, pattern in PATTERNS:
        cleaned = apply(kind, replacement, pattern, cleaned)
    return RedactionResult(text=cleaned, counts=counts)


def save_candidate_text(conn: sqlite3.Connection, candidate_id: int, original: str,
                        known_names: list[str] | None = None,
                        known_colleges: list[str] | None = None) -> RedactionResult:
    """Store the original text and its redacted copy side by side for one candidate.

    Output: the RedactionResult. Raises ValueError if the candidate does not exist.
    """
    if get_row(conn, "candidates", candidate_id) is None:
        raise ValueError("Candidate not found.")
    result = redact(original, known_names, known_colleges)
    update_row(conn, "candidates", candidate_id,
               {"original_text": original, "redacted_text": result.text})
    return result


def get_scoring_text(conn: sqlite3.Connection, candidate_id: int) -> str:
    """Return the ONLY text the scorer may see: the redacted copy.

    Output: the redacted text ("" if none saved yet). Never falls back to the original.
    Raises ValueError if the candidate does not exist.
    """
    row = get_row(conn, "candidates", candidate_id)
    if row is None:
        raise ValueError("Candidate not found.")
    return row["redacted_text"] or ""
