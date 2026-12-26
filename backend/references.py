# references.py
# Reference answers: for each quality the employer can save one strong and one weak example answer for their job.
# The scorer is shown them as a yardstick for what this employer counts as good or weak.
# It exists so scoring follows the employer's standard, not a generic one. The examples are never evidence about a candidate.
import sqlite3
from backend.qualities import CANDIDATE_QUALITIES
from backend.redaction import redact
from db.database import delete_row, get_row, insert_row, list_rows, update_row

LEVELS = ("strong", "weak")
MAX_ANSWER_CHARS = 1500  # short, because every scorer call for that quality carries it


class ReferenceError(Exception):
    """A reference request that cannot be done. kind: not_found, bad_input."""

    def __init__(self, kind: str, message: str):
        super().__init__(message)
        self.kind = kind


def set_reference(conn: sqlite3.Connection, role_id: int, quality: str, level: str, answer: str) -> dict:
    """Save (or replace) the strong or weak example answer of one quality.
    Input: role id, quality key, level "strong" or "weak", the answer text (anonymous; contact details are removed).
    Output: the saved row. Errors: ReferenceError (not_found: no role; bad_input: quality, level, empty or long text).
    """
    if get_row(conn, "roles", role_id) is None:
        raise ReferenceError("not_found", "Role not found.")
    if quality not in CANDIDATE_QUALITIES:
        raise ReferenceError("bad_input", "Unknown quality.")
    if level not in LEVELS:
        raise ReferenceError("bad_input", "level must be \"strong\" or \"weak\".")
    text = (answer or "").strip()
    if not text:
        raise ReferenceError("bad_input", "The example answer is empty.")
    if len(text) > MAX_ANSWER_CHARS:
        raise ReferenceError("bad_input", f"The example answer is too long (max {MAX_ANSWER_CHARS} characters).")
    cleaned = redact(text, first_line_name=False).text
    existing = find(conn, role_id, quality, level)
    if existing:
        update_row(conn, "reference_answers", existing["id"], {"answer_text": cleaned})
        return get_row(conn, "reference_answers", existing["id"])
    new_id = insert_row(conn, "reference_answers", {"role_id": role_id, "quality": quality,
                                                    "level": level, "answer_text": cleaned})
    return get_row(conn, "reference_answers", new_id)


def find(conn: sqlite3.Connection, role_id: int, quality: str, level: str) -> dict | None:
    """The saved reference for one quality and level, or None."""
    return next((r for r in list_rows(conn, "reference_answers", role_id=role_id)
                 if r["quality"] == quality and r["level"] == level), None)


def remove_reference(conn: sqlite3.Connection, role_id: int, quality: str, level: str) -> None:
    """Delete one reference. Errors: ReferenceError not_found."""
    row = find(conn, role_id, quality, level)
    if row is None:
        raise ReferenceError("not_found", "Reference answer not found.")
    delete_row(conn, "reference_answers", row["id"])


def list_for_role(conn: sqlite3.Connection, role_id: int) -> list[dict]:
    """All references of a role as {"quality", "level", "answer"}, in the order of the qualities."""
    rows = list_rows(conn, "reference_answers", role_id=role_id)
    rows.sort(key=lambda r: (CANDIDATE_QUALITIES.index(r["quality"]), LEVELS.index(r["level"])))
    return [{"quality": r["quality"], "level": r["level"], "answer": r["answer_text"]} for r in rows]


def by_quality(conn: sqlite3.Connection, role_id: int) -> dict[str, dict[str, str]]:
    """References grouped for the scorer: {"skill": {"strong": "...", "weak": "..."}}. Qualities without any are left out."""
    grouped: dict[str, dict[str, str]] = {}
    for item in list_for_role(conn, role_id):
        grouped.setdefault(item["quality"], {})[item["level"]] = item["answer"]
    return grouped
