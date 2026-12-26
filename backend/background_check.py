# background_check.py
# A provider-neutral adapter for background checks. A person asks for one after a shortlist decision, the candidate
# must agree first, and only a provider reference and a result code are stored (no name, no date of birth).
# The result never changes a score, never rejects anyone and never reaches the scorer. Off unless ENABLE_BACKGROUND_CHECK is set.
# It exists so a real provider can be plugged in later without touching the rest of the app. Only a mock provider is built.
import os
import secrets
import sqlite3
from datetime import datetime, timezone
from typing import Protocol

from backend import audit
from db.database import get_row, insert_row, list_rows, update_row

RESULTS = ("pending", "clear", "needs_review", "failed")
MAX_NAME_CHARS = 200
ACTIVE = ("requested", "pending", "clear", "needs_review", "failed")  # statuses that block a second request


class BackgroundError(Exception):
    """The request cannot go ahead. kind: off, not_found, not_shortlisted, exists, bad_state, bad_input, provider."""

    def __init__(self, kind: str, message: str):
        super().__init__(message)
        self.kind = kind


class Provider(Protocol):
    """What a real provider adapter must offer."""
    name: str

    def start(self, subject: dict) -> str:
        """Begin a check for the subject (for example {"full_name": ...}). Returns the provider's reference. Nothing is kept by us."""

    def fetch(self, reference: str) -> str:
        """Return one of RESULTS for the reference."""


class MockProvider:
    """A test provider that checks nothing. A name containing the word "review" gives needs_review, every other name gives clear.
    The outcome is built into the reference, so no personal data has to be remembered.
    """
    name = "mock (test only, no real check is done)"

    def start(self, subject: dict) -> str:
        outcome = "review" if "review" in str(subject.get("full_name", "")).lower() else "clear"
        return f"mock-{outcome}-{secrets.token_hex(4)}"

    def fetch(self, reference: str) -> str:
        return "needs_review" if reference.startswith("mock-review-") else "clear"


PROVIDERS = {"mock": MockProvider}


def enabled() -> bool:
    """True when ENABLE_BACKGROUND_CHECK is 1, true, yes or on."""
    return os.environ.get("ENABLE_BACKGROUND_CHECK", "").strip().lower() in ("1", "true", "yes", "on")


def get_provider() -> Provider:
    """The provider named by BACKGROUND_PROVIDER (default "mock"). Errors: BackgroundError("provider") if the name is unknown."""
    name = os.environ.get("BACKGROUND_PROVIDER", "mock").strip().lower()
    if name not in PROVIDERS:
        raise BackgroundError("provider", f"Background check provider '{name}' is not configured.")
    return PROVIDERS[name]()


def _latest(conn: sqlite3.Connection, candidate_id: int) -> dict | None:
    rows = list_rows(conn, "background_checks", candidate_id=candidate_id)
    return rows[-1] if rows else None


def current(conn: sqlite3.Connection, candidate_id: int) -> dict | None:
    """The newest check of a candidate: {"id", "status", "provider", "requested_by", "created_at", "updated_at"} or None.
    The provider reference is not included.
    """
    row = _latest(conn, candidate_id)
    if row is None:
        return None
    return {key: row[key] for key in ("id", "status", "provider", "requested_by", "created_at", "updated_at")}


def request_check(conn: sqlite3.Connection, candidate_id: int, requested_by: str) -> dict:
    """A person asks for a background check. The candidate is asked next and nothing runs until they agree.
    Errors: BackgroundError not_found (no such candidate), not_shortlisted (the latest decision is not "shortlist"; checks are
    never run on everyone), exists (a check was already requested; a declined one may be asked again).
    """
    candidate = get_row(conn, "candidates", candidate_id)
    if candidate is None:
        raise BackgroundError("not_found", "Candidate not found.")
    decisions = list_rows(conn, "decisions", candidate_id=candidate_id)
    if not decisions or decisions[-1]["decision"] != "shortlist":
        raise BackgroundError("not_shortlisted", "A background check can only be requested for a candidate you have shortlisted.")
    latest = _latest(conn, candidate_id)
    if latest and latest["status"] in ACTIVE:
        raise BackgroundError("exists", "A background check was already requested for this candidate.")
    label = (requested_by or "employer").strip()[:100] or "employer"
    check_id = insert_row(conn, "background_checks", {"candidate_id": candidate_id, "requested_by": label})
    audit.record(conn, actor="human", actor_label=label, action="background_check_requested",
                 role_id=candidate["role_id"], candidate_id=candidate_id, output={"check_id": check_id})
    return current(conn, candidate_id)


def answer(conn: sqlite3.Connection, candidate_id: int, agree: bool, full_name: str = "") -> dict:
    """The candidate agrees or declines.
    Input: whether they agree and, if they do, their full legal name (sent to the provider, never stored here).
    Output: the check after the answer (status "pending" or "declined").
    Errors: BackgroundError bad_state (nothing is waiting for an answer), bad_input (agreed without a name, or a name over 200
    characters), provider (the provider is not configured; nothing changes).
    """
    row = _latest(conn, candidate_id)
    if row is None or row["status"] != "requested":
        raise BackgroundError("bad_state", "There is no background check waiting for your answer.")
    candidate = get_row(conn, "candidates", candidate_id)
    now = datetime.now(timezone.utc).isoformat()
    if not agree:
        update_row(conn, "background_checks", row["id"], {"status": "declined", "updated_at": now})
        audit.record(conn, actor="human", actor_label="candidate", action="background_check_declined",
                     role_id=candidate["role_id"], candidate_id=candidate_id, output={"check_id": row["id"]})
        return current(conn, candidate_id)
    name = (full_name or "").strip()
    if not name or len(name) > MAX_NAME_CHARS:
        raise BackgroundError("bad_input", f"Please type your full legal name (up to {MAX_NAME_CHARS} characters).")
    provider = get_provider()
    reference = provider.start({"full_name": name})
    update_row(conn, "background_checks", row["id"], {"status": "pending", "provider": provider.name,
                                                      "reference": reference, "updated_at": now})
    audit.record(conn, actor="human", actor_label="candidate", action="background_check_agreed",
                 role_id=candidate["role_id"], candidate_id=candidate_id, output={"check_id": row["id"]})
    return current(conn, candidate_id)


def refresh(conn: sqlite3.Connection, candidate_id: int) -> dict:
    """Ask the provider for the result of a pending check and store it.
    Errors: BackgroundError bad_state (no check that was agreed to), provider (unknown provider, or the provider returned an
    unexpected value, in which case the status stays pending).
    """
    row = _latest(conn, candidate_id)
    if row is None or row["status"] not in ("pending", "clear", "needs_review", "failed") or not row["reference"]:
        raise BackgroundError("bad_state", "No background check has been agreed to for this candidate.")
    result = get_provider().fetch(row["reference"])
    if result not in RESULTS:
        raise BackgroundError("provider", "The provider gave an answer we do not recognise.")
    if result != row["status"]:
        candidate = get_row(conn, "candidates", candidate_id)
        update_row(conn, "background_checks", row["id"], {"status": result, "updated_at": datetime.now(timezone.utc).isoformat()})
        audit.record(conn, actor="agent", action="background_check_result", role_id=candidate["role_id"],
                     candidate_id=candidate_id, output={"check_id": row["id"], "status": result})
    return current(conn, candidate_id)


def waiting_for_candidate(conn: sqlite3.Connection, candidate_id: int) -> bool:
    """True when a person asked for a check and the candidate has not answered yet."""
    row = _latest(conn, candidate_id)
    return bool(row and row["status"] == "requested")
