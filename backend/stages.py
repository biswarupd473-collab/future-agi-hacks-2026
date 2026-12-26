# stages.py
# Shows where each candidate is in the hiring process: interview, employer review, shortlisted, live conversation,
# offer, or not selected. The first stages come from existing data; "conversation" and "offer" are recorded by a person.
# It exists so the employer sees the whole process at a glance. The app sends nothing and decides nothing.
import sqlite3
from backend import audit
from db.database import get_row, insert_row, list_rows

STAGE_LABELS = {
    "interview": "Interview",
    "employer_review": "Employer review",
    "shortlisted": "Shortlisted, waiting for a live conversation",
    "conversation": "Live conversation",
    "offer": "Offer",
    "closed": "Not selected",
}
SETTABLE = ("conversation", "offer")  # the stages a person records; the rest follow from the interview and decisions


class StageError(Exception):
    """A stage change that cannot be done. kind: not_found, bad_input, conflict."""

    def __init__(self, kind: str, message: str):
        super().__init__(message)
        self.kind = kind


def _latest_decision(conn: sqlite3.Connection, candidate_id: int) -> dict | None:
    decisions = list_rows(conn, "decisions", candidate_id=candidate_id)
    return decisions[-1] if decisions else None


def current_stage(conn: sqlite3.Connection, candidate: dict) -> str:
    """The candidate's stage key (a key of STAGE_LABELS).
    Not finished or not scored yet: interview. No decision, or "ask more": employer_review. Reject: closed.
    Shortlist: shortlisted, or conversation / offer once a person recorded it for that same shortlist decision
    (a newer decision starts the path again, so an old "offer" never survives a later "reject").
    """
    if candidate["status"] != "scored":
        return "interview"
    decision = _latest_decision(conn, candidate["id"])
    if decision is None or decision["decision"] == "ask_more":
        return "employer_review"
    if decision["decision"] == "reject":
        return "closed"
    marks = [s for s in list_rows(conn, "candidate_stages", candidate_id=candidate["id"])
             if s["decision_id"] == decision["id"]]
    return marks[-1]["stage"] if marks else "shortlisted"


def set_stage(conn: sqlite3.Connection, candidate_id: int, stage: str, by_human: str = "employer") -> str:
    """Record that a person moved a shortlisted candidate to "conversation", then to "offer".
    Output: the new stage key.
    Errors: StageError not_found (no candidate), bad_input (unknown stage), conflict (not shortlisted, or the
    steps are out of order, or the stage is already set). Nothing is sent to the candidate.
    """
    candidate = get_row(conn, "candidates", candidate_id)
    if candidate is None:
        raise StageError("not_found", "Candidate not found.")
    if stage not in SETTABLE:
        raise StageError("bad_input", f"stage must be one of: {', '.join(SETTABLE)}.")
    now = current_stage(conn, candidate)
    wanted_from = {"conversation": "shortlisted", "offer": "conversation"}[stage]
    if now != wanted_from:
        raise StageError("conflict", f"This candidate is at '{STAGE_LABELS[now]}'. "
                                     f"'{STAGE_LABELS[stage]}' can only follow '{STAGE_LABELS[wanted_from]}'.")
    decision = _latest_decision(conn, candidate_id)
    label = (by_human or "employer").strip()[:100] or "employer"
    insert_row(conn, "candidate_stages", {"candidate_id": candidate_id, "stage": stage,
                                          "decision_id": decision["id"], "by_human": label})
    audit.record(conn, actor="human", actor_label=label, action="stage_set", role_id=candidate["role_id"],
                 candidate_id=candidate_id, output={"stage": stage, "decision_id": decision["id"]})
    return stage
