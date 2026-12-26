# messages.py
# Drafts messages to candidates (thank you, shortlist, not selected, schedule). Drafts stay drafts
# until the employer approves them; the app never sends anything.
# It exists so replies are fast and respectful, and a human stays in control of every word shared.

import json
import os
import re
import sqlite3
from pathlib import Path

from backend import audit, scorecard
from backend.llm import LLMError, call_llm, load_prompt
from backend.qualities import CANDIDATE_QUALITIES, QUALITIES
from backend.tracing import traced_step
from db.database import get_row, insert_row, list_rows, update_row

KINDS = ("thank_you", "shortlist", "not_selected", "schedule", "feedback")
# These two kinds use fixed text from templates/ and need no LLM, so the wording is always kind and checked.
TEMPLATE_KINDS = ("shortlist", "not_selected", "feedback")
TEMPLATES_DIR = Path(__file__).resolve().parent.parent / "templates"
DEFAULT_TIMELINE_DAYS = 7
STRENGTHS_HEADING = "\nWhat stood out to us in your answers:\n"
GAPS_HEADING = ("\nWhere this interview gave us less to go on (this is about the evidence we saw, "
                "not a judgment of you as a person):\n")
# Which approved message answers which decision, so nobody is left waiting without a reply.
ANSWERS_DECISION = {"shortlist": ("shortlist", "schedule"), "reject": ("not_selected",),
                    "ask_more": ("schedule", "thank_you")}
MAX_BODY_CHARS = 1500
MAX_DETAILS_CHARS = 500

# Decisions that must exist before these messages can be drafted (the human gate comes first).
REQUIRED_DECISION = {"shortlist": "shortlist", "not_selected": "reject"}

# Things that must never appear in a message: scores, ranks, comparisons to others.
LEAKS = re.compile(r"\b(scores?|scored|rank(?:ed|ing)?|points?|percent\w*|other candidates?|"
                   r"out of \d+|\d+\s*/\s*\d+)\b|\d\s*%", re.IGNORECASE)

FALLBACKS = {
    "thank_you": "Thank you for the time you spent on our interview. We are reviewing every interview, and a person "
                 "from our team will decide the next steps.",
    "shortlist": "Thank you for your interview. We were glad to see your work and would like to take you to the next "
                 "step. We will contact you soon.",
    "not_selected": "Thank you for the time you gave to our interview. After careful review we will not move forward "
                    "this time. We appreciated the effort you put in and wish you well.",
    "schedule": "Thank you for your interview. We would like to talk with you again. Please reply with a few times "
                "that suit you.",
    "feedback": "Thank you for completing the interview. A person on our team makes every decision.",
}


class MessageError(Exception):
    """A message cannot be drafted or changed. kind: not_found, decision_needed, bad_input, state."""

    def __init__(self, kind: str, text: str):
        super().__init__(text)
        self.kind = kind


def _short(quality: str) -> str:
    """The quality name without its explanation in brackets, for example "Clear communication"."""
    return QUALITIES[quality].split(" (")[0]
def _strengths_and_gaps(conn: sqlite3.Connection, candidate_id: int) -> tuple[list[str], list[str]]:
    """Real quotes from the candidate's best qualities, and the qualities that lacked evidence."""
    scores = list_rows(conn, "scores", candidate_id=candidate_id)
    ledger = {e["id"]: e for e in list_rows(conn, "evidence", candidate_id=candidate_id)}
    strengths, gaps = [], []
    for score in sorted((s for s in scores if s["score"] is not None), key=lambda s: -s["score"])[:2]:
        for evidence_id in json.loads(score["evidence_ids"] or "[]")[:1]:
            if evidence_id in ledger:
                strengths.append(f"{_short(score['quality'])}: \"{ledger[evidence_id]['quote']}\"")
    for score in scores:
        if score["quality"] in CANDIDATE_QUALITIES and (score["score"] is None or score["score"] <= 2):
            gaps.append(_short(score["quality"]))
    return strengths, gaps[:3]


def _check_body(body: str) -> bool:
    """True if the text is usable: not empty, not too long, no scores or ranks, no protected topics."""
    return bool(body.strip()) and len(body) <= MAX_BODY_CHARS and not LEAKS.search(body) \
        and not scorecard.BANNED_TERMS.search(body)


def timeline_days() -> int:
    """Days the employer promises to answer in, from RESPONSE_TIMELINE_DAYS (1 to 60). Invalid gives the default."""
    try:
        days = int(os.environ.get("RESPONSE_TIMELINE_DAYS", DEFAULT_TIMELINE_DAYS))
    except ValueError:
        return DEFAULT_TIMELINE_DAYS
    return days if 1 <= days <= 60 else DEFAULT_TIMELINE_DAYS


def _timeline_line(kind: str) -> str:
    """The sentence that tells the candidate when to expect to hear back."""
    days = timeline_days()
    if kind == "feedback":
        return ""  # a note about what was seen; the timeline sentences belong to decision messages
    if kind == "shortlist":
        return f"What happens next: we will contact you within {days} days to arrange the next step."
    return (f"We aim to answer every candidate within {days} days of the interview, "
            "so that nobody is left waiting without a reply.")


def _bullets(heading: str, items: list[str]) -> str:
    return heading + "".join(f"- {item}\n" for item in items) if items else ""


def _fill(kind: str, name: str, role: str, strengths: list[str], gaps: list[str]) -> str:
    """Fill templates/<kind>.txt. Plain replacement is used (not str.format) because quotes may contain braces."""
    text = (TEMPLATES_DIR / f"{kind}.txt").read_text(encoding="utf-8-sig")
    text = "\n".join(line for line in text.splitlines() if not line.startswith("#")).lstrip("\n")
    values = {"{name}": name, "{role}": role, "{strengths}": _bullets(STRENGTHS_HEADING, strengths),
              "{gaps}": _bullets(GAPS_HEADING, gaps), "{timeline}": _timeline_line(kind)}
    for key, value in values.items():
        text = text.replace(key, value)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def render_template(kind: str, name: str, role: str, strengths: list[str], gaps: list[str]) -> str:
    """Build a shortlist or not_selected message from the fixed template and the scores' evidence.
    Input: kind, candidate name, role title, strengths ("Quality: "quote""), gaps (quality names).
    Output: the message text. Only scores and their evidence are used, never flags.
    If the quotes make the text unsafe (for example the word "points" or a banned topic), the quotes are
    dropped and only the quality names are kept. Gaps are listed only in a rejection or a feedback note.
    """
    use_gaps = gaps if kind in ("not_selected", "feedback") else []
    body = _fill(kind, name, role, strengths, use_gaps)
    if not _check_body(body):
        names_only = [s.split(":")[0] for s in strengths]
        body = _fill(kind, name, role, names_only, use_gaps)
    if not _check_body(body):
        body = _fill(kind, name, role, [], [])
    return body


def draft_message(conn: sqlite3.Connection, candidate_id: int, kind: str, details: str = "") -> dict:
    """Write a draft message and save it with status "draft".

    Input: candidate id, kind (thank_you, shortlist, not_selected, schedule, feedback), optional details
        (for scheduling: available times).
    Output: the saved message row.
    Errors: MessageError for unknown candidate or kind, over-long details, or when "shortlist"/"not_selected"
        is requested before the employer recorded the matching decision.
    If the LLM fails or writes something unsafe, a short fixed template is used instead.
    """
    candidate = get_row(conn, "candidates", candidate_id)
    if candidate is None:
        raise MessageError("not_found", "Candidate not found.")
    if kind not in KINDS:
        raise MessageError("bad_input", f"kind must be one of: {', '.join(KINDS)}.")
    if len(details) > MAX_DETAILS_CHARS:
        raise MessageError("bad_input", f"Details must be under {MAX_DETAILS_CHARS} characters.")
    if kind == "feedback" and candidate["status"] != "scored":
        raise MessageError("state", "The feedback note can be drafted once the interview is scored.")
    needed = REQUIRED_DECISION.get(kind)
    decisions = list_rows(conn, "decisions", candidate_id=candidate_id)
    if needed and (not decisions or decisions[-1]["decision"] != needed):
        raise MessageError("decision_needed", f"Record your '{needed}' decision first, then draft this message.")

    strengths, gaps = _strengths_and_gaps(conn, candidate_id)
    name = (candidate["display_name"] or "").strip() or "there"
    if kind in TEMPLATE_KINDS:
        role_title = scorecard.load_plan(conn, candidate["role_id"])["title"]
        body = render_template(kind, name, role_title, strengths, gaps)
        message_id = insert_row(conn, "messages", {"candidate_id": candidate_id, "kind": kind, "body": body})
        return get_row(conn, "messages", message_id)
    payload = {"kind": kind, "role": scorecard.load_plan(conn, candidate["role_id"])["title"],
               "strengths": strengths, "gaps": gaps, "details": details.strip()}
    try:
        with traced_step("draft_message", kind=kind):
            body = call_llm(load_prompt("draft_message"),
                            [{"role": "user", "content": json.dumps(payload, ensure_ascii=False)}],
                            temperature=0.4, timeout=90).strip()
    except LLMError:
        body = ""
    # The name is added by code, so the LLM never sees it.
    body = body.replace("{name}", name) if _check_body(body) else \
        f"Hello {name},\n\n{FALLBACKS[kind]}\n\nBest wishes,\nthe hiring team"
    message_id = insert_row(conn, "messages", {"candidate_id": candidate_id, "kind": kind, "body": body})
    return get_row(conn, "messages", message_id)


def edit_message(conn: sqlite3.Connection, message_id: int, body: str) -> dict:
    """Replace a message's text. Editing always sets it back to draft, so it needs approval again."""
    message = get_row(conn, "messages", message_id)
    if message is None:
        raise MessageError("not_found", "Message not found.")
    body = (body or "").strip()
    if not body or len(body) > MAX_BODY_CHARS:
        raise MessageError("bad_input", f"The message must be 1 to {MAX_BODY_CHARS} characters.")
    update_row(conn, "messages", message_id, {"body": body, "status": "draft"})
    return get_row(conn, "messages", message_id)


def approve_message(conn: sqlite3.Connection, message_id: int) -> dict:
    """Mark a message approved by the employer (it can then be copied and sent by the employer)."""
    message = get_row(conn, "messages", message_id)
    if message is None:
        raise MessageError("not_found", "Message not found.")
    update_row(conn, "messages", message_id, {"status": "approved"})
    candidate = get_row(conn, "candidates", message["candidate_id"])
    audit.record(conn, actor="human", actor_label="employer", action="message_approved",
                 role_id=candidate["role_id"] if candidate else None, candidate_id=message["candidate_id"],
                 output={"message_id": message_id, "kind": message["kind"],
                         "body_hash": audit.hash_value(message["body"])})
    return get_row(conn, "messages", message_id)


def awaiting_message(conn: sqlite3.Connection, candidate_id: int) -> bool:
    """True if the candidate has a decision but no approved message that answers it (so they may be left waiting).
    Input: candidate id.
    Output: False when there is no decision yet, or a matching approved message exists.
    """
    decisions = list_rows(conn, "decisions", candidate_id=candidate_id)
    if not decisions:
        return False
    answering = ANSWERS_DECISION[decisions[-1]["decision"]]
    return not any(m["status"] == "approved" and m["kind"] in answering
                   for m in list_rows(conn, "messages", candidate_id=candidate_id))
