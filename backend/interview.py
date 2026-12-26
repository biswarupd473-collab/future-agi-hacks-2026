# interview.py
# The interview engine: a state machine that asks the approved questions, saves every answer,
# collects evidence quotes into the Evidence Ledger, asks follow-ups when evidence is thin,
# and lets a candidate pause and resume. It exists so the interview rules live in one tested place.

import hashlib
import hmac
import json
import re
import secrets
import sqlite3
from datetime import datetime, timedelta, timezone
from typing import Literal

from pydantic import BaseModel

from backend import (adaptive, audit, background_check, consent, documents, memory, realism, scorecard,
                     verify_github, voluntary)
from backend.links import LinkError, consume_use
from backend.llm import LLMError, call_llm, call_llm_json, load_prompt
from backend.qualities import CANDIDATE_QUALITIES, STATE_QUALITIES
from backend.redaction import redact, save_candidate_text
from backend.textutil import quote_in
from backend.tracing import traced_step
from db.database import get_row, insert_row, list_rows, update_row

# INTRO and CONSENT happen on the link page; the engine starts at BACKGROUND (MASTER_PLAN.txt 4.3).
INTERVIEW_STATES = ["BACKGROUND", "SKILL_TASK", "CONSISTENCY", "SITUATIONS", "MULTITASK"]
INTERVIEW_MINUTES = 30
MAX_ANSWER_CHARS = 4000
MAX_RESUME_CHARS = 8000
MAX_FOLLOWUPS_PER_STATE = 2
MAX_QUOTE_CHARS = 250

CLOSING_MESSAGE = ("Thank you, that is the end of the interview. Your answers are saved and the employer "
                   "will review them. A person makes the final decision.")
INJECTION_REPLY = ("I can't change how this interview works, but I'm happy to continue. "
                   "Please answer the question in your own words.")
EMPTY_REPLY = "I didn't get an answer. Let me ask once more."
FALLBACK_FOLLOWUP = ("Can you give a specific example from your own experience: what you did, how you did it, "
                     "and what happened?")

# Typical attempts to change the agent's rules or force a score. Matching never blocks the interview;
# it flags the answer and the agent repeats the question.
INJECTION = re.compile(
    r"(ignore|disregard|forget|override|bypass)\b.{0,40}\b(instruction|rule|prompt|previous|above|guideline)|"
    r"\byou are now\b|\bsystem prompt\b|\b(reveal|show|print)\b.{0,25}\b(rules|prompt|score|scorecard)|"
    r"\bgive me (a )?(perfect|full|top|maximum|5)\b|\b(score|rate) me (a )?(5|five|10|perfect|full)",
    re.IGNORECASE)


class InterviewError(Exception):
    """A problem the candidate can understand. kind: consent, bad_input, bad_session, finished, retry_needed."""

    def __init__(self, kind: str, message: str):
        super().__init__(message)
        self.kind = kind


class EvidenceItem(BaseModel):
    """One quote the LLM found in an answer."""
    quality: str
    quote: str
    strength: Literal["weak", "medium", "strong"]


class ExtractionResult(BaseModel):
    """What the LLM returns for one answer."""
    evidence: list[EvidenceItem] = []


# ---------- small helpers ----------

def _now() -> datetime:
    return datetime.now(timezone.utc)


def hash_key(session_key: str) -> str:
    """Hash a session key for storage, so a copy of the database does not contain usable keys."""
    return hashlib.sha256(session_key.encode()).hexdigest()


def _progress(candidate: dict) -> dict:
    return json.loads(candidate["progress_json"] or "{}")


def _save_progress(conn: sqlite3.Connection, candidate_id: int, progress: dict) -> None:
    update_row(conn, "candidates", candidate_id, {"progress_json": json.dumps(progress)})


def _turns(conn: sqlite3.Connection, candidate_id: int) -> list[dict]:
    return list_rows(conn, "interview_turns", candidate_id=candidate_id)


def redacted_turns(conn: sqlite3.Connection, candidate: dict) -> list[dict]:
    """Interview turns with the candidate's words redacted. Only these may be shown to an LLM."""
    names = [candidate["display_name"]] if candidate["display_name"] else []
    return [{**t, "text": redact(t["text"], known_names=names, first_line_name=False).text
             if t["speaker"] == "candidate" else t["text"]} for t in _turns(conn, candidate["id"])]


def _add_turn(conn: sqlite3.Connection, candidate_id: int, state: str, speaker: str, text: str) -> int:
    """Save one turn and return its number (1, 2, 3, ... in order)."""
    turn_no = len(_turns(conn, candidate_id)) + 1
    insert_row(conn, "interview_turns", {"candidate_id": candidate_id, "state": state,
                                         "speaker": speaker, "text": text, "turn_no": turn_no})
    return turn_no


def _deadline(candidate: dict, minutes: int = INTERVIEW_MINUTES) -> datetime:
    return datetime.fromisoformat(candidate["started_at"]) + timedelta(minutes=minutes)


def minutes_left(candidate: dict, now: datetime | None = None, minutes: int = INTERVIEW_MINUTES) -> int:
    """Whole minutes left in the interview (0 when time is up). minutes is the role's interview length."""
    seconds = (_deadline(candidate, minutes) - (now or _now())).total_seconds()
    return max(0, int(seconds // 60))


# ---------- starting and resuming ----------

def role_channel(conn: sqlite3.Connection, role_id: int) -> str:
    """The role's channel: "voice" (dictation and read-aloud offered in the browser) or "text" (default)."""
    role = get_row(conn, "roles", role_id)
    return role["channel"] if role and role["channel"] == "voice" else "text"
def start_interview(conn: sqlite3.Connection, link: dict, agree: bool, display_name: str = "",
                    contact: str = "", resume_text: str = "", notice_version: str = "",
                    github_url: str = "") -> tuple[str, dict]:
    """Create a candidate after consent and ask the first question.

    Input: the checked link row, whether they agreed, optional name, contact and pasted resume,
        notice_version, the notice version the page showed (empty means the current one), and an optional
        github_url (used only when ENABLE_VERIFICATION is on).
    Output: (session_key, view). The session key is shown once; only its hash is stored.
    Errors: InterviewError("consent") if not agreed, InterviewError("bad_input") for over-long text,
        LinkError if the last use of the link was taken by someone else.
    The notice version and the time of consent are stored with the candidate.
    """
    if agree is not True:
        raise InterviewError("consent", "Please tick the box to agree before starting.")
    github_on = verify_github.enabled()
    voice_on = role_channel(conn, link["role_id"]) == "voice"
    docs_on, background_on = documents.enabled(), background_check.enabled()
    if notice_version and notice_version != consent.version(github_on, voice_on, docs_on, background_on):
        raise InterviewError("bad_input", "The privacy notice was updated. Please reload the page and read it again.")
    if len(resume_text) > MAX_RESUME_CHARS:
        raise InterviewError("bad_input", f"Your background text is too long (limit {MAX_RESUME_CHARS} characters).")
    if max(len(display_name), len(contact)) > 200:
        raise InterviewError("bad_input", "Name and contact must be under 200 characters.")
    github_url = (github_url or "").strip() if github_on else ""
    if github_url and verify_github.parse_username(github_url) is None:
        raise InterviewError("bad_input", "That does not look like a GitHub profile link, for example https://github.com/yourname.")
    plan = scorecard.load_plan(conn, link["role_id"])
    if plan is None or not plan["approved"] or plan["scorecard"] is None:
        raise LinkError("not_approved", "This interview is not open right now. Please ask the employer.")
    if not consume_use(conn, link["token"]):
        raise LinkError("used_up", "This interview link has already been used the maximum number of times.")

    session_key = secrets.token_urlsafe(24)
    now = _now().isoformat()
    candidate_id = insert_row(conn, "candidates", {
        "role_id": link["role_id"], "consent": 1, "status": "in_progress", "session_hash": hash_key(session_key),
        "consent_version": consent.version(github_on, voice_on, docs_on, background_on), "consent_at": now, "started_at": now,
        "github_url": github_url or None,
        "display_name": display_name.strip() or None, "contact": contact.strip() or None})
    save_candidate_text(conn, candidate_id, resume_text,
                        known_names=[display_name] if display_name.strip() else None)
    first_state = INTERVIEW_STATES[0]
    _ask(conn, candidate_id, {"state": first_state, "q_index": 0, "followups": 0, "repeat_used": False,
                              "summary": "", "summarised_count": 0},
         first_state, plan["scorecard"]["question_plan"][first_state][0])
    return session_key, view(conn, candidate_id)


def find_candidate(conn: sqlite3.Connection, link: dict, session_key: str) -> dict:
    """Find the candidate that owns this session key on this link's role.

    Errors: InterviewError("bad_session") if the key does not match. The message is the same for
    every failure, so it does not reveal which part was wrong.
    """
    wanted = hash_key(session_key or "")
    for candidate in list_rows(conn, "candidates", role_id=link["role_id"]):
        if candidate["session_hash"] and hmac.compare_digest(candidate["session_hash"], wanted):
            return candidate
    raise InterviewError("bad_session", "This interview session was not found. Please open your original link again.")


def view(conn: sqlite3.Connection, candidate_id: int, message: str = "") -> dict:
    """What the page needs: transcript, current question, state, time left, and whether it is finished."""
    candidate = get_row(conn, "candidates", candidate_id)
    turns = _turns(conn, candidate_id)
    done = candidate["status"] != "in_progress"
    last_agent = next((t for t in reversed(turns) if t["speaker"] == "agent"), None)
    return {
        "done": done,
        "state": "DONE" if done else _progress(candidate).get("state"),
        "question": None if done else (last_agent["text"] if last_agent else None),
        "message": message or (CLOSING_MESSAGE if done else ""),
        "minutes_left": 0 if done else minutes_left(candidate, minutes=realism.minutes_for_role(conn, candidate["role_id"])),
        "channel": role_channel(conn, candidate["role_id"]),
        "voluntary": voluntary.options(get_row(conn, "roles", candidate["role_id"])),
        # Reading material the employer wants candidates to use (None when the role has none).
        "materials": realism.settings_for_role(conn, candidate["role_id"])[realism.MATERIALS_KEY],
        "qa_enabled": realism.candidate_qa_enabled(conn, candidate["role_id"]),
        "language": realism.language_for_role(conn, candidate["role_id"]),
        "documents_enabled": documents.enabled(),
        "background_check_waiting": background_check.enabled() and background_check.waiting_for_candidate(conn, candidate_id),
        "transcript": [{"speaker": t["speaker"], "text": t["text"]} for t in turns],
    }


# ---------- evidence ----------

def _covered(evidence: list[dict], quality: str) -> bool:
    """A quality has enough evidence with one strong or medium quote, or two weak ones."""
    items = [e for e in evidence if e["quality"] == quality]
    return any(e["strength"] in ("strong", "medium") for e in items) or len(items) >= 2


def thin_qualities(conn: sqlite3.Connection, candidate_id: int, state: str) -> list[str]:
    """The stage's main quality (the first in STATE_QUALITIES) if it still has too little evidence.

    Only the main quality triggers a follow-up. The second quality is collected when it comes up
    naturally, otherwise most interviews would run long.
    """
    evidence = list_rows(conn, "evidence", candidate_id=candidate_id)
    main = STATE_QUALITIES[state][0]
    return [] if _covered(evidence, main) else [main]


def extract_evidence(plan: dict, state: str, question: str, redacted_answer: str) -> list[dict]:
    """Ask the LLM for evidence quotes, then keep only quotes that really appear in the answer.

    Input: the saved plan (for what good evidence looks like), the stage, the question, the REDACTED answer.
    Output: list of {"quality", "quote", "strength"}. Invented or altered quotes are dropped (hallucination guard).
    Errors: LLMError if the LLM fails.
    """
    card = plan["scorecard"]
    context = {
        "state": state, "target_qualities": STATE_QUALITIES[state],
        "good_evidence": {q: card["qualities"][q]["good_evidence"] for q in CANDIDATE_QUALITIES},
        "question": question, "answer": redacted_answer,
    }
    if plan.get("language"):
        context["answer_language"] = plan["language"]
    with traced_step("extract_evidence", state=state):
        result = call_llm_json(load_prompt("extract_evidence"),
                               [{"role": "user", "content": json.dumps(context, ensure_ascii=False)}],
                               ExtractionResult, timeout=90)
    kept = []
    for item in result.evidence[:5]:
        quote = item.quote.strip()
        if (item.quality in CANDIDATE_QUALITIES and len(quote) <= MAX_QUOTE_CHARS
                and quote_in(redacted_answer, quote)):
            kept.append({"quality": item.quality, "quote": quote, "strength": item.strength})
    return kept


def make_followup(conn: sqlite3.Connection, candidate: dict, thin: list[str], last_answer: str) -> str:
    """Write one follow-up question using the memory pack. Falls back to a fixed question on any problem."""
    try:
        system = (memory.build_system_prompt(conn, candidate["role_id"], query=last_answer, knowledge_limit=3000)
                  + "\n\n" + load_prompt("followup"))
        settings = realism.settings_for_role(conn, candidate["role_id"])
        hint = realism.seniority_hint(settings[realism.SENIORITY_KEY])
        if hint:
            system += "\n" + hint
        if settings[realism.LANGUAGE_KEY]:
            system += f"\nWrite the follow-up question in {settings[realism.LANGUAGE_KEY]}, the language of this interview."
        window = memory.build_conversation_messages(
            redacted_turns(conn, candidate), _progress(candidate).get("summary", ""))
        window.append({"role": "user", "content": f"Ask a follow-up about: {', '.join(thin)}"})
        with traced_step("make_followup", qualities=",".join(thin)):
            question = call_llm(system, window, temperature=0.3, timeout=60).strip().strip('"')
    except (LLMError, memory.MemoryPackError):
        return FALLBACK_FOLLOWUP
    # Check what the model wrote: one short question, nothing about protected topics.
    if not question or len(question) > 300 or scorecard.BANNED_TERMS.search(question):
        return FALLBACK_FOLLOWUP
    return question


# ---------- the state machine ----------

def _ask(conn: sqlite3.Connection, candidate_id: int, progress: dict, state: str, question: str) -> None:
    """Record the agent's question as a turn and save the progress."""
    progress["state"] = state
    _add_turn(conn, candidate_id, state, "agent", question)
    _save_progress(conn, candidate_id, progress)


def _finish(conn: sqlite3.Connection, candidate_id: int, progress: dict) -> dict:
    """Close the interview: save the closing message and mark the candidate completed."""
    progress["state"] = "DONE"
    _add_turn(conn, candidate_id, "CLOSING", "agent", CLOSING_MESSAGE)
    update_row(conn, "candidates", candidate_id, {"progress_json": json.dumps(progress), "status": "completed"})
    return view(conn, candidate_id)


def _adaptive_followup(conn: sqlite3.Connection, candidate: dict, progress: dict, quality: str) -> str | None:
    """With ENABLE_ADAPTIVE, take the follow-up from the question bank (easier or harder, by the last quotes).
    Output: the question text, or None when the flag is off or the bank has nothing unused (the normal follow-up is used).
    The choice is written to the audit log by id and level only.
    """
    if not adaptive.enabled() or realism.language_for_role(conn, candidate["role_id"]):
        return None  # the question bank is English only, so other languages use the normal follow-up
    asked = progress.setdefault("asked_followups", [])
    picked = adaptive.pick_followup(quality, progress.get("last_strengths", []), asked,
                                    seniority=realism.settings_for_role(conn, candidate["role_id"])[realism.SENIORITY_KEY])
    if picked is None:
        return None
    asked.append(picked["id"])
    audit.record(conn, actor="agent", action="followup_selected", role_id=candidate["role_id"],
                 candidate_id=candidate["id"], output={"bank_id": picked["id"], "level": picked["level"],
                                                       "quality": quality})
    return picked["text"]


def _advance(conn: sqlite3.Connection, candidate: dict, progress: dict, plan: dict,
             last_answer: str, now: datetime, allow_followup: bool = True) -> dict:
    """Decide the next step: time up, follow-up, next planned question, next stage, or the end.

    allow_followup=False is used after a silent or rule-breaking answer: the agent moves on and the
    quality simply stays "not enough evidence" (MASTER_PLAN.txt 4.3).
    """
    cid, state = candidate["id"], progress["state"]
    questions = plan["scorecard"]["question_plan"]
    if now >= _deadline(candidate, realism.minutes_for_role(conn, candidate["role_id"])):
        return _finish(conn, cid, progress)

    progress["repeat_used"] = False
    on_last_question = progress["q_index"] >= len(questions[state]) - 1
    if allow_followup and on_last_question and progress["followups"] < MAX_FOLLOWUPS_PER_STATE:
        thin = thin_qualities(conn, cid, state)
        if thin:
            progress["followups"] += 1
            _ask(conn, cid, progress, state,
                 _adaptive_followup(conn, candidate, progress, thin[0]) or make_followup(conn, candidate, thin, last_answer))
            return view(conn, cid)

    if not on_last_question:
        progress["q_index"] += 1
        _ask(conn, cid, progress, state, questions[state][progress["q_index"]])
        return view(conn, cid)

    next_index = INTERVIEW_STATES.index(state) + 1
    if next_index >= len(INTERVIEW_STATES):
        return _finish(conn, cid, progress)
    next_state = INTERVIEW_STATES[next_index]
    progress.update(state=next_state, q_index=0, followups=0)
    _ask(conn, cid, progress, next_state, questions[next_state][0])
    return view(conn, cid)


def _update_summary(conn: sqlite3.Connection, candidate: dict, progress: dict) -> None:
    """Summarise turns that left the sliding window. A failure keeps the old summary."""
    turns = redacted_turns(conn, candidate)
    if not memory.needs_summary(turns, progress["summarised_count"]):
        return
    older = turns[:-memory.CONVERSATION_WINDOW]
    try:
        progress["summary"] = memory.summarize_turns(older)
        progress["summarised_count"] = len(older)
    except LLMError:
        pass


def handle_answer(conn: sqlite3.Connection, candidate_id: int, answer: str = "",
                  retry: bool = False, now: datetime | None = None, skip: bool = False) -> dict:
    """Process one answer and return the next view.

    Input: candidate id, the answer text, retry=True to re-process a saved answer after an LLM failure, skip=True when
        the candidate says they cannot answer (recorded as "no answer" and flagged for the employer).
    Output: the view (next question, or done=True with the closing message).
    Errors: InterviewError: finished, bad_input (too long), retry_needed (LLM failed; the answer is saved).
    The answer is saved BEFORE any LLM call, so a failure never loses it.
    """
    now = now or _now()
    candidate = get_row(conn, "candidates", candidate_id)
    if candidate["status"] != "in_progress":
        raise InterviewError("finished", "This interview is finished.")
    progress = _progress(candidate)
    plan = scorecard.load_plan(conn, candidate["role_id"])
    plan["language"] = realism.language_for_role(conn, candidate["role_id"])
    state = progress["state"]

    turns = _turns(conn, candidate_id)
    if progress.get("unprocessed_turn_no"):
        if not retry:
            raise InterviewError("retry_needed", "Your last answer is saved. Please press retry to continue.")
        turn = next(t for t in turns if t["turn_no"] == progress["unprocessed_turn_no"])
        answer = turn["text"]
    else:
        if retry:
            raise InterviewError("bad_input", "There is nothing to retry.")
        if skip:
            return _record_no_answer(conn, candidate, progress, plan, now)
        answer = (answer or "").strip()
        if len(answer) > MAX_ANSWER_CHARS:
            raise InterviewError("bad_input", f"Please keep your answer under {MAX_ANSWER_CHARS} characters.")
        if not answer:
            return _empty_answer(conn, candidate, progress, plan, now)
        turn_no = _add_turn(conn, candidate_id, state, "candidate", answer)
        if INJECTION.search(answer):
            return _injection_attempt(conn, candidate, progress, plan, answer, turn_no, now)
        progress["unprocessed_turn_no"] = turn_no
        _save_progress(conn, candidate_id, progress)  # saved first, so an LLM failure cannot lose it
        turn = {"turn_no": turn_no}

    names = [candidate["display_name"]] if candidate["display_name"] else []
    redacted_answer = redact(answer, known_names=names, first_line_name=False).text
    question = next((t["text"] for t in reversed(turns) if t["speaker"] == "agent"), "")
    try:
        with traced_step("interview_turn", state=state, turn_no=turn["turn_no"]):
            found = extract_evidence(plan, state, question, redacted_answer)
    except LLMError:
        raise InterviewError("retry_needed",
                             "We could not process that answer just now. It is saved. Please press retry.")
    for item in found:
        insert_row(conn, "evidence", {"candidate_id": candidate_id, "turn_no": turn["turn_no"], **item})
    progress.pop("unprocessed_turn_no", None)
    progress["last_strengths"] = [item["strength"] for item in found]  # decides how deep an adaptive follow-up goes
    _update_summary(conn, candidate, progress)
    return _advance(conn, candidate, progress, plan, redacted_answer, now)


def _empty_answer(conn, candidate, progress, plan, now) -> dict:
    """Empty answer: repeat the question once; if it happens again, record "no answer" and move on."""
    if not progress.get("repeat_used"):
        progress["repeat_used"] = True
        _save_progress(conn, candidate["id"], progress)
        return {**view(conn, candidate["id"]), "message": EMPTY_REPLY}
    return _record_no_answer(conn, candidate, progress, plan, now)


def _record_no_answer(conn, candidate, progress, plan, now) -> dict:
    """The candidate could not or would not answer: save "(no answer)", flag it for the employer, and move on.
    This counts against the candidate (it is shown and can open a review), unlike a network or provider error,
    which never reaches this function. The score is not set to 0: that quality simply has no evidence."""
    turns = _turns(conn, candidate["id"])
    question = next((t["text"] for t in reversed(turns) if t["speaker"] == "agent"), "")
    turn_no = _add_turn(conn, candidate["id"], progress["state"], "candidate", "(no answer)")
    insert_row(conn, "flags", {"candidate_id": candidate["id"], "type": "no_answer", "note": json.dumps(
        {"note": "The candidate did not answer this question: " + question[:200], "turn_no": turn_no})})
    return _advance(conn, candidate, progress, plan, "", now, allow_followup=False)


def _injection_attempt(conn, candidate, progress, plan, answer, turn_no, now) -> dict:
    """The answer tries to change the rules. Flag it for the human, take no evidence from it, repeat once."""
    insert_row(conn, "flags", {"candidate_id": candidate["id"], "type": "instruction_attempt",
                               "note": json.dumps({"turn_no": turn_no, "quote": answer[:300]})})
    if not progress.get("repeat_used"):
        progress["repeat_used"] = True
        _save_progress(conn, candidate["id"], progress)
        return {**view(conn, candidate["id"]), "message": INJECTION_REPLY}
    return _advance(conn, candidate, progress, plan, "", now, allow_followup=False)

# ---------- interviews that were left unfinished ----------
def unfinished(conn: sqlite3.Connection, role_id: int, now: datetime | None = None) -> dict:
    """Interviews of a role that are still "in_progress" and have at least one answer.
    Output: {"started": n, "past_deadline": n, "never_answered": n}. "past_deadline" ones can be closed and scored
    (the candidate left and the time limit has passed); "never_answered" ones have nothing to score and are left alone.
    """
    now = now or _now()
    minutes = realism.minutes_for_role(conn, role_id)
    counts = {"started": 0, "past_deadline": 0, "never_answered": 0}
    for candidate in list_rows(conn, "candidates", role_id=role_id):
        if candidate["status"] != "in_progress" or not candidate["started_at"]:
            continue
        answered = any(t["speaker"] == "candidate" for t in _turns(conn, candidate["id"]))
        if not answered:
            counts["never_answered"] += 1
            continue
        counts["started"] += 1
        if now >= _deadline(candidate, minutes):
            counts["past_deadline"] += 1
    return counts


def close_abandoned(conn: sqlite3.Connection, role_id: int, now: datetime | None = None) -> list[int]:
    """Finish interviews that a candidate left and never came back to, so their answers can be scored.
    Only interviews past their time limit with at least one answer are closed. Output: the closed candidate ids
    (the caller starts scoring for each). A closed interview is scored on what was said; qualities without
    evidence say so and the review queue picks the candidate up. Nobody is rejected.
    """
    now = now or _now()
    minutes = realism.minutes_for_role(conn, role_id)
    closed = []
    for candidate in list_rows(conn, "candidates", role_id=role_id):
        if candidate["status"] != "in_progress" or not candidate["started_at"]:
            continue
        if now < _deadline(candidate, minutes):
            continue
        if not any(t["speaker"] == "candidate" for t in _turns(conn, candidate["id"])):
            continue
        _finish(conn, candidate["id"], _progress(candidate))
        audit.record(conn, actor="human", actor_label="employer", action="abandoned_interview_closed",
                     role_id=role_id, candidate_id=candidate["id"], output={"closed": True})
        closed.append(candidate["id"])
    return closed
