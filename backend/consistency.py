# consistency.py
# Honesty check: compares the resume, task answers and interview answers and raises FLAGS for a human
# ("please ask about this"). Flags quote both sides, never change a score, and never accuse anyone.
# It exists to give the employer something concrete to ask, instead of a guess about honesty.

import json
import re
import sqlite3
from typing import Literal

from pydantic import BaseModel

from backend import audit
from backend.interview import redacted_turns
from backend.llm import call_llm_json, load_prompt
from backend.textutil import quote_in
from backend.tracing import traced_step
from db.database import get_row, insert_row

FLAG_TYPES = ("date_mismatch", "claim_conflict", "skill_not_shown", "other")
MAX_FLAGS = 5
NEUTRAL_NOTE = "Please ask about this: two statements may not match."

# Words that sound like an accusation. A flag note containing one is replaced by a neutral sentence.
ACCUSING = re.compile(r"\b(lie[sd]?|lying|liar|fake[sd]?|dishonest|fraud\w*|cheat\w*|fabricat\w*)\b", re.IGNORECASE)


class FlagItem(BaseModel):
    """One mismatch the LLM found, with a quote from each side."""
    type: Literal["date_mismatch", "claim_conflict", "skill_not_shown", "other"] = "other"
    note: str
    source_a: str
    quote_a: str
    source_b: str
    quote_b: str


class ConsistencyResult(BaseModel):
    """What the LLM returns."""
    flags: list[FlagItem] = []


def _source_text(source: str, resume: str, turns: dict[int, str]) -> str | None:
    """Return the text a flag's source points to ("resume" or "turn 4"), or None if it does not exist."""
    source = source.strip().lower()
    if source == "resume":
        return resume
    match = re.fullmatch(r"turn\s+(\d+)", source)
    return turns.get(int(match.group(1))) if match else None


def find_flags(resume: str, candidate_turns: list[dict], all_turns: list[dict]) -> list[dict]:
    """Ask the LLM for mismatches, then keep only flags whose two quotes really exist.

    Input: the redacted resume, the candidate's turns, and all turns (for context).
    Output: list of {"type", "note", "source_a", "quote_a", "source_b", "quote_b"}.
    Errors: LLMError if the LLM fails.
    """
    claims = {t["turn_no"]: t["text"] for t in candidate_turns}
    message = json.dumps({
        "resume": resume,
        "turns": [{"turn": t["turn_no"], "speaker": t["speaker"], "text": t["text"]} for t in all_turns],
    }, ensure_ascii=False)
    with traced_step("consistency_check"):
        result = call_llm_json(load_prompt("consistency"), [{"role": "user", "content": message}],
                               ConsistencyResult, timeout=120)
    kept = []
    for flag in result.flags[:MAX_FLAGS]:
        text_a = _source_text(flag.source_a, resume, claims)
        text_b = _source_text(flag.source_b, resume, claims)
        # Both sides must be real quotes from real places, and they must be two different places.
        if (text_a is None or text_b is None or flag.source_a.strip().lower() == flag.source_b.strip().lower()
                or not quote_in(text_a, flag.quote_a) or not quote_in(text_b, flag.quote_b)):
            continue
        note = flag.note.strip()
        if not note or ACCUSING.search(note):
            note = NEUTRAL_NOTE
        kept.append({**flag.model_dump(), "note": note})
    return kept


def run_consistency(conn: sqlite3.Connection, candidate_id: int) -> list[dict]:
    """Check one candidate and store the flags (replacing earlier consistency flags).

    Output: the stored flags. Flags are never used to change a score.
    Skipped (returns []) when there is nothing to compare: no resume and fewer than 2 candidate answers.
    """
    candidate = get_row(conn, "candidates", candidate_id)
    turns = redacted_turns(conn, candidate)
    candidate_turns = [t for t in turns if t["speaker"] == "candidate" and t["text"] != "(no answer)"]
    resume = candidate["redacted_text"] or ""
    flags = []
    if resume.strip() and candidate_turns or len(candidate_turns) >= 2:
        flags = find_flags(resume, candidate_turns, turns)
    # Replace only consistency flags; other kinds (for example instruction_attempt) stay.
    conn.execute("DELETE FROM flags WHERE candidate_id = ? AND type IN (?, ?, ?, ?)",
                 (candidate_id, *FLAG_TYPES))
    for flag in flags:
        insert_row(conn, "flags", {
            "candidate_id": candidate_id, "type": flag["type"],
            "note": json.dumps({k: flag[k] for k in ("note", "source_a", "quote_a", "source_b", "quote_b")})})
    # Only the number, the types and a hash of each flag go into the log, never the quotes.
    audit.record(conn, actor="agent", action="consistency", role_id=candidate["role_id"], candidate_id=candidate_id,
                 prompts=("consistency",), inputs={"resume": resume, "turns": [t["text"] for t in candidate_turns]},
                 output={"flag_count": len(flags), "types": [f["type"] for f in flags],
                         "flag_hashes": [audit.hash_value(f) for f in flags]})
    return flags
