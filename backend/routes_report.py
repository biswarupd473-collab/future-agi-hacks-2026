# routes_report.py
# Employer-side report routes: ranked candidate list, one candidate with all evidence and flags,
# the human decision gate, rescoring and data deletion.
# It exists so every score is shown with its reasons and the human always makes the final call.

import json
import sqlite3

from fastapi import APIRouter, BackgroundTasks, Body, Depends, HTTPException

from backend import scorecard, scoring
from backend.deps import get_db, open_db, require_employer
from backend.pipeline import run_for_candidate
from backend.qualities import CANDIDATE_QUALITIES, QUALITIES
from db.database import delete_row, get_row, insert_row, list_rows

router = APIRouter(tags=["report"], dependencies=[Depends(require_employer)])

DECISIONS = ("shortlist", "ask_more", "reject")
LISTED_STATUSES = ("completed", "scoring", "scored", "needs_rescore")


def _plan_or_404(conn: sqlite3.Connection, role_id: int) -> dict:
    plan = scorecard.load_plan(conn, role_id)
    if plan is None:
        raise HTTPException(status_code=404, detail="Role not found.")
    return plan


def _candidate_or_404(conn: sqlite3.Connection, role_id: int, candidate_id: int) -> dict:
    candidate = get_row(conn, "candidates", candidate_id)
    if candidate is None or candidate["role_id"] != role_id:
        raise HTTPException(status_code=404, detail="Candidate not found.")
    return candidate


def _flags(conn: sqlite3.Connection, candidate_id: int) -> list[dict]:
    """Flags as readable dicts: {"type", ...the fields stored in the note}."""
    out = []
    for flag in list_rows(conn, "flags", candidate_id=candidate_id):
        try:
            details = json.loads(flag["note"] or "{}")
        except ValueError:
            details = {"note": flag["note"]}
        out.append({"type": flag["type"], **details})
    return out


def _latest_decision(conn: sqlite3.Connection, candidate_id: int) -> dict | None:
    decisions = list_rows(conn, "decisions", candidate_id=candidate_id)
    return decisions[-1] if decisions else None


def _summary(conn: sqlite3.Connection, candidate_id: int, weights: dict) -> tuple[list[dict], dict]:
    scores = list_rows(conn, "scores", candidate_id=candidate_id)
    return scores, scoring.summarize(scores, weights)


@router.get("/report/{role_id}")
def ranked_list(role_id: int, conn: sqlite3.Connection = Depends(get_db)) -> dict:
    """Ranked list of interviewed candidates: final score, coverage, confidence and top flags.

    Candidates are shown as "Candidate #id" (no names), so the list is blind. Names appear only on
    the candidate's own page, after scoring.
    """
    plan = _plan_or_404(conn, role_id)
    weights = plan["scorecard"]["weights"] if plan["scorecard"] else {}
    rows = []
    for candidate in list_rows(conn, "candidates", role_id=role_id):
        if candidate["status"] not in LISTED_STATUSES:
            continue
        _, summary = _summary(conn, candidate["id"], weights)
        decision = _latest_decision(conn, candidate["id"])
        rows.append({
            "candidate_id": candidate["id"], "label": f"Candidate #{candidate['id']}",
            "status": candidate["status"], **summary,
            "flags": [{"type": f["type"], "note": f.get("note", "")} for f in _flags(conn, candidate["id"])][:3],
            "decision": decision["decision"] if decision else None})
    rows.sort(key=lambda r: scoring.rank_key(r))
    return {"role_id": role_id, "title": plan["title"], "candidates": rows}


@router.get("/report/{role_id}/{candidate_id}")
def candidate_report(role_id: int, candidate_id: int, conn: sqlite3.Connection = Depends(get_db)) -> dict:
    """One candidate: each quality with score, reason, evidence quotes and turn numbers, plus flags.

    Qualities without a score say so plainly, and "could_not_judge" lists them.
    """
    plan = _plan_or_404(conn, role_id)
    candidate = _candidate_or_404(conn, role_id, candidate_id)
    weights = plan["scorecard"]["weights"] if plan["scorecard"] else {}
    scores, summary = _summary(conn, candidate_id, weights)
    ledger = {e["id"]: e for e in list_rows(conn, "evidence", candidate_id=candidate_id)}

    qualities = []
    for score in sorted(scores, key=lambda s: CANDIDATE_QUALITIES.index(s["quality"])):
        cited = [ledger[i] for i in json.loads(score["evidence_ids"] or "[]") if i in ledger]
        qualities.append({
            "quality": score["quality"], "name": QUALITIES[score["quality"]],
            "weight": weights.get(score["quality"]),
            "score": score["score"], "insufficient": score["score"] is None,
            "confidence": score["confidence"], "reason": score["reason"],
            "checker_status": score["checker_status"], "checker_note": score["checker_note"],
            "evidence": [{"quote": e["quote"], "turn_no": e["turn_no"], "strength": e["strength"]} for e in cited]})
    return {
        "candidate_id": candidate_id, "label": f"Candidate #{candidate_id}", "status": candidate["status"],
        **summary, "qualities": qualities,
        "could_not_judge": [q["name"] for q in qualities if q["insufficient"]],
        "flags": _flags(conn, candidate_id),
        # Original details are shown only here, after scoring, so scoring stayed blind.
        "original": {"name": candidate["display_name"], "contact": candidate["contact"],
                     "resume": candidate["original_text"]},
        "transcript": [{"turn_no": t["turn_no"], "speaker": t["speaker"], "state": t["state"], "text": t["text"]}
                       for t in list_rows(conn, "interview_turns", candidate_id=candidate_id)],
        "decision": _latest_decision(conn, candidate_id),
        "decisions": list_rows(conn, "decisions", candidate_id=candidate_id),
    }


@router.post("/decision/{candidate_id}")
def record_decision(candidate_id: int, payload: dict = Body(...),
                    conn: sqlite3.Connection = Depends(get_db)) -> dict:
    """The human gate: record shortlist, ask_more or reject, and who decided.

    Input: {"decision": "shortlist"|"ask_more"|"reject", "by_human": "Name"}.
    Nothing else in the system rejects or shortlists anyone.
    """
    decision = payload.get("decision")
    by_human = str(payload.get("by_human") or "employer").strip()[:100]
    if decision not in DECISIONS:
        raise HTTPException(status_code=400, detail=f"decision must be one of: {', '.join(DECISIONS)}.")
    if get_row(conn, "candidates", candidate_id) is None:
        raise HTTPException(status_code=404, detail="Candidate not found.")
    insert_row(conn, "decisions", {"candidate_id": candidate_id, "decision": decision, "by_human": by_human})
    return {"candidate_id": candidate_id, "decision": decision, "by_human": by_human}


def _rescore(candidate_id: int) -> None:
    """Background job: run consistency and scoring again with its own connection."""
    conn = open_db()
    try:
        run_for_candidate(conn, candidate_id)
    finally:
        conn.close()


@router.post("/report/{role_id}/{candidate_id}/rescore")
def rescore(role_id: int, candidate_id: int, background: BackgroundTasks,
            conn: sqlite3.Connection = Depends(get_db)) -> dict:
    """Run consistency checks and scoring again (for example after a failure). Takes a minute."""
    candidate = _candidate_or_404(conn, role_id, candidate_id)
    if candidate["status"] == "in_progress":
        raise HTTPException(status_code=409, detail="The interview is not finished yet.")
    background.add_task(_rescore, candidate_id)
    return {"candidate_id": candidate_id, "status": "scoring"}


@router.post("/report/{role_id}/{candidate_id}/delete")
def delete_candidate(role_id: int, candidate_id: int, conn: sqlite3.Connection = Depends(get_db)) -> dict:
    """Delete a candidate and everything stored about them, on request."""
    _candidate_or_404(conn, role_id, candidate_id)
    delete_row(conn, "candidates", candidate_id)
    return {"deleted": True}
