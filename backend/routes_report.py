# routes_report.py
# Employer-side report routes: ranked candidate list, one candidate with all evidence and flags,
# the human decision gate, rescoring and data deletion.
# It exists so every score is shown with its reasons and the human always makes the final call.

import json
import sqlite3

from fastapi import APIRouter, BackgroundTasks, Body, Depends, HTTPException

from backend import (audit, background_check, documents, fairness, interview, messages, outcomes, realism, review,
                     scorecard, scoring, stages, verify_github, voluntary)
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


def _physical(conn: sqlite3.Connection, candidate: dict) -> dict | None:
    """Volunteered height and weight, shown only for a role with a physical requirement. Never scored."""
    role = get_row(conn, "roles", candidate["role_id"])
    profile = voluntary.get(conn, candidate["id"])
    if not role["physical_requirement"] or not profile:
        return None
    return {"requirement": role["physical_requirement"], "height_cm": profile["height_cm"], "weight_kg": profile["weight_kg"]}
def _open_review(conn: sqlite3.Connection, candidate_id: int) -> dict | None:
    """The candidate's open review item with reason codes as a list, or None."""
    item = review.open_item(conn, candidate_id)
    return review.parse(item) if item else None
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
            "decision": decision["decision"] if decision else None,
            "stage": (stage := stages.current_stage(conn, candidate)), "stage_label": stages.STAGE_LABELS[stage],
            "review_open": review.open_item(conn, candidate["id"]) is not None,
            "message_pending": messages.awaiting_message(conn, candidate["id"])})
    rows.sort(key=lambda r: scoring.rank_key(r))
    return {"role_id": role_id, "title": plan["title"], "candidates": rows,
            "unfinished": interview.unfinished(conn, role_id)}


def _require_fairness_on() -> None:
    if not fairness.enabled():
        raise HTTPException(status_code=404, detail="The fairness report is switched off (ENABLE_FAIRNESS).")


@router.get("/report/{role_id}/fairness")
def fairness_report(role_id: int, conn: sqlite3.Connection = Depends(get_db)) -> dict:
    """Aggregate statistics per quality (average, coverage, pass rate) with drift flags. 404 when the flag is off.
    Below 5 scored candidates only the count is returned. No candidate ids and no demographic data are involved.
    Declared before the candidate route so "fairness" is not read as a candidate id.
    """
    _require_fairness_on()
    _plan_or_404(conn, role_id)
    return fairness.report(conn, role_id)


@router.post("/report/{role_id}/fairness/snapshot")
def fairness_snapshot(role_id: int, payload: dict = Body(default={}), conn: sqlite3.Connection = Depends(get_db)) -> dict:
    """Save the current statistics so later reports can show drift. Input: optional {"by_human": "Name"}.
    Errors: 409 when fewer than 5 candidates are scored.
    """
    _require_fairness_on()
    _plan_or_404(conn, role_id)
    try:
        return fairness.save_snapshot(conn, role_id, str(payload.get("by_human") or "employer").strip()[:100])
    except ValueError as error:
        raise HTTPException(status_code=409, detail=str(error))


@router.get("/report/{role_id}/audit")
def audit_trail(role_id: int, candidate_id: int | None = None, conn: sqlite3.Connection = Depends(get_db)) -> dict:
    """The audit log of a role (newest first), optionally for one candidate id.
    Rows hold ids, scores and hashes only, and stay after a candidate deletes their data.
    Declared before the candidate route so "audit" is not read as a candidate id.
    """
    _plan_or_404(conn, role_id)
    return {"role_id": role_id, "entries": audit.list_entries(conn, role_id, candidate_id)}
@router.get("/report/{role_id}/reviews")
def review_queue(role_id: int, status: str = "open", conn: sqlite3.Connection = Depends(get_db)) -> dict:
    """The human review queue of a role. status: "open" (default), "closed" or "all".
    Each item lists why it was queued and the evidence trail (every quality with its score, reason, checker
    verdict and quotes). Closing happens only through POST /decision with a reason.
    """
    _plan_or_404(conn, role_id)
    if status not in ("open", "closed", "all"):
        raise HTTPException(status_code=400, detail="status must be open, closed or all.")
    items = []
    for item in list_rows(conn, "review_items", role_id=role_id):
        if status != "all" and item["status"] != status:
            continue
        report = candidate_report(role_id, item["candidate_id"], conn)
        items.append({**review.parse(item), "label": report["label"], "final_percent": report["final_percent"],
                      "coverage": report["coverage"], "confidence": report["confidence"],
                      "flags": report["flags"], "trail": report["qualities"]})
    return {"role_id": role_id, "threshold": review.threshold(), "items": items}
@router.get("/report/{role_id}/outcomes")
def outcome_report(role_id: int, conn: sqlite3.Connection = Depends(get_db)) -> dict:
    """The agent's scores next to how hires actually did, with a rank correlation and a verdict (see outcomes.report).
    Declared before the candidate route so "outcomes" is not read as a candidate id."""
    _plan_or_404(conn, role_id)
    return outcomes.report(conn, role_id)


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
                     "resume": candidate["original_text"], "github_url": candidate["github_url"]},
        "transcript": [{"turn_no": t["turn_no"], "speaker": t["speaker"], "state": t["state"], "text": t["text"]}
                       for t in list_rows(conn, "interview_turns", candidate_id=candidate_id)],
        # Only height and weight, and only when the role states a physical requirement. Age band and gender are
        # never shown here; they are counted in the fairness report only.
        "physical": _physical(conn, candidate),
        "language": realism.language_for_role(conn, role_id),
        "decision": _latest_decision(conn, candidate_id),
        "stage": (stage := stages.current_stage(conn, candidate)), "stage_label": stages.STAGE_LABELS[stage],
        "review": _open_review(conn, candidate_id),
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
    candidate = get_row(conn, "candidates", candidate_id)
    if candidate is None:
        raise HTTPException(status_code=404, detail="Candidate not found.")
    reason = str(payload.get("reason") or "").strip()
    pending = review.open_item(conn, candidate_id)
    if pending and not reason:
        raise HTTPException(status_code=400, detail="This candidate is in the review queue. Please write a short reason "
                                                    "for your decision.")
    if len(reason) > review.MAX_REASON_CHARS:
        raise HTTPException(status_code=400, detail=f"The reason must be under {review.MAX_REASON_CHARS} characters.")
    decision_id = insert_row(conn, "decisions", {"candidate_id": candidate_id, "decision": decision,
                                                 "by_human": by_human})
    closed = review.close_item(conn, candidate_id, decision_id, reason) if pending else None
    # The reason is free text, so only its hash goes into the audit log.
    audit.record(conn, actor="human", actor_label=by_human, action="decision", role_id=candidate["role_id"],
                 candidate_id=candidate_id,
                 output={"decision": decision, "decision_id": decision_id,
                         "review_id": closed["id"] if closed else None,
                         "reason_hash": audit.hash_value(reason) if reason else None})
    return {"candidate_id": candidate_id, "decision": decision, "by_human": by_human}


OUTCOME_STATUS = {"not_found": 404, "bad_input": 400, "conflict": 409}


@router.post("/report/{role_id}/close-abandoned")
def close_abandoned(role_id: int, background: BackgroundTasks, conn: sqlite3.Connection = Depends(get_db)) -> dict:
    """Close interviews that candidates left unfinished (past the time limit, at least one answer) and score them.
    Output: {"closed": [candidate ids]}. Scoring runs in the background. Nothing is decided about anyone.
    Declared before the candidate routes so "close-abandoned" is not read as a candidate id.
    """
    _plan_or_404(conn, role_id)
    closed = interview.close_abandoned(conn, role_id)
    for candidate_id in closed:
        background.add_task(_rescore, candidate_id)
    return {"closed": closed}


@router.post("/report/{role_id}/{candidate_id}/outcome")
def record_outcome(role_id: int, candidate_id: int, payload: dict = Body(...),
                   conn: sqlite3.Connection = Depends(get_db)) -> dict:
    """A person records how a hire went. Input: {"outcome": "good"|"mixed"|"poor", "by_human": "Name"}.
    Errors: 400 unknown outcome, 404 no candidate, 409 unless the candidate is at the "offer" stage."""
    _candidate_or_404(conn, role_id, candidate_id)
    try:
        row = outcomes.record(conn, candidate_id, str(payload.get("outcome", "")), str(payload.get("by_human") or "employer"))
    except outcomes.OutcomeError as error:
        raise HTTPException(status_code=OUTCOME_STATUS[error.kind], detail=str(error))
    return {"candidate_id": candidate_id, "outcome": row["outcome"]}


STAGE_STATUS = {"not_found": 404, "bad_input": 400, "conflict": 409}


@router.post("/report/{role_id}/{candidate_id}/stage")
def set_stage(role_id: int, candidate_id: int, payload: dict = Body(...), conn: sqlite3.Connection = Depends(get_db)) -> dict:
    """A person records that a shortlisted candidate reached "conversation" and then "offer".
    Input: {"stage": "conversation"|"offer", "by_human": "Name"}. Nothing is sent to the candidate.
    Errors: 400 unknown stage, 404 no candidate, 409 not shortlisted or steps out of order.
    """
    _candidate_or_404(conn, role_id, candidate_id)
    try:
        stage = stages.set_stage(conn, candidate_id, str(payload.get("stage", "")), str(payload.get("by_human") or "employer"))
    except stages.StageError as error:
        raise HTTPException(status_code=STAGE_STATUS[error.kind], detail=str(error))
    return {"candidate_id": candidate_id, "stage": stage, "stage_label": stages.STAGE_LABELS[stage]}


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
    # The log keeps the fact of the deletion (ids only), not the candidate's data.
    audit.record(conn, actor="human", actor_label="employer", action="data_deleted", role_id=role_id,
                 candidate_id=candidate_id, output={"deleted": True})
    return {"deleted": True}


def _verify(candidate_id: int) -> None:
    """Background job: read the GitHub profile again with its own connection."""
    conn = open_db()
    try:
        verify_github.verify_candidate(conn, candidate_id)
    finally:
        conn.close()


def _require_verification_on() -> None:
    if not verify_github.enabled():
        raise HTTPException(status_code=404, detail="GitHub verification is switched off (ENABLE_VERIFICATION).")


@router.get("/report/{role_id}/{candidate_id}/verification")
def verification(role_id: int, candidate_id: int, conn: sqlite3.Connection = Depends(get_db)) -> dict:
    """GitHub facts and claim labels (verified, claimed, unverified) for the employer only.
    Never used for scoring: the scorer cannot reach this table. 404 when the feature flag is off.
    Output: {"candidate_id", "github_url", "result": {status, checked_at, summary, claims} or null}.
    """
    _require_verification_on()
    candidate = _candidate_or_404(conn, role_id, candidate_id)
    return {"candidate_id": candidate_id, "github_url": candidate["github_url"],
            "result": verify_github.get_verification(conn, candidate_id)}


@router.post("/report/{role_id}/{candidate_id}/verification")
def run_verification(role_id: int, candidate_id: int, background: BackgroundTasks,
                     conn: sqlite3.Connection = Depends(get_db)) -> dict:
    """Read the candidate's public GitHub profile again (for example after a rate limit). Runs in the background."""
    _require_verification_on()
    candidate = _candidate_or_404(conn, role_id, candidate_id)
    if not candidate["github_url"]:
        raise HTTPException(status_code=409, detail="This candidate did not give a GitHub link.")
    background.add_task(_verify, candidate_id)
    return {"candidate_id": candidate_id, "status": "checking"}


@router.get("/report/{role_id}/{candidate_id}/documents")
def candidate_documents(role_id: int, candidate_id: int, conn: sqlite3.Connection = Depends(get_db)) -> dict:
    """Details read from the degree or certificate pictures the candidate chose to upload (employer only, never scored).
    Each item: doc_type, credential, issuer, year, readable, claim_match (found_in_resume, not_in_resume or unclear).
    "not_in_resume" only means the resume does not use those words. 404 when ENABLE_DOCUMENTS is off.
    """
    if not documents.enabled():
        raise HTTPException(status_code=404, detail="Document reading is switched off (ENABLE_DOCUMENTS).")
    _candidate_or_404(conn, role_id, candidate_id)
    return {"candidate_id": candidate_id, "documents": documents.list_documents(conn, candidate_id)}


BACKGROUND_STATUS = {"not_found": 404, "not_shortlisted": 409, "exists": 409, "bad_state": 409, "bad_input": 400}


def _background_on() -> None:
    if not background_check.enabled():
        raise HTTPException(status_code=404, detail="Background checks are switched off (ENABLE_BACKGROUND_CHECK).")


def _background_error(error: background_check.BackgroundError) -> HTTPException:
    return HTTPException(status_code=BACKGROUND_STATUS.get(error.kind, 503), detail=str(error))


@router.get("/report/{role_id}/{candidate_id}/background-check")
def background_status(role_id: int, candidate_id: int, conn: sqlite3.Connection = Depends(get_db)) -> dict:
    """The status of the candidate's background check: requested, declined, pending, clear, needs_review or failed (or null).
    A result is information for a person. It never changes a score and never rejects anyone.
    """
    _background_on()
    _candidate_or_404(conn, role_id, candidate_id)
    return {"candidate_id": candidate_id, "check": background_check.current(conn, candidate_id)}


@router.post("/report/{role_id}/{candidate_id}/background-check")
def request_background_check(role_id: int, candidate_id: int, payload: dict = Body(default={}),
                             conn: sqlite3.Connection = Depends(get_db)) -> dict:
    """Ask for a background check. Input: optional {"by_human": "Name"}. The candidate is asked next and nothing runs
    until they agree. Errors: 409 unless the latest decision is "shortlist", or if a check already exists.
    """
    _background_on()
    _candidate_or_404(conn, role_id, candidate_id)
    try:
        check = background_check.request_check(conn, candidate_id, str(payload.get("by_human") or "employer"))
    except background_check.BackgroundError as error:
        raise _background_error(error)
    return {"candidate_id": candidate_id, "check": check}


@router.post("/report/{role_id}/{candidate_id}/background-check/refresh")
def refresh_background_check(role_id: int, candidate_id: int, conn: sqlite3.Connection = Depends(get_db)) -> dict:
    """Ask the provider for the latest result of a check the candidate agreed to."""
    _background_on()
    _candidate_or_404(conn, role_id, candidate_id)
    try:
        check = background_check.refresh(conn, candidate_id)
    except background_check.BackgroundError as error:
        raise _background_error(error)
    return {"candidate_id": candidate_id, "check": check}
