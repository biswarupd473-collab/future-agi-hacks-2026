# review.py
# The human review queue: after scoring, a candidate who needs a closer look gets an open review item.
# An item closes only when a person records a decision with a written reason. Nothing here rejects anyone.
# It exists so low scores, low confidence and checker rejections always reach a person.
import json
import os
import sqlite3
from datetime import datetime, timezone

from backend import audit, realism, scorecard, scoring
from db.database import get_row, insert_row, list_rows, update_row

DEFAULT_THRESHOLD = 2.5  # out of 5; the final weighted score below this opens a review
MAX_REASON_CHARS = 500


def threshold() -> float:
    """Final-score limit from REVIEW_SCORE_THRESHOLD (0-5). A missing or invalid value gives the default."""
    try:
        value = float(os.environ.get("REVIEW_SCORE_THRESHOLD", DEFAULT_THRESHOLD))
    except ValueError:
        return DEFAULT_THRESHOLD
    return value if 0 <= value <= 5 else DEFAULT_THRESHOLD


UNANSWERED_REVIEW_FROM = 1  # this many unanswered questions (or more) open a review item


def review_reasons(scores: list[dict], summary: dict, limit: float, must_haves: list[str] | None = None,
                   unanswered: int = 0) -> list[str]:
    """Why a candidate needs a person to look, as short identifier-like codes.
    Input: score rows, the summary from scoring.summarize, the final-score limit, and the role's must-have qualities.
    Output: codes such as "low_final", "no_score", "low_confidence:skill", "checker_rejected:calm",
    "must_have_missing:skill" (no score for a must-have quality) and "must_have_low:skill" (score under the limit).
    A must-have only asks a person to look. It never rejects anyone.
    "unanswered:<n>" appears when the candidate left n questions unanswered (skipped, or silent twice). That is the
    candidate's own miss, so it is shown to a person. A network or provider error never counts as unanswered.
    """
    reasons = []
    if summary["final"] is None:
        reasons.append("no_score")
    elif summary["final"] < limit:
        reasons.append("low_final")
    for row in scores:
        if row["checker_status"] == "rejected":
            reasons.append(f"checker_rejected:{row['quality']}")
        elif row["score"] is not None and row["confidence"] == "low":
            reasons.append(f"low_confidence:{row['quality']}")
    if unanswered >= UNANSWERED_REVIEW_FROM:
        reasons.append(f"unanswered:{unanswered}")
    by_quality = {row["quality"]: row for row in scores}
    for quality in must_haves or []:
        row = by_quality.get(quality)
        if row is None or row["score"] is None:
            reasons.append(f"must_have_missing:{quality}")
        elif row["score"] < limit:
            reasons.append(f"must_have_low:{quality}")
    return reasons


def open_item(conn: sqlite3.Connection, candidate_id: int) -> dict | None:
    """The open review item of a candidate, or None."""
    items = [i for i in list_rows(conn, "review_items", candidate_id=candidate_id) if i["status"] == "open"]
    return items[-1] if items else None


def evaluate(conn: sqlite3.Connection, candidate_id: int) -> dict | None:
    """Open or refresh the review item after scoring.
    Output: the open item, or None when the candidate needs no review (or a person already decided).
    An open item is kept (its reasons are refreshed) even if a rescore no longer finds reasons, because
    only a person may close it. A candidate who already has a decision is not queued again.
    """
    candidate = get_row(conn, "candidates", candidate_id)
    plan = scorecard.load_plan(conn, candidate["role_id"])
    weights = plan["scorecard"]["weights"] if plan and plan["scorecard"] else {}
    scores = list_rows(conn, "scores", candidate_id=candidate_id)
    reasons = review_reasons(scores, scoring.summarize(scores, weights), threshold(),
                             realism.must_have_qualities(conn, candidate["role_id"]),
                             len([f for f in list_rows(conn, "flags", candidate_id=candidate_id) if f["type"] == "no_answer"]))
    existing = open_item(conn, candidate_id)
    if existing:
        update_row(conn, "review_items", existing["id"], {"reasons_json": json.dumps(reasons)})
        return open_item(conn, candidate_id)
    if not reasons or list_rows(conn, "decisions", candidate_id=candidate_id):
        return None
    item_id = insert_row(conn, "review_items", {
        "role_id": candidate["role_id"], "candidate_id": candidate_id, "reasons_json": json.dumps(reasons)})
    audit.record(conn, actor="agent", action="review_opened", role_id=candidate["role_id"],
                 candidate_id=candidate_id, output={"review_id": item_id, "reasons": reasons})
    return get_row(conn, "review_items", item_id)


def close_item(conn: sqlite3.Connection, candidate_id: int, decision_id: int, reason: str) -> dict | None:
    """Close the candidate's open item after a person's decision. Returns the closed item, or None if none was open."""
    item = open_item(conn, candidate_id)
    if item is None:
        return None
    update_row(conn, "review_items", item["id"], {
        "status": "closed", "decision_id": decision_id, "close_reason": reason.strip()[:MAX_REASON_CHARS],
        "closed_at": datetime.now(timezone.utc).isoformat()})
    return get_row(conn, "review_items", item["id"])


def parse(item: dict) -> dict:
    """An item row with its reason codes as a list."""
    return {**{k: v for k, v in item.items() if k != "reasons_json"}, "reasons": json.loads(item["reasons_json"])}
