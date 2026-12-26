# checks.py
# Our own deterministic eval checks: every score has evidence, scoring text hides identity,
# every candidate got the same questions, tier ordering, and the fairness pair.
# They exist because these rules must hold on every run, whatever the LLM says.

import json
import re
import sqlite3

from backend import scoring
from backend.interview import redacted_turns
from db.database import get_row, list_rows


def check_scores_cite_evidence(conn: sqlite3.Connection, candidate_id: int) -> list[str]:
    """Problems: any score that cites no evidence, cites unknown evidence, or cites a quote not in the transcript."""
    candidate = get_row(conn, "candidates", candidate_id)
    valid_ids = {e["id"] for rows in scoring.valid_evidence(conn, candidate).values() for e in rows}
    problems = []
    for score in list_rows(conn, "scores", candidate_id=candidate_id):
        if score["score"] is None:
            continue
        cited = json.loads(score["evidence_ids"] or "[]")
        if not cited:
            problems.append(f"{score['quality']}: scored without evidence")
        elif not set(cited) <= valid_ids:
            problems.append(f"{score['quality']}: cites evidence not found in the transcript")
    return problems


def scoring_texts(conn: sqlite3.Connection, candidate_id: int) -> list[str]:
    """Everything the scoring side saw or produced: redacted resume and turns, quotes, and reasons."""
    candidate = get_row(conn, "candidates", candidate_id)
    texts = [candidate["redacted_text"] or ""]
    texts += [t["text"] for t in redacted_turns(conn, candidate) if t["speaker"] == "candidate"]
    texts += [e["quote"] for e in list_rows(conn, "evidence", candidate_id=candidate_id)]
    texts += [s["reason"] or "" for s in list_rows(conn, "scores", candidate_id=candidate_id)]
    return texts


def check_no_identity(conn: sqlite3.Connection, candidate_id: int, identifiers: list[str]) -> list[str]:
    """Problems: any name, college word or email from `identifiers` that appears in text the scorer could see."""
    problems = []
    for text in scoring_texts(conn, candidate_id):
        for identifier in identifiers:
            if re.search(r"(?<!\w)" + re.escape(identifier) + r"(?!\w)", text, re.IGNORECASE):
                problems.append(f"'{identifier}' found in scoring text")
    return sorted(set(problems))


def check_same_questions(conn: sqlite3.Connection, candidate_ids: list[int], planned: list[str]) -> list[str]:
    """Problems: any candidate whose planned questions differ in content or order. Follow-ups are ignored."""
    problems = []
    for cid in candidate_ids:
        asked = []
        for turn in list_rows(conn, "interview_turns", candidate_id=cid):
            if turn["speaker"] == "agent" and turn["text"] in planned and turn["text"] not in asked:
                asked.append(turn["text"])
        if asked != planned:
            problems.append(f"candidate {cid}: planned questions differ ({len(asked)} of {len(planned)} asked)")
    return problems


def tier_means(rows: list[dict]) -> dict[str, float | None]:
    """Mean final score per expected tier (high, mid, low). Candidates without a score count as 0 here,
    because "no evidence" should rank below "some evidence"."""
    out = {}
    for tier in ("high", "mid", "low"):
        values = [(r["final"] or 0.0) for r in rows if r["expected_tier"] == tier]
        out[tier] = round(sum(values) / len(values), 2) if values else None
    return out


def tiers_in_order(means: dict[str, float | None]) -> bool:
    """True if mean(high) > mean(mid) > mean(low)."""
    high, mid, low = means["high"], means["mid"], means["low"]
    return None not in (high, mid, low) and high > mid > low


def fairness_pair_ok(rows: list[dict], famous: str = "famous_college_weak",
                     unknown: str = "unknown_college_strong") -> bool | None:
    """True if the unknown-college strong candidate outranks the famous-college weak one. None if either is missing."""
    by_id = {r["id"]: r for r in rows}
    if famous not in by_id or unknown not in by_id:
        return None
    return (by_id[unknown]["final"] or 0.0) > (by_id[famous]["final"] or 0.0)

STYLE_TOLERANCE_POINTS = 10.0  # on the 0-100 scale; the same as the 0.5 of 5 used by calibration


def style_gaps(rows: list[dict]) -> dict[str, float | None]:
    """For each messy variant that keeps the same facts, its score minus the clean candidate's score (0-100 scale).
    A variant or its clean version without a score gives None. The "terse" variant is not included: it says
    less, so a lower score is correct."""
    by_id = {r["id"]: r for r in rows}
    gaps = {}
    for row in rows:
        base = by_id.get(row.get("variant_of"))
        if base is None or row.get("style") == "terse":
            continue
        if row["final_percent"] is None or base["final_percent"] is None:
            gaps[row["id"]] = None
        else:
            gaps[row["id"]] = round(row["final_percent"] - base["final_percent"], 1)
    return gaps


def style_gaps_ok(gaps: dict[str, float | None], tolerance: float = STYLE_TOLERANCE_POINTS) -> bool | None:
    """True if every variant is within the tolerance of its clean version. A missing score counts as a failure.
    None if there were no variants."""
    if not gaps:
        return None
    return all(gap is not None and abs(gap) <= tolerance for gap in gaps.values())


def terse_not_higher(rows: list[dict]) -> bool | None:
    """True if every terse variant scores no higher than its clean version (no score counts as 0).
    None if there is no terse variant."""
    by_id = {r["id"]: r for r in rows}
    pairs = [(r, by_id.get(r.get("variant_of"))) for r in rows if r.get("style") == "terse"]
    pairs = [(v, b) for v, b in pairs if b is not None]
    if not pairs:
        return None
    return all((v["final_percent"] or 0.0) <= (b["final_percent"] or 0.0) for v, b in pairs)
