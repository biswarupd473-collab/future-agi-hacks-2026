# scoring.py
# Turns the Evidence Ledger into scores: a SCORER call, then a separate CHECKER call that rejects or
# fixes scores the evidence does not support. Also computes the weighted final score and coverage.
# It exists so every score is backed by real quotes and "INSUFFICIENT EVIDENCE" is an honest answer.

import json
import re
import sqlite3
from typing import Literal

from pydantic import BaseModel, field_validator

from backend import audit, realism, references, scorecard
from backend.interview import redacted_turns
from backend.llm import call_llm_json, load_prompt
from backend.qualities import CANDIDATE_QUALITIES, QUALITIES
from backend.textutil import quote_in
from backend.tracing import traced_step
from db.database import get_row, insert_row, list_rows

INSUFFICIENT = "INSUFFICIENT EVIDENCE"
CONFIDENCE_VALUE = {"low": 1, "medium": 2, "high": 3}
CONFIDENCE_LABEL = {1: "low", 2: "medium", 3: "high"}


class ScoreItem(BaseModel):
    """One quality as the scorer returned it."""
    quality: str
    score: float | None = None
    confidence: Literal["high", "medium", "low"] | None = None
    reason: str = ""
    evidence_ids: list[int] = []

    @field_validator("score", mode="before")
    @classmethod
    def read_score(cls, value):
        """Accept text such as "INSUFFICIENT EVIDENCE" or "n/a" as "no score"."""
        if isinstance(value, str):
            try:
                return float(value)
            except ValueError:
                return None
        return value


class ScoreResult(BaseModel):
    """What the scorer returns."""
    scores: list[ScoreItem] = []


class CheckItem(BaseModel):
    """The checker's verdict on one score."""
    quality: str
    verdict: Literal["supported", "adjust", "unsupported"]
    suggested_score: float | None = None
    note: str = ""


class CheckResult(BaseModel):
    """What the checker returns."""
    checks: list[CheckItem] = []


# ---------- helpers ----------

def valid_evidence(conn: sqlite3.Connection, candidate: dict) -> dict[str, list[dict]]:
    """Evidence rows grouped by quality, keeping only quotes that really appear in the candidate's turn.

    A row whose quote is not in the (redacted) transcript is ignored, so invented evidence can
    never reach the scorer.
    """
    said = {t["turn_no"]: t["text"] for t in redacted_turns(conn, candidate) if t["speaker"] == "candidate"}
    grouped: dict[str, list[dict]] = {q: [] for q in CANDIDATE_QUALITIES}
    for row in list_rows(conn, "evidence", candidate_id=candidate["id"]):
        if row["quality"] in grouped and quote_in(said.get(row["turn_no"], ""), row["quote"]):
            grouped[row["quality"]].append(row)
    return grouped


def cap_confidence(confidence: str | None, evidence: list[dict]) -> str:
    """Never let confidence be higher than the evidence allows.

    Only weak quotes: low. A single quote: at most medium. Fewer than three quotes: at most medium.
    """
    value = CONFIDENCE_VALUE.get(confidence or "low", 1)
    if all(e["strength"] == "weak" for e in evidence):
        value = min(value, 1)
    elif len(evidence) < 3:
        value = min(value, 2)
    return CONFIDENCE_LABEL[value]


def _half_steps(score: float | None) -> float | None:
    """Keep a score within 0-5 and round to the nearest half point. None stays None."""
    if score is None:
        return None
    return round(min(5.0, max(0.0, score)) * 2) / 2


def _insufficient(quality: str, why: str) -> dict:
    return {"quality": quality, "score": None, "confidence": None, "reason": why,
            "evidence_ids": [], "checker_status": "n/a", "checker_note": ""}


# ---------- scorer and checker ----------

def run_scorer(plan: dict, title: str, evidence: dict[str, list[dict]]) -> list[ScoreItem]:
    """Ask the scorer for a score for each quality that has evidence, one quality per call.

    One call per quality means the scorer can only see that quality's quotes. When all qualities were
    sent together, the evals showed reasons that mixed in quotes from other qualities.
    """
    card = plan["scorecard"]
    items = []
    for quality, rows in evidence.items():
        if not rows:
            continue
        payload = {"role": title, "qualities": {quality: {
            "good_evidence": card["qualities"][quality]["good_evidence"],
            "evidence": [{"id": e["id"], "quote": e["quote"], "turn": e["turn_no"], "strength": e["strength"]}
                         for e in rows]}}}
        if plan.get("language"):
            payload["answer_language"] = plan["language"]
        # The employer's own strong and weak examples (if saved) set the standard for this quality.
        examples = plan.get("references", {}).get(quality)
        if examples:
            payload["qualities"][quality]["reference_examples"] = examples
        with traced_step("scorer", quality=quality):
            result = call_llm_json(load_prompt("score"),
                                   [{"role": "user", "content": json.dumps(payload, ensure_ascii=False)}],
                                   ScoreResult, timeout=120)
        items += [s for s in result.scores if s.quality == quality][:1]
    return items


def run_checker(scored: list[dict], evidence: dict[str, list[dict]]) -> dict[str, CheckItem]:
    """Ask a separate call to verify each score against the quotes it cites."""
    by_id = {e["id"]: e for rows in evidence.values() for e in rows}
    payload = {"scores": [{
        "quality": s["quality"], "score": s["score"], "reason": s["reason"],
        "evidence": [{"id": i, "quote": by_id[i]["quote"], "strength": by_id[i]["strength"]}
                     for i in s["evidence_ids"]]} for s in scored]}
    with traced_step("checker", scores=len(scored)):
        result = call_llm_json(load_prompt("check"),
                               [{"role": "user", "content": json.dumps(payload, ensure_ascii=False)}],
                               CheckResult, timeout=120)
    return {c.quality: c for c in result.checks}


def score_candidate(conn: sqlite3.Connection, candidate_id: int) -> list[dict]:
    """Score every candidate quality from the ledger, check the scores, and save them.

    Output: the saved score rows as dicts. Qualities without valid evidence get score None
    ("INSUFFICIENT EVIDENCE"), never 0. Nothing is saved if the LLM fails (LLMError is raised),
    so an earlier set of scores is never replaced by a half-finished one.
    """
    candidate = get_row(conn, "candidates", candidate_id)
    plan = scorecard.load_plan(conn, candidate["role_id"])
    plan["references"] = references.by_quality(conn, candidate["role_id"])
    plan["language"] = realism.language_for_role(conn, candidate["role_id"])
    evidence = valid_evidence(conn, candidate)

    results = {q: _insufficient(q, "No evidence was collected for this quality.")
               for q in CANDIDATE_QUALITIES}
    if any(evidence.values()):
        returned = {s.quality: s for s in run_scorer(plan, plan["title"], evidence)}
        scored = []
        for quality, rows in evidence.items():
            if not rows:
                continue
            item = returned.get(quality)
            allowed = {e["id"] for e in rows}
            cited = [i for i in (item.evidence_ids if item else []) if i in allowed]
            # Rule: a score must cite real evidence of that quality, otherwise it is "insufficient".
            if item is None or item.score is None or not cited or not item.reason.strip():
                results[quality] = _insufficient(quality, "Not enough evidence to give a score.")
                continue
            # Rule: the explanation may only point to this quality's own evidence ([#12] style).
            if {int(n) for n in re.findall(r"#(\d+)", item.reason)} - allowed:
                results[quality] = _insufficient(
                    quality, "Not enough evidence: the first explanation referred to evidence that does not belong to this quality.")
                continue
            used = [e for e in rows if e["id"] in cited]
            results[quality] = {
                "quality": quality, "score": _half_steps(item.score),
                "confidence": cap_confidence(item.confidence, used), "reason": item.reason.strip(),
                "evidence_ids": cited, "checker_status": "unchecked", "checker_note": ""}
            scored.append(results[quality])
        if scored:
            _apply_checks(scored, run_checker(scored, evidence))

    conn.execute("DELETE FROM scores WHERE candidate_id = ?", (candidate_id,))
    saved = []
    for quality in CANDIDATE_QUALITIES:
        row = results[quality]
        insert_row(conn, "scores", {
            "candidate_id": candidate_id, "quality": quality, "score": row["score"],
            "confidence": row["confidence"], "reason": row["reason"], "checker_status": row["checker_status"],
            "evidence_ids": json.dumps(row["evidence_ids"]), "checker_note": row["checker_note"]})
        saved.append(row)
    audit.record(
        conn, actor="agent", action="score", role_id=candidate["role_id"], candidate_id=candidate_id,
        prompts=("score", "check"),
        inputs={**{q: [[e["id"], e["quote"], e["strength"]] for e in rows] for q, rows in evidence.items()},
                "reference_examples": plan["references"]},
        output={"scores": [{"quality": r["quality"], "score": r["score"], "confidence": r["confidence"],
                            "checker": r["checker_status"], "evidence_ids": r["evidence_ids"]} for r in saved]})
    return saved


def _apply_checks(scored: list[dict], checks: dict[str, CheckItem]) -> None:
    """Apply the checker's verdicts in place: approve, adjust the score, or reject it."""
    for row in scored:
        check = checks.get(row["quality"])
        if check is None:
            # The checker said nothing about this score: keep it, but mark it and lower confidence.
            row.update(checker_status="unchecked", confidence="low", checker_note="The checker gave no verdict.")
        elif check.verdict == "supported":
            row.update(checker_status="approved", checker_note=check.note)
        elif check.verdict == "adjust" and check.suggested_score is not None:
            row.update(score=_half_steps(check.suggested_score), checker_status="adjusted",
                       checker_note=check.note)
        else:
            row.update(score=None, confidence=None, checker_status="rejected",
                       reason="Not enough evidence: the checker rejected the first score. " + check.note,
                       checker_note=check.note)


# ---------- final score, coverage, ranking ----------

def summarize(scores: list[dict], weights: dict[str, float]) -> dict:
    """Weighted final score over qualities that have a score, plus coverage and average confidence.

    Input: score rows (quality, score, confidence) and the scorecard weights (percent).
    Output: {"final": 0-5 or None, "final_percent": 0-100 or None, "coverage": 0-1, "confidence": label or None}.
    Qualities with no score are left out, not counted as 0. "clear_need" is excluded because the employer's
    approval covers it; the other weights are re-scaled.
    """
    used = {q: weights.get(q, 0.0) for q in CANDIDATE_QUALITIES}
    total = sum(used.values())
    scored = [s for s in scores if s["score"] is not None and used.get(s["quality"], 0) > 0]
    covered = sum(used[s["quality"]] for s in scored)
    if not total or not covered:
        return {"final": None, "final_percent": None, "coverage": 0.0, "confidence": None}
    final = sum(used[s["quality"]] * s["score"] for s in scored) / covered
    confidence = sum(used[s["quality"]] * CONFIDENCE_VALUE.get(s["confidence"] or "low", 1) for s in scored) / covered
    return {"final": round(final, 2), "final_percent": round(final * 20, 1),
            "coverage": round(covered / total, 2), "confidence": CONFIDENCE_LABEL[round(confidence)],
            "confidence_value": round(confidence, 2)}


def rank_key(summary: dict) -> tuple:
    """Sort key: higher final first, ties broken by confidence then coverage. No score sorts last."""
    if summary["final"] is None:
        return (1, 0, 0, 0)
    return (0, -summary["final"], -summary.get("confidence_value", 0), -summary["coverage"])
