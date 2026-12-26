# calibration.py
# Employer calibration: the employer scores a few sample answers, the scorer scores the same answers,
# and the gap between the two is shown. It exists so a role's scoring can be compared with a human
# hiring manager's judgement before real candidates arrive. It never changes any real candidate's score.
import sqlite3
from backend import audit, references, scorecard
from backend.qualities import CANDIDATE_QUALITIES
from backend.redaction import redact
from backend.scoring import run_scorer
from db.database import delete_row, get_row, insert_row, list_rows, update_row

MAX_SAMPLES = 10          # per role, to keep the number of LLM calls small
MIN_FOR_VERDICT = 3       # fewer scored samples than this is too little to judge
MAX_ANSWER_CHARS = 3000
CLOSE_GAP = 0.5           # average gap (points of 5) that counts as "close"
FAR_GAP = 1.0             # average gap above this counts as "far"

NOTE = ("This compares the agent with one person's scores on a few samples. It does not show whether that "
        "person's scoring is fair. The checker step is not part of this comparison.")


class CalibrationError(Exception):
    """A calibration request that cannot be done. kind: not_found, bad_input, conflict."""

    def __init__(self, kind: str, message: str):
        super().__init__(message)
        self.kind = kind


def _half(value) -> float:
    """Validate a human score: a number from 0 to 5 in steps of 0.5. Raises CalibrationError otherwise."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise CalibrationError("bad_input", "The score must be a number from 0 to 5.")
    if not 0 <= number <= 5 or (number * 2) % 1 != 0:
        raise CalibrationError("bad_input", "The score must be from 0 to 5, in steps of 0.5.")
    return number


def add_sample(conn: sqlite3.Connection, role_id: int, quality: str, answer: str, human_score) -> dict:
    """Save one sample answer with the employer's own score.
    Input: role id, quality key, the answer text (no names please; it is redacted anyway), score 0-5.
    Output: the saved row. Errors: CalibrationError (not_found: role; bad_input: quality, text, score;
    conflict: too many samples).
    """
    if get_row(conn, "roles", role_id) is None:
        raise CalibrationError("not_found", "Role not found.")
    if quality not in CANDIDATE_QUALITIES:
        raise CalibrationError("bad_input", "Unknown quality.")
    text = (answer or "").strip()
    if not text:
        raise CalibrationError("bad_input", "The sample answer is empty.")
    if len(text) > MAX_ANSWER_CHARS:
        raise CalibrationError("bad_input", f"The sample answer is too long (max {MAX_ANSWER_CHARS} characters).")
    score = _half(human_score)
    if len(list_rows(conn, "calibration_samples", role_id=role_id)) >= MAX_SAMPLES:
        raise CalibrationError("conflict", f"A role can have at most {MAX_SAMPLES} samples.")
    # Same blind rule as real candidates: the scorer only sees redacted text.
    cleaned = redact(text, first_line_name=False).text
    sample_id = insert_row(conn, "calibration_samples", {
        "role_id": role_id, "quality": quality, "answer_text": cleaned, "human_score": score})
    return get_row(conn, "calibration_samples", sample_id)


def delete_sample(conn: sqlite3.Connection, sample_id: int) -> None:
    """Delete one sample. Errors: CalibrationError not_found."""
    if not delete_row(conn, "calibration_samples", sample_id):
        raise CalibrationError("not_found", "Sample not found.")


def run_calibration(conn: sqlite3.Connection, role_id: int) -> dict:
    """Score every sample with the scorer and save the agent's score and reason.
    Output: the same dict as report(). Samples are saved one by one, so an LLM failure (LLMError) keeps
    the ones already done. Errors: CalibrationError (conflict: no samples, or no scorecard yet).
    """
    samples = list_rows(conn, "calibration_samples", role_id=role_id)
    if not samples:
        raise CalibrationError("conflict", "Add at least one sample answer first.")
    plan = scorecard.load_plan(conn, role_id)
    if plan is None:
        raise CalibrationError("not_found", "Role not found.")
    if plan["scorecard"] is None:
        raise CalibrationError("conflict", "Generate the scorecard first; the scorer needs it.")
    plan["references"] = references.by_quality(conn, role_id)  # the same yardstick the real scoring uses
    for sample in samples:
        row = {"id": sample["id"], "quote": sample["answer_text"], "turn_no": 1, "strength": "medium"}
        items = run_scorer(plan, plan["title"], {sample["quality"]: [row]})
        item = items[0] if items else None
        update_row(conn, "calibration_samples", sample["id"], {
            "agent_score": item.score if item and item.score is not None else None,
            "agent_reason": (item.reason.strip() if item else "") or "Not enough evidence",
            "scored": 1})
    result = report(conn, role_id)
    audit.record(conn, actor="agent", action="calibration_run", role_id=role_id, prompts=("score",),
                 inputs=[[s["id"], s["quality"], s["human_score"]] for s in samples],
                 output={"samples": result["n_samples"], "compared": result["n_compared"],
                         "mean_abs_gap": result["mean_abs_gap"] or 0})
    return result


def report(conn: sqlite3.Connection, role_id: int) -> dict:
    """The samples and the gap between the employer's scores and the agent's.
    Output: {samples, n_samples, n_compared, mean_abs_gap, mean_signed_gap (agent minus human), within_half,
    by_quality, verdict (too_few|close|some_gap|far), note}. Samples where the agent gave no score
    (not enough evidence) are listed but left out of the gap numbers.
    """
    samples = list_rows(conn, "calibration_samples", role_id=role_id)
    out = []
    for s in samples:
        gap = None
        if s["scored"] and s["agent_score"] is not None:
            gap = round(s["agent_score"] - s["human_score"], 2)
        out.append({"id": s["id"], "quality": s["quality"], "answer": s["answer_text"],
                    "human_score": s["human_score"], "agent_score": s["agent_score"],
                    "agent_reason": s["agent_reason"], "scored": bool(s["scored"]), "gap": gap})
    compared = [s for s in out if s["gap"] is not None]
    by_quality: dict[str, dict] = {}
    for s in compared:
        entry = by_quality.setdefault(s["quality"], {"n": 0, "_abs": 0.0, "_signed": 0.0})
        entry["n"] += 1
        entry["_abs"] += abs(s["gap"])
        entry["_signed"] += s["gap"]
    by_quality = {q: {"n": e["n"], "mean_abs_gap": round(e["_abs"] / e["n"], 2),
                      "mean_signed_gap": round(e["_signed"] / e["n"], 2)} for q, e in by_quality.items()}
    mean_abs = round(sum(abs(s["gap"]) for s in compared) / len(compared), 2) if compared else None
    mean_signed = round(sum(s["gap"] for s in compared) / len(compared), 2) if compared else None
    if len(compared) < MIN_FOR_VERDICT:
        verdict = "too_few"
    elif mean_abs <= CLOSE_GAP:
        verdict = "close"
    elif mean_abs <= FAR_GAP:
        verdict = "some_gap"
    else:
        verdict = "far"
    return {"role_id": role_id, "samples": out, "n_samples": len(out), "n_compared": len(compared),
            "min_for_verdict": MIN_FOR_VERDICT, "mean_abs_gap": mean_abs, "mean_signed_gap": mean_signed,
            "within_half": sum(1 for s in compared if abs(s["gap"]) <= CLOSE_GAP),
            "by_quality": by_quality, "verdict": verdict, "note": NOTE,
            "references": references.list_for_role(conn, role_id)}
