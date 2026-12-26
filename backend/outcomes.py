# outcomes.py
# Compares the agent's scores with how hired people actually did. After an offer, a person records whether the
# hire went well, mixed or poorly. The report then shows how well the agent's ranking lined up with those outcomes.
# It exists because this is the only real proof that the scores mean something. It never changes a score or a decision.
import sqlite3
from backend import audit, scorecard, scoring, stages
from db.database import get_row, insert_row, list_rows, update_row

OUTCOMES = {"good": 2, "mixed": 1, "poor": 0}
MIN_HIRES = 5           # fewer scored hires than this is too few to read anything into
AGREES_FROM = 0.5       # rank correlation at or above this: the ranking lined up with outcomes
WEAK_FROM = 0.2         # between WEAK_FROM and AGREES_FROM: a weak link

NOTE = ("Only people who received an offer can appear here, so this cannot show whether people you did not hire "
        "would have done well. With a handful of hires it is a hint, not proof.")


class OutcomeError(Exception):
    """An outcome that cannot be recorded. kind: not_found, bad_input, conflict."""

    def __init__(self, kind: str, message: str):
        super().__init__(message)
        self.kind = kind


def record(conn: sqlite3.Connection, candidate_id: int, outcome: str, by_human: str = "employer") -> dict:
    """Record (or change) how a hire went: "good", "mixed" or "poor".
    Output: the saved row. Errors: OutcomeError not_found (no candidate), bad_input (unknown outcome),
    conflict (the candidate is not at the "offer" stage yet).
    """
    candidate = get_row(conn, "candidates", candidate_id)
    if candidate is None:
        raise OutcomeError("not_found", "Candidate not found.")
    if outcome not in OUTCOMES:
        raise OutcomeError("bad_input", f"outcome must be one of: {', '.join(OUTCOMES)}.")
    if stages.current_stage(conn, candidate) != "offer":
        raise OutcomeError("conflict", "An outcome can be recorded only after you marked an offer for this candidate.")
    label = (by_human or "employer").strip()[:100] or "employer"
    existing = next(iter(list_rows(conn, "candidate_outcomes", candidate_id=candidate_id)), None)
    if existing:
        update_row(conn, "candidate_outcomes", existing["id"], {"outcome": outcome, "by_human": label})
    else:
        insert_row(conn, "candidate_outcomes", {"candidate_id": candidate_id, "outcome": outcome, "by_human": label})
    audit.record(conn, actor="human", actor_label=label, action="outcome_recorded", role_id=candidate["role_id"],
                 candidate_id=candidate_id, output={"outcome": outcome})
    return next(iter(list_rows(conn, "candidate_outcomes", candidate_id=candidate_id)))


def _ranks(values: list[float]) -> list[float]:
    """Ranks starting at 1, with tied values sharing the average rank."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    start = 0
    while start < len(order):
        end = start
        while end + 1 < len(order) and values[order[end + 1]] == values[order[start]]:
            end += 1
        for position in range(start, end + 1):
            ranks[order[position]] = (start + end) / 2 + 1
        start = end + 1
    return ranks


def rank_correlation(xs: list[float], ys: list[float]) -> float | None:
    """Spearman rank correlation of two lists, from -1 to 1. None when it cannot be computed
    (fewer than 2 items, or one list has no variation)."""
    if len(xs) != len(ys) or len(xs) < 2:
        return None
    rx, ry = _ranks(xs), _ranks(ys)
    mean_x, mean_y = sum(rx) / len(rx), sum(ry) / len(ry)
    cov = sum((a - mean_x) * (b - mean_y) for a, b in zip(rx, ry))
    var_x = sum((a - mean_x) ** 2 for a in rx)
    var_y = sum((b - mean_y) ** 2 for b in ry)
    if var_x == 0 or var_y == 0:
        return None
    return round(cov / (var_x * var_y) ** 0.5, 2)


def report(conn: sqlite3.Connection, role_id: int) -> dict:
    """The agent's scores next to recorded outcomes for a role.
    Output: {hires:[{candidate_id,label,final_percent,outcome}], n_hires, n_compared, rank_correlation,
    mean_score_by_outcome, verdict (too_few|agrees|weak|does_not_agree), min_hires, note}.
    Hires without a score are listed but left out of the numbers.
    """
    plan = scorecard.load_plan(conn, role_id)
    weights = plan["scorecard"]["weights"] if plan and plan["scorecard"] else {}
    hires = []
    for candidate in list_rows(conn, "candidates", role_id=role_id):
        row = next(iter(list_rows(conn, "candidate_outcomes", candidate_id=candidate["id"])), None)
        if row is None:
            continue
        summary = scoring.summarize(list_rows(conn, "scores", candidate_id=candidate["id"]), weights)
        hires.append({"candidate_id": candidate["id"], "label": f"Candidate #{candidate['id']}",
                      "final_percent": summary["final_percent"], "outcome": row["outcome"]})
    compared = [h for h in hires if h["final_percent"] is not None]
    rho = rank_correlation([h["final_percent"] for h in compared], [OUTCOMES[h["outcome"]] for h in compared])
    means = {}
    for name in OUTCOMES:
        scores = [h["final_percent"] for h in compared if h["outcome"] == name]
        if scores:
            means[name] = round(sum(scores) / len(scores), 1)
    if len(compared) < MIN_HIRES or rho is None:
        verdict = "too_few"
    elif rho >= AGREES_FROM:
        verdict = "agrees"
    elif rho > WEAK_FROM:
        verdict = "weak"
    else:
        verdict = "does_not_agree"
    return {"role_id": role_id, "hires": hires, "n_hires": len(hires), "n_compared": len(compared),
            "rank_correlation": rho, "mean_score_by_outcome": means, "verdict": verdict,
            "min_hires": MIN_HIRES, "note": NOTE}
