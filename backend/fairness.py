# fairness.py
# Aggregate score statistics per role: average score, coverage and pass rate per quality, with drift flags against
# the role's own average and against the last saved snapshot. Nothing is shown below 5 candidates, and no
# demographic data is collected or used. Off unless ENABLE_FAIRNESS is set.
# It exists so an employer can notice when one quality's questions or scoring behave oddly, without profiling any person.
import json
import os
import sqlite3

from backend import audit, scorecard, scoring, voluntary
from backend.qualities import CANDIDATE_QUALITIES, QUALITIES
from db.database import insert_row, list_rows

MIN_CANDIDATES = 5          # smaller samples are noise, and could point at one person
PASS_SCORE = 3.0            # a score of 3 out of 5 or more counts as a pass (an assumption; shown on the page)
ROLE_DRIFT = 0.75           # points out of 5 away from the average of the other qualities
SNAPSHOT_AVG_DRIFT = 0.5    # points out of 5 away from the last snapshot
SNAPSHOT_RATE_DRIFT = 0.2   # 20 percentage points, for coverage and pass rate
MIN_COHORT = 10             # a group needs this many scored candidates before any number about it is shown
COHORT_GAP = 0.5            # points out of 5 between a group and the other shown groups
FOUR_FIFTHS = 0.8           # a group's pass rate under 80% of the best group's rate is flagged (the "four-fifths rule")


def enabled() -> bool:
    """True when ENABLE_FAIRNESS is 1, true, yes or on."""
    return os.environ.get("ENABLE_FAIRNESS", "").strip().lower() in ("1", "true", "yes", "on")


def _rate(part: int, whole: int) -> float:
    return round(part / whole, 2)


def compute_stats(conn: sqlite3.Connection, role_id: int) -> dict:
    """Aggregate numbers for one role, from scored candidates only.
    Output: {"n", "enough", "min", "pass_score", "qualities": [...], "overall": {...} or None}.
    Below MIN_CANDIDATES scored candidates nothing but the count is returned. A quality with fewer than MIN_CANDIDATES
    scores is listed as hidden, because its average would describe too few people.
    Each shown quality has: quality, name, n_scored, average, coverage, pass_rate.
    """
    plan = scorecard.load_plan(conn, role_id)
    weights = plan["scorecard"]["weights"] if plan and plan["scorecard"] else {}
    candidates = [c for c in list_rows(conn, "candidates", role_id=role_id) if c["status"] == "scored"]
    n = len(candidates)
    result = {"n": n, "enough": n >= MIN_CANDIDATES, "min": MIN_CANDIDATES, "pass_score": PASS_SCORE,
              "qualities": [], "overall": None}
    if not result["enough"]:
        return result
    by_quality: dict[str, list[float]] = {q: [] for q in CANDIDATE_QUALITIES}
    finals, entries = [], []
    for candidate in candidates:
        rows = list_rows(conn, "scores", candidate_id=candidate["id"])
        for row in rows:
            if row["score"] is not None and row["quality"] in by_quality:
                by_quality[row["quality"]].append(row["score"])
        final = scoring.summarize(rows, weights)["final"]
        entries.append((candidate["id"], final))
        if final is not None:
            finals.append(final)
    for quality in CANDIDATE_QUALITIES:
        scores = by_quality[quality]
        entry = {"quality": quality, "name": QUALITIES[quality].split(" (")[0], "n_scored": len(scores), "shown": False}
        if len(scores) >= MIN_CANDIDATES:
            entry.update(shown=True, average=round(sum(scores) / len(scores), 2), coverage=_rate(len(scores), n),
                         pass_rate=_rate(sum(s >= PASS_SCORE for s in scores), len(scores)))
        result["qualities"].append(entry)
    if len(finals) >= MIN_CANDIDATES:
        result["overall"] = {"n_scored": len(finals), "average": round(sum(finals) / len(finals), 2),
                             "pass_rate": _rate(sum(f >= PASS_SCORE for f in finals), len(finals))}
    result["cohorts"] = cohort_stats(conn, entries)
    return result


def cohort_stats(conn: sqlite3.Connection, entries: list[tuple[int, float | None]]) -> list[dict]:
    """Average final score and pass rate per self-reported group (age band, gender).
    Input: (candidate id, final score or None) pairs.
    Output: [{"dimension", "label", "groups": [{"value", "label", "n_scored", "average", "pass_rate"}], "hidden_groups": n}].
    A group with fewer than MIN_COHORT scored candidates is not listed; only the number of hidden groups is given.
    Candidates who skipped the question, or have no final score, are left out. Only counts and averages leave this
    function: no candidate id and no individual answer.
    """
    profiles = {cid: voluntary.get(conn, cid) or {} for cid, _ in entries}
    cohorts = []
    for dimension, title, order in (("age_band", "Age band", voluntary.AGE_BANDS), ("gender", "Gender", voluntary.GENDERS)):
        groups: dict[str, list[float]] = {}
        for cid, final in entries:
            value = profiles[cid].get(dimension)
            if value and final is not None:
                groups.setdefault(value, []).append(final)
        shown = [{"value": v, "label": voluntary.LABELS[v], "n_scored": len(groups[v]),
                  "average": round(sum(groups[v]) / len(groups[v]), 2),
                  "pass_rate": _rate(sum(f >= PASS_SCORE for f in groups[v]), len(groups[v]))}
                 for v in order if v in groups and len(groups[v]) >= MIN_COHORT]
        cohorts.append({"dimension": dimension, "label": title, "groups": shown,
                        "hidden_groups": sum(1 for v in groups if len(groups[v]) < MIN_COHORT)})
    return cohorts


def cohort_flags(cohorts: list[dict]) -> list[dict]:
    """Gap notes between groups, in neutral wording. Each is {"dimension", "group", "kind", "note"}.
    gap: a group's average is more than COHORT_GAP points from the pooled average of the other shown groups.
    four_fifths: its pass rate is under 80% of the best shown group's pass rate.
    Hidden groups are never part of a comparison, so a hidden group's numbers cannot be worked out from the report.
    A flag points at the questions and scoring, never at the people in a group.
    """
    flags = []
    for cohort in cohorts:
        groups = cohort["groups"]
        if len(groups) < 2:
            continue
        best_rate = max(g["pass_rate"] for g in groups)
        for group in groups:
            others = [g for g in groups if g is not group]
            pooled = sum(g["average"] * g["n_scored"] for g in others) / sum(g["n_scored"] for g in others)
            gap = group["average"] - pooled
            where = f"{cohort['label']} '{group['label']}'"
            if abs(gap) > COHORT_GAP:
                flags.append({"dimension": cohort["dimension"], "group": group["value"], "kind": "gap", "note": (
                    f"{where} averages {abs(gap):.2f} points {'above' if gap > 0 else 'below'} the other groups. This points at the "
                    "questions and scoring, not at the people. Please review how the qualities were scored.")})
            if best_rate > 0 and group["pass_rate"] / best_rate < FOUR_FIFTHS:
                flags.append({"dimension": cohort["dimension"], "group": group["value"], "kind": "four_fifths", "note": (
                    f"{where} has a pass rate of {group['pass_rate']}, under 80% of the best group's {best_rate}. "
                    "Please review the questions and scoring for this role.")})
    return flags


def drift_flags(stats: dict, previous: dict | None) -> list[dict]:
    """Quality-level drift notes. Each is {"quality", "kind", "note"}, in neutral wording.
    vs_role_average: a quality's average is far from the average of the other qualities in this role.
    vs_last_snapshot: its average, coverage or pass rate moved a lot since the saved snapshot.
    A flag points at the questions and scoring of a quality, never at a group of people.
    """
    shown = [q for q in stats["qualities"] if q["shown"]]
    flags = []
    for entry in shown:
        others = [o["average"] for o in shown if o is not entry]
        if others:
            gap = entry["average"] - sum(others) / len(others)
            if abs(gap) > ROLE_DRIFT:
                flags.append({"quality": entry["quality"], "kind": "vs_role_average", "note": (
                    f"{entry['name']} averages {abs(gap):.2f} points {'above' if gap > 0 else 'below'} the other qualities. "
                    "Please check that its questions and evidence work as intended.")})
        old = ((previous or {}).get("qualities") or {}).get(entry["quality"])
        if old:
            moves = []
            if abs(entry["average"] - old["average"]) > SNAPSHOT_AVG_DRIFT:
                moves.append(f"average {old['average']} to {entry['average']}")
            if abs(entry["coverage"] - old["coverage"]) > SNAPSHOT_RATE_DRIFT:
                moves.append(f"coverage {old['coverage']} to {entry['coverage']}")
            if abs(entry["pass_rate"] - old["pass_rate"]) > SNAPSHOT_RATE_DRIFT:
                moves.append(f"pass rate {old['pass_rate']} to {entry['pass_rate']}")
            if moves:
                flags.append({"quality": entry["quality"], "kind": "vs_last_snapshot", "note": (
                    f"{entry['name']} changed since the last snapshot: " + "; ".join(moves) + ".")})
    return flags


def last_snapshot(conn: sqlite3.Connection, role_id: int) -> dict | None:
    """The newest saved snapshot of a role: {"id", "n", "created_at", "qualities": {q: stats}, "overall"} or None."""
    rows = list_rows(conn, "fairness_snapshots", role_id=role_id)
    if not rows:
        return None
    row = rows[-1]
    saved = json.loads(row["stats_json"])
    return {"id": row["id"], "n": row["n"], "created_at": row["created_at"], **saved}


def report(conn: sqlite3.Connection, role_id: int) -> dict:
    """The full report: live stats, the last snapshot (if any) and drift flags."""
    stats = compute_stats(conn, role_id)
    previous = last_snapshot(conn, role_id)
    return {**stats, "last_snapshot": previous, "drift": drift_flags(stats, previous) if stats["enough"] else [],
            "cohort_flags": cohort_flags(stats.get("cohorts", [])),
            "note": "Aggregate numbers only. Age band and gender are optional, self-reported and never used for scoring. "
                    f"Nothing is shown below {MIN_CANDIDATES} candidates, and a group is shown only from {MIN_COHORT} scored candidates."}


def save_snapshot(conn: sqlite3.Connection, role_id: int, by_human: str = "employer") -> dict:
    """Save the current stats so later reports can compare with them.
    Output: {"id", "n"}. Errors: ValueError if fewer than MIN_CANDIDATES candidates are scored.
    The snapshot holds numbers per quality only (no candidate ids). The save is written to the audit log.
    """
    stats = compute_stats(conn, role_id)
    if not stats["enough"]:
        raise ValueError(f"A snapshot needs at least {MIN_CANDIDATES} scored candidates (there are {stats['n']}).")
    saved = {"qualities": {q["quality"]: {k: q[k] for k in ("average", "coverage", "pass_rate")}
                           for q in stats["qualities"] if q["shown"]},
             "overall": stats["overall"]}
    snapshot_id = insert_row(conn, "fairness_snapshots", {"role_id": role_id, "n": stats["n"],
                                                          "stats_json": json.dumps(saved)})
    audit.record(conn, actor="human", actor_label=by_human, action="fairness_snapshot", role_id=role_id,
                 output={"snapshot_id": snapshot_id, "n": stats["n"]})
    return {"id": snapshot_id, "n": stats["n"]}
