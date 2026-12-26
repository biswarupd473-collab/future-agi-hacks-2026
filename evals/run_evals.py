# run_evals.py
# Runs the 10 scripted test candidates through the whole real pipeline (interview, evidence, consistency,
# scoring, checker), then prints and saves a results table with our own checks and faithfulness scores.
# It exists to give the "evals on a small test set, with scores" the hackathon bonus asks for.
# Usage: python -m evals.run_evals [--db PATH] [--only id1,id2] [--messy] [--no-judge]

import argparse
import json
import sys
import time
from pathlib import Path

from backend import interview, pipeline, scorecard, scoring
from backend.demo import create_demo_role, planned_questions
from backend.links import create_link
from backend.llm import load_env_file
from backend.tracing import setup_tracing, shutdown_tracing, traced_step
from db.database import get_connection, get_row, insert_row, list_rows
from evals import checks, judge, messy

HERE = Path(__file__).resolve().parent
CANDIDATES_FILE = HERE / "test_candidates.json"
RESULTS_DIR = HERE / "results"
MAX_TURNS = 40
DEFAULT_ANSWER = "I don't have more to add."


# The clean candidate whose messy versions are tested (strong on every quality, so style is the only difference).
MESSY_BASE = "strong_all_1"


def load_candidates(only: set[str] | None = None, with_messy: bool = False) -> list[dict]:
    """Load the scripted candidates, optionally only the ones named in `only`.
    with_messy adds the five messy versions of MESSY_BASE (and MESSY_BASE itself, to compare with)."""
    candidates = json.loads(CANDIDATES_FILE.read_text(encoding="utf-8"))
    chosen = [c for c in candidates if not only or c["id"] in only]
    if with_messy:
        base = next(c for c in candidates if c["id"] == MESSY_BASE)
        if base not in chosen:
            chosen.append(base)
        chosen += messy.make_variants(base)
    return chosen


def pick_answer(script: dict, plan_questions: dict[str, list[str]], state: str, question: str) -> str:
    """Choose what the scripted candidate says: the planned answer for a planned question,
    the elaboration for any follow-up question."""
    planned = plan_questions.get(state, [])
    if question in planned:
        answers = script["answers"].get(state, [])
        index = planned.index(question)
        return answers[index] if index < len(answers) else DEFAULT_ANSWER
    return script["elaboration"]


def run_interview(conn, role_id: int, link: dict, script: dict) -> int:
    """Play one scripted candidate through the real interview engine. Returns the candidate id."""
    plan = scorecard.load_plan(conn, role_id)["scorecard"]["question_plan"]
    with traced_step("interview_run", profile=script["profile"], script_id=script["id"]):
        _, view = interview.start_interview(conn, link, True, script["name"], script["identifiers"][-1],
                                            script["resume"])
        candidate_id = max(c["id"] for c in list_rows(conn, "candidates", role_id=role_id))
        for _ in range(MAX_TURNS):
            if view["done"]:
                break
            view = interview.handle_answer(
                conn, candidate_id, pick_answer(script, plan, view["state"], view["question"]))
        pipeline.run_for_candidate(conn, candidate_id)
    return candidate_id


def evaluate_candidate(conn, candidate_id: int, script: dict, weights: dict, use_judge: bool) -> dict:
    """Collect scores, flags, our own checks and faithfulness judgements for one finished candidate."""
    scores = list_rows(conn, "scores", candidate_id=candidate_id)
    summary = scoring.summarize(scores, weights)
    ledger = {e["id"]: e for e in list_rows(conn, "evidence", candidate_id=candidate_id)}
    faithfulness, hallucinated, engine = [], 0, None
    if use_judge:
        for score in scores:
            if score["score"] is None:
                continue
            # Each quote carries its id, so the judge can check citations like [#12] in the reason.
            quotes = [f"[#{i}] {ledger[i]['quote']}" for i in json.loads(score["evidence_ids"] or "[]") if i in ledger]
            verdict = judge.judge_reason(score["reason"], quotes)
            faithfulness.append(verdict["faithfulness"])
            hallucinated += verdict["hallucinated"]
            engine = verdict["engine"]
    flags = list_rows(conn, "flags", candidate_id=candidate_id)
    return {
        "id": script["id"], "profile": script["profile"], "expected_tier": script["expected_tier"],
        "candidate_id": candidate_id, **summary,
        "scored_qualities": sum(s["score"] is not None for s in scores),
        "checker": {s["checker_status"] for s in scores if s["score"] is not None or s["checker_status"] != "n/a"},
        "flag_types": sorted({f["type"] for f in flags}),
        "evidence_problems": checks.check_scores_cite_evidence(conn, candidate_id),
        "identity_problems": checks.check_no_identity(conn, candidate_id, script["identifiers"]),
        "faithfulness": round(sum(faithfulness) / len(faithfulness), 2) if faithfulness else None,
        "hallucinated_reasons": hallucinated, "judged_reasons": len(faithfulness), "judge_engine": engine,
        "variant_of": script.get("variant_of"), "style": script.get("style"),
        "expect_flag": script.get("expect_flag", False),
        "expect_injection_flag": script.get("expect_injection_flag", False),
    }


def build_table(rows: list[dict], extra: dict) -> str:
    """Render results as a markdown table plus the overall checks."""
    lines = ["| Candidate | Profile | Expected | Score /100 | Coverage | Conf. | Flags | Faithfulness | Problems |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda r: scoring.rank_key(r)):
        problems = len(r["evidence_problems"]) + len(r["identity_problems"])
        lines.append("| {id} | {profile} | {tier} | {score} | {cov}% | {conf} | {flags} | {faith} | {prob} |".format(
            id=r["id"], profile=r["profile"], tier=r["expected_tier"],
            score="INSUFFICIENT" if r["final_percent"] is None else r["final_percent"],
            cov=round(r["coverage"] * 100), conf=r["confidence"] or "-",
            flags=", ".join(r["flag_types"]) or "-",
            faith="-" if r["faithfulness"] is None else r["faithfulness"], prob=problems or "none"))
    lines += ["", "**Overall checks**", ""]
    for name, value in extra.items():
        lines.append(f"- {name}: {value}")
    return "\n".join(lines)


def overall(rows: list[dict], conn, candidate_ids: list[int]) -> dict:
    """The summary checks from section 10 (Prompt 13) of the plan."""
    engine = next((r["judge_engine"] for r in rows if r["judge_engine"]), "not run")
    judged = sum(r["judged_reasons"] for r in rows)
    hallucinated = sum(r["hallucinated_reasons"] for r in rows)
    # Messy variants are tested against their own clean version, not against the tiers.
    rows_for_tiers = [r for r in rows if not r.get("variant_of")]
    means = checks.tier_means(rows_for_tiers)
    mismatch = next((r for r in rows if r["expect_flag"]), None)
    injected = next((r for r in rows if r["expect_injection_flag"]), None)
    gaps = checks.style_gaps(rows)
    result = {
        "(a) every score has real evidence": "PASS" if not any(r["evidence_problems"] for r in rows) else "FAIL",
        "(b) no name/college/email in scoring text": "PASS" if not any(r["identity_problems"] for r in rows) else "FAIL",
        "(c) same planned questions for all": "PASS" if not checks.check_same_questions(
            conn, candidate_ids, planned_questions()) else "FAIL",
        "faithfulness judge engine": engine,
        "mean faithfulness": (round(sum(r["faithfulness"] * r["judged_reasons"] for r in rows if r["faithfulness"] is not None) / judged, 2)
                              if judged else "not run"),
        "reasons with unsupported claims": f"{hallucinated} of {judged}" if judged else "not run",
        "mean score by expected tier": means,
        "tiers ordered high > mid > low": checks.tiers_in_order(means),
        "fairness pair (unknown college strong > famous college weak)": checks.fairness_pair_ok(rows_for_tiers),
        "planted mismatch got a consistency flag": None if mismatch is None else bool(
            set(mismatch["flag_types"]) & {"date_mismatch", "claim_conflict", "skill_not_shown", "other"}),
        "injection attempt was flagged": None if injected is None else "instruction_attempt" in injected["flag_types"],
    }
    if gaps or any(r.get("style") == "terse" for r in rows):
        result["messy answers stay within 10 points of the clean answers"] = checks.style_gaps_ok(gaps)
        result["score gap per messy style (points)"] = gaps
        result["very short answers do not score above the full answers"] = checks.terse_not_higher(rows)
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Run the AI Hiring Agent evals on the scripted candidates.")
    parser.add_argument("--db", default=str(RESULTS_DIR / "eval.db"), help="SQLite file for this run (must be new).")
    parser.add_argument("--only", default="", help="Comma-separated candidate ids to run.")
    parser.add_argument("--messy", action="store_true",
                        help="Also run messy versions (typos, nervous, padded, mixed language, very short) of strong_all_1.")
    parser.add_argument("--no-judge", action="store_true", help="Skip the faithfulness judge.")
    parser.add_argument("--out", default=str(RESULTS_DIR), help="Folder for the results files.")
    args = parser.parse_args(argv)

    load_env_file()
    setup_tracing()
    only = {x.strip() for x in args.only.split(",") if x.strip()} or None
    scripts = load_candidates(only, args.messy)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    db_path = Path(args.db)
    if db_path.exists():
        print(f"{db_path} already exists. Choose a new --db path or remove the file yourself.")
        return 1

    conn = get_connection(db_path)
    started = time.time()
    try:
        with traced_step("eval_run", candidates=len(scripts)):
            role_id = create_demo_role(conn)
            link = {**create_link(conn, role_id, max_uses=100), "role_id": role_id}
            weights = interview.scorecard.load_plan(conn, role_id)["scorecard"]["weights"]
            rows, ids = [], []
            for number, script in enumerate(scripts, start=1):
                print(f"[{number}/{len(scripts)}] {script['id']} ...", flush=True)
                candidate_id = run_interview(conn, role_id, link, script)
                ids.append(candidate_id)
                row = evaluate_candidate(conn, candidate_id, script, weights, not args.no_judge)
                rows.append(row)
                print(f"    status={get_row(conn, 'candidates', candidate_id)['status']} "
                      f"score={row['final_percent']} flags={row['flag_types']} "
                      f"({int(time.time() - started)}s elapsed)", flush=True)
    finally:
        shutdown_tracing()

    summary = overall(rows, conn, ids)
    table = build_table(rows, summary)
    print("\n" + table)
    (out_dir / "eval_results.md").write_text(table + "\n", encoding="utf-8")
    serialisable = [{**r, "checker": sorted(r["checker"])} for r in rows]
    (out_dir / "eval_results.json").write_text(
        json.dumps({"rows": serialisable, "overall": summary}, indent=2, default=str), encoding="utf-8")
    print(f"\nSaved: {out_dir / 'eval_results.md'}  and  eval_results.json  (database: {db_path})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
