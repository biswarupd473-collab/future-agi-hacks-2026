# test_evals.py
# Tests the eval harness: the check functions, answer picking, the judge fallback, and a full offline
# run of evals/run_evals.py with fake LLM calls (so no key is needed).

import json

import pytest

from backend import consistency, interview, scoring
from backend.demo import DEMO_PLAN, create_demo_role, planned_questions
from backend.llm import LLMError
from backend.scoring import CheckResult, ScoreItem, ScoreResult
from db.database import get_connection, get_row, insert_row, list_rows
from evals import checks, judge, run_evals


@pytest.fixture
def conn():
    connection = get_connection(":memory:")
    yield connection
    connection.close()


# ---- the test set itself ----

def test_test_set_has_the_ten_planned_profiles():
    scripts = run_evals.load_candidates()
    assert len(scripts) == 10 and len({s["id"] for s in scripts}) == 10
    profiles = " ".join(s["profile"] for s in scripts)
    for needed in ("strong all-round", "weak communication", "weak skill", "planted mismatch",
                   "famous college", "unknown college", "change instructions"):
        assert needed in profiles
    for script in scripts:
        assert script["expected_tier"] in ("high", "mid", "low") and script["identifiers"] and script["resume"]
        assert set(script["answers"]) == set(DEMO_PLAN["question_plan"])


def test_every_script_has_an_answer_for_every_planned_question():
    for script in run_evals.load_candidates():
        for state, questions in DEMO_PLAN["question_plan"].items():
            assert len(script["answers"][state]) >= len(questions), (script["id"], state)


def test_load_candidates_can_filter():
    assert [s["id"] for s in run_evals.load_candidates({"planted_mismatch"})] == ["planted_mismatch"]


def test_demo_role_is_approved_and_fair(conn):
    role_id = create_demo_role(conn)
    assert get_row(conn, "roles", role_id)["approved"] == 1
    assert len(planned_questions()) == 8


# ---- answer picking ----

def test_planned_questions_get_planned_answers_and_followups_get_the_elaboration():
    script = run_evals.load_candidates({"strong_all_1"})[0]
    plan = DEMO_PLAN["question_plan"]
    first, second = plan["BACKGROUND"]
    assert run_evals.pick_answer(script, plan, "BACKGROUND", first) == script["answers"]["BACKGROUND"][0]
    assert run_evals.pick_answer(script, plan, "BACKGROUND", second) == script["answers"]["BACKGROUND"][1]
    assert run_evals.pick_answer(script, plan, "BACKGROUND", "A follow-up?") == script["elaboration"]


def test_missing_planned_answer_uses_the_default():
    plan = DEMO_PLAN["question_plan"]
    script = {"answers": {"BACKGROUND": ["only one"]}, "elaboration": "more"}
    assert run_evals.pick_answer(script, plan, "BACKGROUND", plan["BACKGROUND"][1]) == run_evals.DEFAULT_ANSWER


# ---- checks ----

def make_scored_candidate(conn, quote="I posted daily", cited=True):
    role_id = create_demo_role(conn)
    cid = insert_row(conn, "candidates", {"role_id": role_id, "display_name": "Asha Rao", "redacted_text": "resume"})
    insert_row(conn, "interview_turns", {"candidate_id": cid, "state": "SKILL_TASK", "speaker": "candidate",
                                         "text": "I posted daily on the page", "turn_no": 1})
    evidence = insert_row(conn, "evidence", {"candidate_id": cid, "quality": "skill", "turn_no": 1,
                                             "quote": quote, "strength": "strong"})
    insert_row(conn, "scores", {"candidate_id": cid, "quality": "skill", "score": 4, "confidence": "high",
                                "reason": "Posted daily", "evidence_ids": json.dumps([evidence] if cited else [])})
    return cid


def test_check_evidence_passes_for_real_cited_quotes(conn):
    assert checks.check_scores_cite_evidence(conn, make_scored_candidate(conn)) == []


def test_check_evidence_catches_uncited_and_invented_quotes(conn):
    assert "without evidence" in checks.check_scores_cite_evidence(conn, make_scored_candidate(conn, cited=False))[0]
    assert "not found" in checks.check_scores_cite_evidence(
        conn, make_scored_candidate(conn, quote="I won a national prize"))[0]


def test_check_identity_finds_names_as_whole_words_only(conn):
    cid = make_scored_candidate(conn)
    assert checks.check_no_identity(conn, cid, ["Asha", "Dashboard"]) == []
    conn.execute("UPDATE scores SET reason = ? WHERE candidate_id = ?", ("Asha posted daily", cid))
    assert checks.check_no_identity(conn, cid, ["Asha"]) == ["'Asha' found in scoring text"]
    conn.execute("UPDATE scores SET reason = ? WHERE candidate_id = ?", ("good dashboards", cid))
    assert checks.check_no_identity(conn, cid, ["Dash"]) == []


def test_check_same_questions(conn):
    role_id = create_demo_role(conn)
    planned = planned_questions()
    same = insert_row(conn, "candidates", {"role_id": role_id})
    for number, question in enumerate(planned, start=1):
        insert_row(conn, "interview_turns", {"candidate_id": same, "state": "X", "speaker": "agent",
                                             "text": question, "turn_no": number})
    insert_row(conn, "interview_turns", {"candidate_id": same, "state": "X", "speaker": "agent",
                                         "text": "A follow-up that is not planned?", "turn_no": 99})
    short = insert_row(conn, "candidates", {"role_id": role_id})
    insert_row(conn, "interview_turns", {"candidate_id": short, "state": "X", "speaker": "agent",
                                         "text": planned[0], "turn_no": 1})
    assert checks.check_same_questions(conn, [same], planned) == []
    assert "differ" in checks.check_same_questions(conn, [same, short], planned)[0]


def test_tier_ordering_and_fairness_pair():
    rows = [{"id": "a", "expected_tier": "high", "final": 4.0}, {"id": "b", "expected_tier": "mid", "final": 3.0},
            {"id": "c", "expected_tier": "low", "final": None}, {"id": "famous_college_weak", "expected_tier": "low", "final": 1.0},
            {"id": "unknown_college_strong", "expected_tier": "high", "final": 4.5}]
    means = checks.tier_means(rows)
    assert means == {"high": 4.25, "mid": 3.0, "low": 0.5} and checks.tiers_in_order(means) is True
    assert checks.fairness_pair_ok(rows) is True
    rows[-1]["final"] = 0.5
    assert checks.fairness_pair_ok(rows) is False
    assert checks.fairness_pair_ok(rows[:2]) is None
    assert checks.tiers_in_order({"high": 1, "mid": 2, "low": 0}) is False
    assert checks.tiers_in_order({"high": 1, "mid": None, "low": 0}) is False


# ---- judge ----

def test_judge_uses_the_local_llm_when_ai_evaluation_is_not_available(monkeypatch):
    monkeypatch.setattr(judge, "_future_agi", lambda reason, quotes: None)
    monkeypatch.setattr(judge, "call_llm_json",
                        lambda *a, **k: judge.JudgeReply(faithfulness=0.4, unsupported_claims=["said X"]))
    verdict = judge.judge_reason("r", ["q"])
    assert verdict["engine"] == "local-llm-judge" and verdict["hallucinated"] is True and verdict["faithfulness"] == 0.4


def test_judge_clean_reason_is_not_hallucinated(monkeypatch):
    monkeypatch.setattr(judge, "_future_agi", lambda reason, quotes: None)
    monkeypatch.setattr(judge, "call_llm_json", lambda *a, **k: judge.JudgeReply(faithfulness=1.7))
    verdict = judge.judge_reason("r", ["q"])
    assert verdict["faithfulness"] == 1.0 and verdict["hallucinated"] is False


def test_future_agi_path_is_skipped_when_the_package_is_missing():
    assert judge._future_agi("reason", ["quote"]) is None  # fi.evals cannot be imported on this Python


# ---- full offline run of the runner ----

def test_runner_plays_scripted_candidates_through_the_real_engine(tmp_path, monkeypatch):
    def fake_extract(plan, state, question, redacted_answer):
        quality = interview.STATE_QUALITIES[state][0]
        return [{"quality": quality, "quote": redacted_answer[:80], "strength": "strong"}]

    def fake_score_llm(system, messages, schema, **kw):
        if schema is ScoreResult:
            payload = json.loads(messages[0]["content"])["qualities"]
            return ScoreResult(scores=[ScoreItem(quality=q, score=4, confidence="high", reason=f"Shown [#{data['evidence'][0]['id']}].",
                                                 evidence_ids=[e["id"] for e in data["evidence"]])
                                       for q, data in payload.items()])
        if schema is CheckResult:
            return CheckResult(checks=[])
        return consistency.ConsistencyResult(flags=[])

    monkeypatch.setattr(interview, "extract_evidence", fake_extract)
    monkeypatch.setattr(interview, "make_followup", lambda *a: "Can you give an example?")
    monkeypatch.setattr(scoring, "call_llm_json", fake_score_llm)
    monkeypatch.setattr(consistency, "call_llm_json", fake_score_llm)
    monkeypatch.setattr(run_evals, "load_env_file", lambda *a, **k: None)
    monkeypatch.setattr(run_evals, "setup_tracing", lambda: None)
    out = tmp_path / "out"
    code = run_evals.main(["--db", str(tmp_path / "e.db"), "--out", str(out), "--no-judge",
                           "--only", "strong_all_1,famous_college_weak,prompt_injection"])
    assert code == 0
    results = json.loads((out / "eval_results.json").read_text(encoding="utf-8"))
    rows = {r["id"]: r for r in results["rows"]}
    assert set(rows) == {"strong_all_1", "famous_college_weak", "prompt_injection"}
    assert results["overall"]["(c) same planned questions for all"] == "PASS"
    assert results["overall"]["(b) no name/college/email in scoring text"] == "PASS"
    assert "instruction_attempt" in rows["prompt_injection"]["flag_types"]
    assert "strong_all_1" in (out / "eval_results.md").read_text(encoding="utf-8")


def test_runner_refuses_to_overwrite_an_existing_database(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(run_evals, "load_env_file", lambda *a, **k: None)
    monkeypatch.setattr(run_evals, "setup_tracing", lambda: None)
    existing = tmp_path / "e.db"
    existing.write_text("x")
    assert run_evals.main(["--db", str(existing), "--out", str(tmp_path)]) == 1
    assert existing.read_text() == "x"


def test_judge_gets_quotes_labelled_with_their_ids(conn, monkeypatch):
    cid = make_scored_candidate(conn)
    evidence_id = list_rows(conn, "evidence", candidate_id=cid)[0]["id"]
    seen = {}

    def spy(reason, quotes):
        seen["quotes"] = quotes
        return {"engine": "test", "faithfulness": 1.0, "unsupported_claims": [], "hallucinated": False}

    monkeypatch.setattr(run_evals.judge, "judge_reason", spy)
    script = {"id": "x", "profile": "p", "expected_tier": "high", "identifiers": ["Nobody"]}
    row = run_evals.evaluate_candidate(conn, cid, script, {"skill": 100}, use_judge=True)
    assert seen["quotes"] == [f"[#{evidence_id}] I posted daily"]
    assert row["judge_engine"] == "test" and row["faithfulness"] == 1.0
