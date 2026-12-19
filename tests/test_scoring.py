# test_scoring.py
# Tests the scorer, the checker, the weighted final score, ranking, and the post-interview pipeline.
# The LLM is replaced by fakes, so no key or network is needed.

import json

import pytest

from backend import pipeline, scorecard, scoring
from backend.llm import LLMError
from backend.qualities import CANDIDATE_QUALITIES
from backend.scoring import CheckItem, CheckResult, ScoreItem, ScoreResult
from db.database import create_role, get_connection, get_row, insert_row, list_rows
from tests.test_scorecard import WEIGHTS, make_plan

ANSWER = "I built a weekly calendar in Canva and posted four times every week for a full year"
ANSWER2 = "When two deadlines clashed I told the team early and finished the poster first"


@pytest.fixture
def conn():
    connection = get_connection(":memory:")
    yield connection
    connection.close()


@pytest.fixture
def cid(conn):
    """A candidate with two answers and two real evidence quotes (skill, multitasking)."""
    rid = create_role(conn, "Club member", metrics={"weights": WEIGHTS})
    plan = make_plan()
    scorecard.save_plan(conn, rid, plan.brief, scorecard.build_scorecard(plan, scorecard.normalize_weights(WEIGHTS)))
    candidate = insert_row(conn, "candidates", {"role_id": rid, "status": "completed"})
    for number, (speaker, text) in enumerate([("agent", "Q1?"), ("candidate", ANSWER),
                                              ("agent", "Q2?"), ("candidate", ANSWER2)], start=1):
        insert_row(conn, "interview_turns", {"candidate_id": candidate, "state": "SKILL_TASK",
                                             "speaker": speaker, "text": text, "turn_no": number})
    insert_row(conn, "evidence", {"candidate_id": candidate, "quality": "skill", "turn_no": 2,
                                  "quote": "posted four times every week for a full year", "strength": "strong"})
    insert_row(conn, "evidence", {"candidate_id": candidate, "quality": "multitasking", "turn_no": 4,
                                  "quote": "told the team early and finished the poster first", "strength": "medium"})
    return candidate


def ids(conn, cid, quality):
    return [e["id"] for e in list_rows(conn, "evidence", candidate_id=cid, quality=quality)]


def fake_llm(monkeypatch, scores=None, checks=None, calls=None):
    """Fake call_llm_json: returns the given scorer items for ScoreResult and checker items for CheckResult."""
    def reply(system, messages, schema, **kw):
        if calls is not None:
            calls.append(schema.__name__)
        if schema is ScoreResult:
            return ScoreResult(scores=scores or [])
        return CheckResult(checks=checks or [])

    monkeypatch.setattr(scoring, "call_llm_json", reply)


def item(conn, cid, quality="skill", score=4.0, confidence="high", reason=None, cited=None):
    cited_ids = ids(conn, cid, quality) if cited is None else cited
    # The reason points to the quality's own evidence, as a real scorer must.
    reason = reason if reason is not None else f"Shows real work [#{ids(conn, cid, quality)[0]}]."
    return ScoreItem(quality=quality, score=score, confidence=confidence, reason=reason, evidence_ids=cited_ids)


def check(quality="skill", verdict="supported", suggested=None, note="ok"):
    return CheckItem(quality=quality, verdict=verdict, suggested_score=suggested, note=note)


def by_quality(conn, cid):
    return {r["quality"]: r for r in list_rows(conn, "scores", candidate_id=cid)}


# ---- scorer rules ----

def test_qualities_without_evidence_are_insufficient_not_zero(conn, cid, monkeypatch):
    fake_llm(monkeypatch, [item(conn, cid)], [check()])
    scoring.score_candidate(conn, cid)
    rows = by_quality(conn, cid)
    assert set(rows) == set(CANDIDATE_QUALITIES)
    for quality in ("experience", "honesty", "mindset", "calm"):
        assert rows[quality]["score"] is None and rows[quality]["checker_status"] == "n/a"
    assert rows["skill"]["score"] == 4.0 and rows["skill"]["checker_status"] == "approved"


def test_no_evidence_at_all_never_calls_the_llm(conn, monkeypatch):
    rid = create_role(conn, "R")
    scorecard.save_plan(conn, rid, make_plan().brief,
                        scorecard.build_scorecard(make_plan(), scorecard.normalize_weights(WEIGHTS)))
    empty = insert_row(conn, "candidates", {"role_id": rid})
    calls = []
    fake_llm(monkeypatch, calls=calls)
    scoring.score_candidate(conn, empty)
    assert calls == [] and all(r["score"] is None for r in by_quality(conn, empty).values())


def test_a_made_up_quote_is_ignored_so_the_quality_is_insufficient(conn, cid, monkeypatch):
    insert_row(conn, "evidence", {"candidate_id": cid, "quality": "mindset", "turn_no": 2,
                                  "quote": "I won the national award for leadership", "strength": "strong"})
    calls = []
    fake_llm(monkeypatch, [item(conn, cid, "mindset", cited=ids(conn, cid, "mindset"))], [check("mindset")], calls)
    scoring.score_candidate(conn, cid)
    assert by_quality(conn, cid)["mindset"]["score"] is None


def test_evidence_with_wrong_turn_number_is_ignored(conn, cid, monkeypatch):
    insert_row(conn, "evidence", {"candidate_id": cid, "quality": "mindset", "turn_no": 4,
                                  "quote": "posted four times every week", "strength": "strong"})
    candidate = get_row(conn, "candidates", cid)
    assert scoring.valid_evidence(conn, candidate)["mindset"] == []


def test_score_citing_evidence_of_another_quality_is_insufficient(conn, cid, monkeypatch):
    fake_llm(monkeypatch, [item(conn, cid, "skill", cited=ids(conn, cid, "multitasking"))], [check()])
    scoring.score_candidate(conn, cid)
    assert by_quality(conn, cid)["skill"]["score"] is None


def test_score_without_citations_or_reason_is_insufficient(conn, cid, monkeypatch):
    fake_llm(monkeypatch, [item(conn, cid, "skill", cited=[]),
                           item(conn, cid, "multitasking", reason="  ")], [check("skill"), check("multitasking")])
    scoring.score_candidate(conn, cid)
    rows = by_quality(conn, cid)
    assert rows["skill"]["score"] is None and rows["multitasking"]["score"] is None


def test_scorer_saying_insufficient_evidence_is_kept_as_no_score(conn, cid, monkeypatch):
    fake_llm(monkeypatch, [ScoreItem(quality="skill", score="INSUFFICIENT EVIDENCE", reason="thin")])
    scoring.score_candidate(conn, cid)
    assert by_quality(conn, cid)["skill"]["score"] is None


def test_missing_quality_in_scorer_reply_is_insufficient(conn, cid, monkeypatch):
    fake_llm(monkeypatch, [item(conn, cid)], [check()])
    scoring.score_candidate(conn, cid)
    assert by_quality(conn, cid)["multitasking"]["score"] is None


def test_scores_are_clamped_and_rounded_to_half_points(conn, cid, monkeypatch):
    fake_llm(monkeypatch, [item(conn, cid, "skill", score=7), item(conn, cid, "multitasking", score=3.3)],
             [check("skill"), check("multitasking")])
    scoring.score_candidate(conn, cid)
    rows = by_quality(conn, cid)
    assert rows["skill"]["score"] == 5.0 and rows["multitasking"]["score"] == 3.5


@pytest.mark.parametrize("claimed,strengths,expected", [
    ("high", ["strong"], "medium"), ("high", ["weak", "weak"], "low"),
    ("high", ["strong", "strong", "medium"], "high"), ("low", ["strong"], "low"), (None, ["strong"], "low")])
def test_confidence_is_capped_by_the_evidence(claimed, strengths, expected):
    rows = [{"strength": s} for s in strengths]
    assert scoring.cap_confidence(claimed, rows) == expected


# ---- one call per quality, and reasons may only cite their own evidence ----

def test_each_quality_is_scored_in_its_own_call_with_only_its_own_quotes(conn, cid, monkeypatch):
    seen = []

    def spy(system, messages, schema, **kw):
        if schema is ScoreResult:
            seen.append(json.loads(messages[0]["content"])["qualities"])
            quality = next(iter(seen[-1]))
            return ScoreResult(scores=[item(conn, cid, quality)])
        return CheckResult(checks=[check("skill"), check("multitasking")])

    monkeypatch.setattr(scoring, "call_llm_json", spy)
    scoring.score_candidate(conn, cid)
    assert sorted(next(iter(s)) for s in seen) == ["multitasking", "skill"]
    assert all(len(s) == 1 for s in seen)
    skill_call = next(s for s in seen if "skill" in s)["skill"]["evidence"]
    assert [e["quote"] for e in skill_call] == ["posted four times every week for a full year"]


def test_reason_citing_another_qualitys_evidence_is_insufficient(conn, cid, monkeypatch):
    other = ids(conn, cid, "multitasking")[0]
    fake_llm(monkeypatch, [item(conn, cid, "skill", reason=f"Strong work [#{other}].")], [check()])
    scoring.score_candidate(conn, cid)
    row = by_quality(conn, cid)["skill"]
    assert row["score"] is None and "does not belong" in row["reason"]


def test_reason_citing_an_invented_id_is_insufficient(conn, cid, monkeypatch):
    fake_llm(monkeypatch, [item(conn, cid, "skill", reason="Great, see [#9999].")], [check()])
    scoring.score_candidate(conn, cid)
    assert by_quality(conn, cid)["skill"]["score"] is None


def test_reason_without_any_id_marker_is_still_accepted(conn, cid, monkeypatch):
    fake_llm(monkeypatch, [item(conn, cid, "skill", reason="They posted four times every week.")], [check()])
    scoring.score_candidate(conn, cid)
    assert by_quality(conn, cid)["skill"]["score"] == 4.0


# ---- checker rules ----

def test_checker_can_reject_a_score(conn, cid, monkeypatch):
    fake_llm(monkeypatch, [item(conn, cid)], [check(verdict="unsupported", note="Quotes do not show it.")])
    scoring.score_candidate(conn, cid)
    row = by_quality(conn, cid)["skill"]
    assert row["score"] is None and row["checker_status"] == "rejected"
    assert row["reason"].startswith("Not enough evidence") and "Quotes do not show it." in row["reason"]


def test_checker_can_adjust_a_score(conn, cid, monkeypatch):
    fake_llm(monkeypatch, [item(conn, cid, score=5)], [check(verdict="adjust", suggested=3, note="Too generous.")])
    scoring.score_candidate(conn, cid)
    row = by_quality(conn, cid)["skill"]
    assert row["score"] == 3.0 and row["checker_status"] == "adjusted" and row["checker_note"] == "Too generous."


def test_adjust_without_a_suggested_score_counts_as_rejected(conn, cid, monkeypatch):
    fake_llm(monkeypatch, [item(conn, cid)], [check(verdict="adjust", suggested=None)])
    scoring.score_candidate(conn, cid)
    assert by_quality(conn, cid)["skill"]["score"] is None


def test_score_the_checker_ignored_is_kept_but_marked_and_low_confidence(conn, cid, monkeypatch):
    fake_llm(monkeypatch, [item(conn, cid)], [])
    scoring.score_candidate(conn, cid)
    row = by_quality(conn, cid)["skill"]
    assert row["checker_status"] == "unchecked" and row["confidence"] == "low"


def test_cited_evidence_ids_are_stored(conn, cid, monkeypatch):
    fake_llm(monkeypatch, [item(conn, cid)], [check()])
    scoring.score_candidate(conn, cid)
    assert json.loads(by_quality(conn, cid)["skill"]["evidence_ids"]) == ids(conn, cid, "skill")


# ---- failures and reruns ----

def test_llm_failure_saves_nothing_and_keeps_earlier_scores(conn, cid, monkeypatch):
    fake_llm(monkeypatch, [item(conn, cid)], [check()])
    scoring.score_candidate(conn, cid)

    def broken(*a, **k):
        raise LLMError("down")

    monkeypatch.setattr(scoring, "call_llm_json", broken)
    with pytest.raises(LLMError):
        scoring.score_candidate(conn, cid)
    assert by_quality(conn, cid)["skill"]["score"] == 4.0


def test_checker_failure_also_saves_nothing(conn, cid, monkeypatch):
    def scorer_only(system, messages, schema, **kw):
        if schema is ScoreResult:
            return ScoreResult(scores=[item(conn, cid)])
        raise LLMError("checker down")

    monkeypatch.setattr(scoring, "call_llm_json", scorer_only)
    with pytest.raises(LLMError):
        scoring.score_candidate(conn, cid)
    assert list_rows(conn, "scores", candidate_id=cid) == []


def test_rescoring_replaces_instead_of_duplicating(conn, cid, monkeypatch):
    fake_llm(monkeypatch, [item(conn, cid)], [check()])
    scoring.score_candidate(conn, cid)
    scoring.score_candidate(conn, cid)
    assert len(list_rows(conn, "scores", candidate_id=cid)) == len(CANDIDATE_QUALITIES)


# ---- final score, coverage, ranking ----

WEIGHT_PCT = {"clear_need": 10, "skill": 30, "experience": 20, "honesty": 10, "mindset": 10, "multitasking": 10, "calm": 10}


def row(quality, score, confidence="high"):
    return {"quality": quality, "score": score, "confidence": confidence}


def test_final_score_ignores_missing_qualities_instead_of_counting_zero():
    summary = scoring.summarize([row("skill", 4), row("experience", None), row("multitasking", 2)], WEIGHT_PCT)
    assert summary["final"] == pytest.approx((30 * 4 + 10 * 2) / 40, abs=0.01)
    assert summary["final_percent"] == pytest.approx(summary["final"] * 20, abs=0.1)


def test_coverage_is_the_share_of_candidate_weight_with_a_score():
    summary = scoring.summarize([row("skill", 4), row("experience", 3)], WEIGHT_PCT)
    assert summary["coverage"] == pytest.approx(50 / 90, abs=0.01)  # clear_need's 10 is not counted


def test_clear_need_is_not_part_of_candidate_scoring():
    assert scoring.summarize([row("clear_need", 5)], WEIGHT_PCT)["final"] is None


def test_no_scores_gives_no_final_and_zero_coverage():
    assert scoring.summarize([row("skill", None)], WEIGHT_PCT) == {
        "final": None, "final_percent": None, "coverage": 0.0, "confidence": None}
    assert scoring.summarize([], {})["final"] is None


def test_average_confidence_is_weighted():
    summary = scoring.summarize([row("skill", 4, "high"), row("experience", 4, "low")], WEIGHT_PCT)
    assert summary["confidence"] in ("medium", "high")


def test_ranking_orders_by_final_then_confidence_then_coverage_and_puts_unscored_last():
    a = scoring.summarize([row("skill", 4, "high")], WEIGHT_PCT)
    b = scoring.summarize([row("skill", 4, "low")], WEIGHT_PCT)
    c = scoring.summarize([row("skill", 5, "low")], WEIGHT_PCT)
    none = scoring.summarize([], WEIGHT_PCT)
    order = sorted([("a", a), ("b", b), ("c", c), ("none", none)], key=lambda x: scoring.rank_key(x[1]))
    assert [name for name, _ in order] == ["c", "a", "b", "none"]


# ---- pipeline ----

def test_pipeline_runs_consistency_then_scoring_and_marks_scored(conn, cid, monkeypatch):
    order = []
    monkeypatch.setattr(pipeline.consistency, "run_consistency", lambda c, i: order.append("consistency"))
    monkeypatch.setattr(pipeline.scoring, "score_candidate", lambda c, i: order.append("scoring"))
    assert pipeline.run_for_candidate(conn, cid) == "scored"
    assert order == ["consistency", "scoring"] and get_row(conn, "candidates", cid)["status"] == "scored"


def test_pipeline_continues_when_consistency_fails(conn, cid, monkeypatch):
    def broken(c, i):
        raise LLMError("down")

    monkeypatch.setattr(pipeline.consistency, "run_consistency", broken)
    monkeypatch.setattr(pipeline.scoring, "score_candidate", lambda c, i: None)
    assert pipeline.run_for_candidate(conn, cid) == "scored"


def test_pipeline_marks_needs_rescore_when_scoring_fails(conn, cid, monkeypatch):
    def broken(c, i):
        raise LLMError("down")

    monkeypatch.setattr(pipeline.consistency, "run_consistency", lambda c, i: None)
    monkeypatch.setattr(pipeline.scoring, "score_candidate", broken)
    assert pipeline.run_for_candidate(conn, cid) == "needs_rescore"
    assert get_row(conn, "candidates", cid)["status"] == "needs_rescore"
