# test_failure_drills.py
# Failure drills for the scoring side: the model provider is down or slow while a candidate is scored, the server
# stopped mid-scoring, or the brief cannot be generated. Each drill checks that nothing is lost, nobody is rejected,
# and the employer can recover with one button.
# It exists because these are everyday events, and a silent failure here would leave a candidate waiting forever.
import json
import pytest
from backend import consistency, pipeline, routes_report, scorecard, scoring
from backend.llm import LLMError
from backend.scoring import CheckResult, ScoreItem, ScoreResult
from db.database import create_role, get_row, list_rows, update_row
from tests.test_report import add_candidate, client, conn, role_id  # noqa: F401
from tests.test_scorecard import WEIGHTS


def working_llm(system, messages, schema, **kw):
    """A provider that works: strong scores that cite the first quote, an approving checker, no flags."""
    if schema is ScoreResult:
        payload = json.loads(messages[0]["content"])["qualities"]
        return ScoreResult(scores=[ScoreItem(quality=q, score=4, confidence="medium", reason=f"Shown [#{d['evidence'][0]['id']}].",
                                             evidence_ids=[d["evidence"][0]["id"]]) for q, d in payload.items()])
    if schema is CheckResult:
        return CheckResult(checks=[])
    return consistency.ConsistencyResult(flags=[])


def down(*args, **kwargs):
    raise LLMError("provider is down")


def finished_candidate(conn, role_id, skill=2.0):
    """A candidate whose interview is over, with an old score that must survive a failed re-run."""
    return add_candidate(conn, role_id, skill=skill, status="completed")


def old_skill_score(conn, cid):
    return next(s for s in list_rows(conn, "scores", candidate_id=cid) if s["quality"] == "skill")["score"]


# ---- the provider is down while scoring ----
def test_scorer_outage_keeps_old_scores_and_marks_needs_rescore(conn, role_id, monkeypatch):
    cid = finished_candidate(conn, role_id)
    monkeypatch.setattr(consistency, "call_llm_json", working_llm)
    monkeypatch.setattr(scoring, "call_llm_json", down)
    assert pipeline.run_for_candidate(conn, cid) == "needs_rescore"
    assert get_row(conn, "candidates", cid)["status"] == "needs_rescore"
    assert old_skill_score(conn, cid) == 2.0  # a half-finished run never replaces earlier scores
    assert list_rows(conn, "decisions") == [] and list_rows(conn, "review_items") == []  # nobody is decided about


def test_checker_outage_is_handled_like_a_scorer_outage(conn, role_id, monkeypatch):
    cid = finished_candidate(conn, role_id)
    monkeypatch.setattr(consistency, "call_llm_json", working_llm)

    def scorer_ok_checker_down(system, messages, schema, **kw):
        if schema is CheckResult:
            raise LLMError("checker is down")
        return working_llm(system, messages, schema, **kw)
    monkeypatch.setattr(scoring, "call_llm_json", scorer_ok_checker_down)
    assert pipeline.run_for_candidate(conn, cid) == "needs_rescore"
    assert old_skill_score(conn, cid) == 2.0


def test_consistency_outage_does_not_stop_scoring(conn, role_id, monkeypatch):
    cid = finished_candidate(conn, role_id)
    monkeypatch.setattr(consistency, "call_llm_json", down)
    monkeypatch.setattr(scoring, "call_llm_json", working_llm)
    assert pipeline.run_for_candidate(conn, cid) == "scored"
    assert old_skill_score(conn, cid) == 4.0


def test_candidate_is_recoverable_after_the_provider_returns(client, conn, role_id, monkeypatch):
    cid = finished_candidate(conn, role_id)
    monkeypatch.setattr(consistency, "call_llm_json", working_llm)
    monkeypatch.setattr(scoring, "call_llm_json", down)
    pipeline.run_for_candidate(conn, cid)
    listed = client.get(f"/report/{role_id}").json()["candidates"]
    assert [c["candidate_id"] for c in listed] == [cid] and listed[0]["status"] == "needs_rescore"  # still visible
    monkeypatch.setattr(scoring, "call_llm_json", working_llm)
    ran = []
    monkeypatch.setattr(routes_report, "_rescore", lambda candidate_id: ran.append(candidate_id))
    assert client.post(f"/report/{role_id}/{cid}/rescore").json()["status"] == "scoring" and ran == [cid]
    assert pipeline.run_for_candidate(conn, cid) == "scored" and old_skill_score(conn, cid) == 4.0


def test_a_server_stop_mid_scoring_leaves_a_candidate_that_can_be_rescored(client, conn, role_id, monkeypatch):
    cid = finished_candidate(conn, role_id)
    update_row(conn, "candidates", cid, {"status": "scoring"})  # what the database holds if the server died now
    assert [c["status"] for c in client.get(f"/report/{role_id}").json()["candidates"]] == ["scoring"]
    monkeypatch.setattr(routes_report, "_rescore", lambda candidate_id: None)
    assert client.post(f"/report/{role_id}/{cid}/rescore").status_code == 200


def test_rescore_is_refused_for_an_unfinished_interview(client, conn, role_id):
    cid = add_candidate(conn, role_id, skill=None, status="in_progress")
    assert client.post(f"/report/{role_id}/{cid}/rescore").status_code == 409


# ---- slow provider ----
def test_a_provider_timeout_is_treated_like_an_outage(conn, role_id, monkeypatch):
    cid = finished_candidate(conn, role_id)
    monkeypatch.setattr(consistency, "call_llm_json", working_llm)

    def timeout(*args, **kwargs):
        raise LLMError("The model took too long to answer. Please try again.")
    monkeypatch.setattr(scoring, "call_llm_json", timeout)
    assert pipeline.run_for_candidate(conn, cid) == "needs_rescore"


# ---- the brief cannot be generated ----
def test_brief_outage_gives_a_clear_502_and_saves_nothing(client, conn, monkeypatch):
    rid = create_role(conn, "New role", metrics={"weights": WEIGHTS})
    def friendly_outage(*args, **kwargs):
        raise LLMError("The model service did not answer. Please try again in a moment.")  # the wording llm.py uses
    monkeypatch.setattr(scorecard, "call_llm_json", friendly_outage)
    response = client.post(f"/employer/generate/{rid}")
    assert response.status_code == 502 and "try again" in response.json()["detail"]
    assert list_rows(conn, "scorecards") == [] and get_row(conn, "roles", rid)["approved"] == 0
