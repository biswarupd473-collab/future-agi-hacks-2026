# test_abandoned.py
# Drills for candidates who leave: someone who walks away mid-interview and never returns, someone who returns
# later, and a provider that is down for the whole interview. Checks that answers are never lost, abandoned
# interviews can be closed and scored by the employer, and nobody is rejected by it.
# It exists because candidates leaving is a daily event and used to leave an interview "in progress" forever.
from datetime import datetime, timedelta, timezone
import pytest
from backend import interview, routes_report
from backend.llm import LLMError
from db.database import list_rows, update_row
from tests.test_interview import GOOD, answer, client, conn, fake_llm, role_id, scored, start, token  # noqa: F401


def hours_ago(hours):
    return (datetime.now(timezone.utc) - timedelta(hours=hours)).isoformat()


def candidate_row(conn, key_candidate_id):
    return next(c for c in list_rows(conn, "candidates") if c["id"] == key_candidate_id)


def started_candidate(client, conn, token, answers=1, hours=0.0):
    """Start an interview, give some answers, and move its start time back by `hours`. Returns the candidate id."""
    key = start(client, token)["session_key"]
    for _ in range(answers):
        assert answer(client, token, key, GOOD).status_code == 200
    cid = max(c["id"] for c in list_rows(conn, "candidates"))
    if hours:
        update_row(conn, "candidates", cid, {"started_at": hours_ago(hours)})
    return cid


# ---- counting ----
def test_unfinished_counts_separate_waiting_stale_and_silent_candidates(client, conn, role_id, token):
    started_candidate(client, conn, token, answers=1)              # answering right now
    started_candidate(client, conn, token, answers=1, hours=3)     # left after one answer, long ago
    started_candidate(client, conn, token, answers=0, hours=3)     # opened the link, never answered
    assert interview.unfinished(conn, role_id) == {"started": 2, "past_deadline": 1, "never_answered": 1}


def test_finished_interviews_are_not_counted(client, conn, role_id, token):
    cid = started_candidate(client, conn, token, answers=1, hours=3)
    update_row(conn, "candidates", cid, {"status": "scored"})
    assert interview.unfinished(conn, role_id) == {"started": 0, "past_deadline": 0, "never_answered": 0}


def test_the_roles_own_length_decides_what_is_past_the_deadline(client, conn, role_id, token):
    import json
    update_row(conn, "roles", role_id, {"conditions_json": json.dumps({"interview_minutes": "10"})})
    cid = started_candidate(client, conn, token, answers=1)
    update_row(conn, "candidates", cid, {"started_at": hours_ago(0.25)})  # 15 minutes ago: past 10, inside the default 30
    assert interview.unfinished(conn, role_id)["past_deadline"] == 1


# ---- closing ----
def test_closing_finishes_only_stale_interviews_that_have_answers(client, conn, role_id, token):
    waiting = started_candidate(client, conn, token, answers=1)
    stale = started_candidate(client, conn, token, answers=2, hours=3)
    silent = started_candidate(client, conn, token, answers=0, hours=3)
    assert interview.close_abandoned(conn, role_id) == [stale]
    assert candidate_row(conn, stale)["status"] == "completed"
    assert candidate_row(conn, waiting)["status"] == "in_progress" and candidate_row(conn, silent)["status"] == "in_progress"
    assert [r["action"] for r in list_rows(conn, "audit_log")] == ["abandoned_interview_closed"]
    assert interview.close_abandoned(conn, role_id) == []  # a second press changes nothing


def test_a_closed_interview_keeps_its_answers_and_evidence(client, conn, role_id, token):
    cid = started_candidate(client, conn, token, answers=2, hours=3)
    before = len(list_rows(conn, "evidence", candidate_id=cid))
    interview.close_abandoned(conn, role_id)
    assert len(list_rows(conn, "evidence", candidate_id=cid)) == before and before >= 1
    turns = list_rows(conn, "interview_turns", candidate_id=cid)
    assert turns[-1]["speaker"] == "agent" and turns[-1]["state"] == "CLOSING"
    assert list_rows(conn, "decisions") == []


def test_a_closed_interview_accepts_no_more_answers(client, conn, role_id, token):
    key = start(client, token)["session_key"]
    answer(client, token, key, GOOD)
    cid = max(c["id"] for c in list_rows(conn, "candidates"))
    update_row(conn, "candidates", cid, {"started_at": hours_ago(3)})
    interview.close_abandoned(conn, role_id)
    assert answer(client, token, key, "I am back").status_code == 409


def test_other_roles_are_not_touched(client, conn, role_id, token):
    from db.database import create_role
    cid = started_candidate(client, conn, token, answers=1, hours=3)
    other = create_role(conn, "Other role")
    assert interview.close_abandoned(conn, other) == [] and candidate_row(conn, cid)["status"] == "in_progress"


# ---- routes ----
def test_route_closes_and_schedules_scoring_for_each(client, conn, role_id, token, monkeypatch):
    stale = started_candidate(client, conn, token, answers=1, hours=3)
    started_candidate(client, conn, token, answers=1)
    ran = []
    monkeypatch.setattr(routes_report, "_rescore", lambda candidate_id: ran.append(candidate_id))
    assert client.post(f"/report/{role_id}/close-abandoned").json() == {"closed": [stale]}
    assert ran == [stale]
    assert client.post("/report/999/close-abandoned").status_code == 404


def test_ranked_list_reports_the_unfinished_counts(client, conn, role_id, token):
    started_candidate(client, conn, token, answers=1, hours=3)
    assert client.get(f"/report/{role_id}").json()["unfinished"] == {"started": 1, "past_deadline": 1, "never_answered": 0}


def test_close_route_needs_the_employer_token(client, role_id, monkeypatch):
    monkeypatch.setenv("EMPLOYER_TOKEN", "secret")
    assert client.post(f"/report/{role_id}/close-abandoned").status_code == 401


# ---- returning candidates ----
def test_a_candidate_who_leaves_and_returns_sees_the_same_question(client, conn, role_id, token):
    first = start(client, token)
    key = first["session_key"]
    second = answer(client, token, key, GOOD).json()
    back = client.post(f"/interview/{token}/resume", json={"session_key": key}).json()
    assert back["question"] == second["question"] and back["state"] == second["state"] and back["done"] is False
    assert [t["speaker"] for t in back["transcript"]][-1] == "agent"


# ---- the provider is down for a whole stretch of the interview ----
def test_answers_survive_a_long_outage_and_the_interview_can_still_finish(client, conn, role_id, token, monkeypatch):
    key = start(client, token)["session_key"]
    working = interview.extract_evidence
    monkeypatch.setattr(interview, "extract_evidence", lambda *a, **k: (_ for _ in ()).throw(LLMError("down")))
    refused = answer(client, token, key, GOOD)
    assert refused.status_code == 503 and refused.json()["retry"] is True
    saved = [t["text"] for t in list_rows(conn, "interview_turns") if t["speaker"] == "candidate"]
    assert saved == [GOOD]  # the answer is kept while the provider is down
    assert answer(client, token, key, "a new answer").status_code == 503  # must retry first, nothing is skipped
    monkeypatch.setattr(interview, "extract_evidence", working)
    recovered = answer(client, token, key, "", retry=True)
    assert recovered.status_code == 200 and recovered.json()["done"] is False
    assert len(list_rows(conn, "evidence")) == 1
