# test_report.py
# Tests the report API (ranked list, candidate page, decisions, rescore, delete) and the employer
# access check. Uses an in-memory database and seeded scores; no LLM or network is needed.

import json

import pytest
from fastapi.testclient import TestClient

from backend import routes_report, scorecard
from backend.deps import get_db
from backend.main import app
from db.database import create_role, get_connection, insert_row, list_rows
from tests.test_scorecard import WEIGHTS, make_plan


@pytest.fixture
def conn():
    connection = get_connection(":memory:")
    yield connection
    connection.close()


@pytest.fixture
def role_id(conn):
    rid = create_role(conn, "Club member", metrics={"weights": WEIGHTS})
    plan = make_plan()
    scorecard.save_plan(conn, rid, plan.brief, scorecard.build_scorecard(plan, scorecard.normalize_weights(WEIGHTS)))
    scorecard.approve(conn, rid)
    return rid


@pytest.fixture
def client(conn):
    app.dependency_overrides[get_db] = lambda: conn
    yield TestClient(app)
    app.dependency_overrides.clear()


def add_candidate(conn, role_id, skill=None, name=None, status="scored"):
    """A candidate with one transcript turn, evidence, and (optionally) a skill score."""
    cid = insert_row(conn, "candidates", {"role_id": role_id, "status": status, "display_name": name,
                                          "contact": "x@example.com" if name else None,
                                          "original_text": "Original resume of " + (name or "nobody")})
    insert_row(conn, "interview_turns", {"candidate_id": cid, "state": "SKILL_TASK", "speaker": "agent",
                                         "text": "Write a caption?", "turn_no": 1})
    insert_row(conn, "interview_turns", {"candidate_id": cid, "state": "SKILL_TASK", "speaker": "candidate",
                                         "text": f"My name is {name}. I posted daily", "turn_no": 2})
    evidence = insert_row(conn, "evidence", {"candidate_id": cid, "quality": "skill", "turn_no": 2,
                                             "quote": "I posted daily", "strength": "strong"})
    insert_row(conn, "scores", {"candidate_id": cid, "quality": "skill", "score": skill,
                                "confidence": "high" if skill else None, "reason": f"Posted daily [#{evidence}]." if skill else "Not enough evidence",
                                "checker_status": "approved" if skill else "n/a", "evidence_ids": json.dumps([evidence] if skill else [])})
    insert_row(conn, "scores", {"candidate_id": cid, "quality": "calm", "score": None, "reason": "No evidence",
                                "checker_status": "n/a", "evidence_ids": "[]"})
    return cid


# ---- ranked list ----

def test_list_is_ranked_blind_and_puts_unscored_last(conn, client, role_id):
    low = add_candidate(conn, role_id, skill=2, name="Low Person")
    high = add_candidate(conn, role_id, skill=5, name="High Person")
    none = add_candidate(conn, role_id, skill=None, name="No Score")
    add_candidate(conn, role_id, skill=5, status="in_progress")
    body = client.get(f"/report/{role_id}").json()
    assert [c["candidate_id"] for c in body["candidates"]] == [high, low, none]
    assert body["candidates"][0]["label"] == f"Candidate #{high}"
    assert "Person" not in json.dumps(body)  # names never appear in the list
    first = body["candidates"][0]
    assert first["final"] == 5.0 and first["final_percent"] == 100.0 and 0 < first["coverage"] <= 1


def test_list_shows_the_latest_decision_and_top_flags(conn, client, role_id):
    cid = add_candidate(conn, role_id, skill=4)
    insert_row(conn, "flags", {"candidate_id": cid, "type": "date_mismatch", "note": json.dumps({"note": "Please ask about this: dates"})})
    client.post(f"/decision/{cid}", json={"decision": "shortlist", "by_human": "Sam"})
    row = client.get(f"/report/{role_id}").json()["candidates"][0]
    assert row["decision"] == "shortlist" and row["flags"][0]["type"] == "date_mismatch"


def test_unknown_role_is_404(client):
    assert client.get("/report/999").status_code == 404


# ---- one candidate ----

def test_candidate_page_shows_scores_reasons_evidence_and_turn_numbers(conn, client, role_id):
    cid = add_candidate(conn, role_id, skill=4, name="Asha Rao")
    body = client.get(f"/report/{role_id}/{cid}").json()
    skill = next(q for q in body["qualities"] if q["quality"] == "skill")
    assert skill["score"] == 4 and skill["insufficient"] is False and skill["checker_status"] == "approved"
    assert skill["evidence"] == [{"quote": "I posted daily", "turn_no": 2, "strength": "strong"}]
    assert "Posted daily" in skill["reason"]


def test_candidate_page_says_what_could_not_be_judged(conn, client, role_id):
    cid = add_candidate(conn, role_id, skill=4)
    body = client.get(f"/report/{role_id}/{cid}").json()
    calm = next(q for q in body["qualities"] if q["quality"] == "calm")
    assert calm["insufficient"] is True and calm["score"] is None
    assert any("Calm" in name for name in body["could_not_judge"])


def test_original_details_and_transcript_appear_only_on_the_candidate_page(conn, client, role_id):
    cid = add_candidate(conn, role_id, skill=4, name="Asha Rao")
    body = client.get(f"/report/{role_id}/{cid}").json()
    assert body["original"]["name"] == "Asha Rao" and body["original"]["contact"] == "x@example.com"
    assert "Asha Rao" in body["transcript"][1]["text"]


def test_flags_are_parsed_with_both_quotes(conn, client, role_id):
    cid = add_candidate(conn, role_id, skill=4)
    note = {"note": "Please ask about this: duration", "source_a": "resume", "quote_a": "3 years",
            "source_b": "turn 2", "quote_b": "last month"}
    insert_row(conn, "flags", {"candidate_id": cid, "type": "date_mismatch", "note": json.dumps(note)})
    flag = client.get(f"/report/{role_id}/{cid}").json()["flags"][0]
    assert flag["type"] == "date_mismatch" and flag["quote_a"] == "3 years" and flag["quote_b"] == "last month"


def test_candidate_of_another_role_is_404(conn, client, role_id):
    other = create_role(conn, "Other")
    cid = add_candidate(conn, other, skill=3)
    assert client.get(f"/report/{role_id}/{cid}").status_code == 404
    assert client.get(f"/report/{role_id}/999").status_code == 404


# ---- decisions (the human gate) ----

def test_decision_is_recorded_with_who_decided(conn, client, role_id):
    cid = add_candidate(conn, role_id, skill=4)
    assert client.post(f"/decision/{cid}", json={"decision": "ask_more", "by_human": "Sam"}).json()["by_human"] == "Sam"
    saved = list_rows(conn, "decisions", candidate_id=cid)[0]
    assert saved["decision"] == "ask_more" and saved["by_human"] == "Sam"


def test_decision_defaults_the_name_and_keeps_history(conn, client, role_id):
    cid = add_candidate(conn, role_id, skill=4)
    client.post(f"/decision/{cid}", json={"decision": "ask_more"})
    client.post(f"/decision/{cid}", json={"decision": "reject", "by_human": "Sam"})
    body = client.get(f"/report/{role_id}/{cid}").json()
    assert body["decision"]["decision"] == "reject" and len(body["decisions"]) == 2


@pytest.mark.parametrize("payload", [{}, {"decision": "hire"}, {"decision": "REJECT"}, {"decision": None}])
def test_bad_decisions_are_refused(conn, client, role_id, payload):
    cid = add_candidate(conn, role_id, skill=4)
    assert client.post(f"/decision/{cid}", json=payload).status_code == 400
    assert list_rows(conn, "decisions") == []


def test_decision_for_unknown_candidate_is_404(client):
    assert client.post("/decision/999", json={"decision": "reject"}).status_code == 404


def test_scoring_alone_never_creates_a_decision(conn, client, role_id):
    add_candidate(conn, role_id, skill=1)
    client.get(f"/report/{role_id}")
    assert list_rows(conn, "decisions") == []


# ---- rescore and delete ----

def test_rescore_schedules_a_background_job(conn, client, role_id, monkeypatch):
    calls = []
    monkeypatch.setattr(routes_report, "_rescore", lambda cid: calls.append(cid))
    cid = add_candidate(conn, role_id, skill=4, status="needs_rescore")
    assert client.post(f"/report/{role_id}/{cid}/rescore").json()["status"] == "scoring"
    assert calls == [cid]


def test_cannot_rescore_an_unfinished_interview(conn, client, role_id):
    cid = add_candidate(conn, role_id, skill=4, status="in_progress")
    assert client.post(f"/report/{role_id}/{cid}/rescore").status_code == 409


def test_employer_can_delete_a_candidate_and_all_their_data(conn, client, role_id):
    cid = add_candidate(conn, role_id, skill=4, name="Asha Rao")
    assert client.post(f"/report/{role_id}/{cid}/delete").json() == {"deleted": True}
    for table in ("candidates", "interview_turns", "evidence", "scores"):
        assert list_rows(conn, table) == []


# ---- employer access check ----

def test_with_a_token_set_requests_need_the_right_header(conn, role_id, monkeypatch):
    monkeypatch.setenv("EMPLOYER_TOKEN", "s3cret-token")
    app.dependency_overrides[get_db] = lambda: conn
    try:
        client = TestClient(app)
        assert client.get(f"/report/{role_id}").status_code == 401
        assert client.get(f"/report/{role_id}", headers={"X-Employer-Token": "wrong"}).status_code == 401
        assert client.get(f"/report/{role_id}", headers={"X-Employer-Token": "s3cret-token"}).status_code == 200
        assert client.get(f"/employer/brief/{role_id}").status_code == 401
        assert client.post(f"/decision/1", json={"decision": "reject"}).status_code == 401
    finally:
        app.dependency_overrides.clear()


def test_without_a_token_only_local_requests_are_allowed(conn, role_id, monkeypatch):
    monkeypatch.delenv("EMPLOYER_TOKEN", raising=False)
    app.dependency_overrides[get_db] = lambda: conn
    try:
        remote = TestClient(app, client=("203.0.113.9", 5000))
        assert remote.get(f"/report/{role_id}").status_code == 403
        local = TestClient(app, client=("127.0.0.1", 5000))
        assert local.get(f"/report/{role_id}").status_code == 200
    finally:
        app.dependency_overrides.clear()


def test_candidate_pages_do_not_need_the_employer_token(conn, role_id, monkeypatch):
    monkeypatch.setenv("EMPLOYER_TOKEN", "s3cret-token")
    app.dependency_overrides[get_db] = lambda: conn
    try:
        assert TestClient(app).get("/interview/not-a-token/info").status_code == 404  # not 401
    finally:
        app.dependency_overrides.clear()


@pytest.mark.parametrize("header", ["X-Forwarded-For", "Forwarded", "X-Forwarded-Host"])
def test_forwarded_requests_are_refused_when_no_token_is_set(conn, role_id, monkeypatch, header):
    """A tunnel (ngrok, cloudflared) connects from this machine, so it must not count as local."""
    monkeypatch.delenv("EMPLOYER_TOKEN", raising=False)
    app.dependency_overrides[get_db] = lambda: conn
    try:
        local = TestClient(app, client=("127.0.0.1", 5000))
        assert local.get(f"/report/{role_id}", headers={header: "203.0.113.9"}).status_code == 403
        assert local.get(f"/report/{role_id}").status_code == 200  # same client without the header is fine
    finally:
        app.dependency_overrides.clear()


def test_forwarded_requests_with_the_right_token_are_allowed(conn, role_id, monkeypatch):
    monkeypatch.setenv("EMPLOYER_TOKEN", "s3cret-token")
    app.dependency_overrides[get_db] = lambda: conn
    try:
        response = TestClient(app).get(f"/report/{role_id}", headers={
            "X-Employer-Token": "s3cret-token", "X-Forwarded-For": "203.0.113.9"})
        assert response.status_code == 200
    finally:
        app.dependency_overrides.clear()
