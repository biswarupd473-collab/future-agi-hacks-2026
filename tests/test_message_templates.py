# test_message_templates.py
# Tests the fixed shortlist and not-selected templates, the timeline line, the "no flags in feedback" rule,
# the "decided but no approved message" marker, and the static policy page.
# It exists so rejections stay specific, kind and free of scores, ranks and flags.
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend import messages, scorecard
from backend.deps import get_db
from backend.main import app
from db.database import insert_row
# Shared fixtures from test_messages: an in-memory db, a candidate "cid" with one strong skill quote, a fake LLM.
from tests.test_messages import cid, conn, decide, llm  # noqa: F401

POLICY = Path(__file__).resolve().parent.parent / "frontend" / "policy.html"


@pytest.fixture
def no_llm(monkeypatch):
    """Fail the test if the template kinds call the LLM."""
    def boom(*args, **kwargs):
        raise AssertionError("template messages must not call the LLM")
    monkeypatch.setattr(messages, "call_llm", boom)


@pytest.fixture
def client(conn):
    app.dependency_overrides[get_db] = lambda: conn
    yield TestClient(app)
    app.dependency_overrides.clear()


def draft(conn, cid, kind):
    decide(conn, cid, {"not_selected": "reject", "shortlist": "shortlist"}[kind])
    return messages.draft_message(conn, cid, kind)["body"]


# ---- not_selected ----
def test_rejection_is_specific_kind_and_has_a_timeline(conn, cid, no_llm, monkeypatch):
    monkeypatch.delenv("RESPONSE_TIMELINE_DAYS", raising=False)
    body = draft(conn, cid, "not_selected")
    assert body.startswith("Hello Asha Rao,") and "Club member" in body
    assert "I posted four times every week" in body            # a real strength, in the candidate's own words
    assert "Calm under hard work, but human" in body            # a gap named by quality
    assert "within 7 days" in body and "not a judgment of you" in body
    assert "a person on our team reviewed" in body


def test_timeline_days_come_from_the_environment(conn, cid, no_llm, monkeypatch):
    monkeypatch.setenv("RESPONSE_TIMELINE_DAYS", "14")
    assert "within 14 days" in draft(conn, cid, "not_selected")


@pytest.mark.parametrize("bad", ["abc", "0", "61", "-3"])
def test_invalid_timeline_falls_back_to_seven(monkeypatch, bad):
    monkeypatch.setenv("RESPONSE_TIMELINE_DAYS", bad)
    assert messages.timeline_days() == 7


def test_message_has_no_scores_ranks_or_template_comments(conn, cid, no_llm):
    body = draft(conn, cid, "not_selected")
    assert not messages.LEAKS.search(body) and "#" not in body and "{" not in body


def test_flags_never_reach_feedback(conn, cid, no_llm):
    insert_row(conn, "flags", {"candidate_id": cid, "type": "claim_conflict", "note": json.dumps({
        "note": "Resume says three years", "quote_a": "three years of marketing", "quote_b": "last month"})})
    body = draft(conn, cid, "not_selected")
    assert "three years" not in body and "last month" not in body and "Resume says" not in body


def test_unsafe_quote_is_dropped_but_the_quality_name_stays(conn, cid, no_llm):
    conn.execute("UPDATE evidence SET quote = 'I earned ten points for the club' WHERE candidate_id = ?", (cid,))
    body = draft(conn, cid, "not_selected")
    assert "points" not in body and "Skill you can believe in" in body


def test_candidate_without_any_scores_still_gets_a_complete_message(conn, no_llm):
    rid = insert_row(conn, "roles", {"title": "Club member"})
    bare = insert_row(conn, "candidates", {"role_id": rid})
    body = draft(conn, bare, "not_selected")
    assert body.startswith("Hello there,") and "within 7 days" in body and "What stood out" not in body


# ---- shortlist ----
def test_shortlist_has_next_step_timeline_and_no_gaps(conn, cid, no_llm):
    body = draft(conn, cid, "shortlist")
    assert "next step" in body and "within 7 days to arrange" in body
    assert "I posted four times every week" in body and "less to go on" not in body


def test_other_kinds_still_use_the_llm(conn, cid, llm):
    assert messages.draft_message(conn, cid, "thank_you")["body"].startswith("Hello Asha Rao,")
    assert "payload" in llm


# ---- the "nobody is ghosted" marker ----
def test_no_decision_means_not_waiting(conn, cid):
    assert messages.awaiting_message(conn, cid) is False


def test_decision_without_an_approved_message_is_waiting(conn, cid, no_llm):
    decide(conn, cid, "reject")
    assert messages.awaiting_message(conn, cid) is True
    message = messages.draft_message(conn, cid, "not_selected")
    assert messages.awaiting_message(conn, cid) is True       # a draft is not yet sent to anyone
    messages.approve_message(conn, message["id"])
    assert messages.awaiting_message(conn, cid) is False


def test_a_message_for_a_different_decision_does_not_count(conn, cid, llm):
    thanks = messages.draft_message(conn, cid, "thank_you")
    messages.approve_message(conn, thanks["id"])
    decide(conn, cid, "reject")
    assert messages.awaiting_message(conn, cid) is True
    decide(conn, cid, "ask_more")
    assert messages.awaiting_message(conn, cid) is False


def test_ranked_list_marks_candidates_waiting_for_a_message(conn, cid, client):
    role_id = conn.execute("SELECT role_id FROM candidates WHERE id = ?", (cid,)).fetchone()[0]
    conn.execute("UPDATE candidates SET status = 'scored' WHERE id = ?", (cid,))
    assert client.get(f"/report/{role_id}").json()["candidates"][0]["message_pending"] is False
    decide(conn, cid, "reject")
    assert client.get(f"/report/{role_id}").json()["candidates"][0]["message_pending"] is True


# ---- policy page ----
def test_policy_page_is_served_and_static(client):
    response = client.get("/app/policy.html")
    assert response.status_code == 200
    source = POLICY.read_text(encoding="utf-8")
    assert "<script" not in source and "fetch(" not in source


def test_policy_page_states_the_promises():
    text = POLICY.read_text(encoding="utf-8").lower()
    for phrase in ("free", "no paid", "a person makes every final decision", "never rejects anyone", "never from flags"):
        assert phrase in text, phrase
