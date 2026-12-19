# test_messages.py
# Tests message drafting: decision gate, safe wording, fallbacks, editing and approval.
# The LLM is replaced by a fake, so no key or network is needed.

import json

import pytest
from fastapi.testclient import TestClient

from backend import messages, scorecard
from backend.deps import get_db
from backend.llm import LLMError
from backend.main import app
from db.database import create_role, get_connection, insert_row, list_rows
from tests.test_scorecard import WEIGHTS, make_plan

GOOD = "Hello {name},\n\nThank you for your interview. We liked your clear examples.\n\nBest wishes,\nthe hiring team"


@pytest.fixture
def conn():
    connection = get_connection(":memory:")
    yield connection
    connection.close()


@pytest.fixture
def cid(conn):
    rid = create_role(conn, "Club member", metrics={"weights": WEIGHTS})
    plan = make_plan()
    scorecard.save_plan(conn, rid, plan.brief, scorecard.build_scorecard(plan, scorecard.normalize_weights(WEIGHTS)))
    candidate = insert_row(conn, "candidates", {"role_id": rid, "display_name": "Asha Rao"})
    evidence = insert_row(conn, "evidence", {"candidate_id": candidate, "quality": "skill", "turn_no": 2,
                                             "quote": "I posted four times every week", "strength": "strong"})
    insert_row(conn, "scores", {"candidate_id": candidate, "quality": "skill", "score": 4, "confidence": "high",
                                "reason": "r", "evidence_ids": json.dumps([evidence])})
    insert_row(conn, "scores", {"candidate_id": candidate, "quality": "calm", "score": None, "evidence_ids": "[]"})
    return candidate


@pytest.fixture
def llm(monkeypatch):
    """Fake call_llm returning GOOD; records the payload it was given."""
    seen = {}

    def reply(system, messages_, **kw):
        seen["payload"] = json.loads(messages_[0]["content"])
        return seen.get("reply", GOOD)

    monkeypatch.setattr(messages, "call_llm", reply)
    return seen


@pytest.fixture
def client(conn):
    app.dependency_overrides[get_db] = lambda: conn
    yield TestClient(app)
    app.dependency_overrides.clear()


def decide(conn, cid, decision):
    insert_row(conn, "decisions", {"candidate_id": cid, "decision": decision, "by_human": "Sam"})


# ---- drafting ----

def test_thank_you_is_drafted_with_the_name_filled_in_by_code(conn, cid, llm):
    message = messages.draft_message(conn, cid, "thank_you")
    assert message["status"] == "draft" and message["body"].startswith("Hello Asha Rao,")
    assert "Asha" not in json.dumps(llm["payload"])  # the LLM never sees the name


def test_unknown_name_becomes_there(conn, cid, llm):
    conn.execute("UPDATE candidates SET display_name = NULL WHERE id = ?", (cid,))
    assert messages.draft_message(conn, cid, "thank_you")["body"].startswith("Hello there,")


def test_llm_gets_real_strengths_and_gaps_but_no_scores(conn, cid, llm):
    messages.draft_message(conn, cid, "thank_you")
    payload = llm["payload"]
    assert any("I posted four times every week" in s for s in payload["strengths"])
    assert any("Calm" in g for g in payload["gaps"]) and "score" not in json.dumps(payload).lower()


def test_schedule_message_passes_the_employers_times(conn, cid, llm):
    messages.draft_message(conn, cid, "schedule", details="Mon 10am or Tue 3pm")
    assert llm["payload"]["details"] == "Mon 10am or Tue 3pm"


# ---- the decision gate ----

def test_not_selected_needs_a_reject_decision_first(conn, cid, llm):
    with pytest.raises(messages.MessageError) as error:
        messages.draft_message(conn, cid, "not_selected")
    assert error.value.kind == "decision_needed"
    decide(conn, cid, "ask_more")
    with pytest.raises(messages.MessageError):
        messages.draft_message(conn, cid, "not_selected")
    decide(conn, cid, "reject")
    assert messages.draft_message(conn, cid, "not_selected")["kind"] == "not_selected"


def test_shortlist_message_needs_a_shortlist_decision(conn, cid, llm):
    with pytest.raises(messages.MessageError):
        messages.draft_message(conn, cid, "shortlist")
    decide(conn, cid, "shortlist")
    assert messages.draft_message(conn, cid, "shortlist")["status"] == "draft"


def test_only_the_latest_decision_counts(conn, cid, llm):
    decide(conn, cid, "reject")
    decide(conn, cid, "shortlist")
    with pytest.raises(messages.MessageError):
        messages.draft_message(conn, cid, "not_selected")


# ---- safe wording ----

@pytest.mark.parametrize("bad", [
    "Hello {name}, you scored 3 out of 5.", "Hello {name}, you ranked second.", "Hello {name}, other candidates did better.",
    "Hello {name}, you got 80%.", "Hello {name}, we cannot hire someone of your age.",
    "Hello {name}, we liked your college name.", "", "x" * 2000])
def test_unsafe_or_unusable_llm_text_is_replaced_by_a_template(conn, cid, llm, bad):
    llm["reply"] = bad
    body = messages.draft_message(conn, cid, "thank_you")["body"]
    assert messages.FALLBACKS["thank_you"] in body and body.startswith("Hello Asha Rao,")


def test_llm_failure_uses_the_template(conn, cid, monkeypatch):
    def broken(*a, **k):
        raise LLMError("down")

    monkeypatch.setattr(messages, "call_llm", broken)
    assert messages.FALLBACKS["thank_you"] in messages.draft_message(conn, cid, "thank_you")["body"]


def test_bad_inputs_are_refused(conn, cid, llm):
    for kind, details in (("invite", ""), ("", ""), ("schedule", "x" * 501)):
        with pytest.raises(messages.MessageError) as error:
            messages.draft_message(conn, cid, kind, details)
        assert error.value.kind == "bad_input"
    with pytest.raises(messages.MessageError) as error:
        messages.draft_message(conn, 999, "thank_you")
    assert error.value.kind == "not_found"


# ---- editing and approval ----

def test_approve_then_edit_goes_back_to_draft(conn, cid, llm):
    message = messages.draft_message(conn, cid, "thank_you")
    assert messages.approve_message(conn, message["id"])["status"] == "approved"
    edited = messages.edit_message(conn, message["id"], "Hello, new text")
    assert edited["status"] == "draft" and edited["body"] == "Hello, new text"


def test_edit_rejects_empty_or_huge_text_and_unknown_ids(conn, cid, llm):
    message = messages.draft_message(conn, cid, "thank_you")
    for body in ("", "   ", "x" * 1501):
        with pytest.raises(messages.MessageError):
            messages.edit_message(conn, message["id"], body)
    with pytest.raises(messages.MessageError):
        messages.edit_message(conn, 999, "text")
    with pytest.raises(messages.MessageError):
        messages.approve_message(conn, 999)


# ---- routes ----

def test_routes_draft_edit_approve_and_list(conn, cid, llm, client):
    draft = client.post(f"/message/{cid}/draft", json={"kind": "thank_you"}).json()
    assert draft["status"] == "draft"
    approved = client.post(f"/message/item/{draft['id']}/approve").json()
    assert approved["status"] == "approved"
    client.put(f"/message/item/{draft['id']}", json={"body": "Changed"})
    listed = client.get(f"/message/{cid}").json()
    assert listed[0]["body"] == "Changed" and listed[0]["status"] == "draft"


def test_route_errors(conn, cid, llm, client):
    assert client.post(f"/message/{cid}/draft", json={"kind": "not_selected"}).status_code == 409
    assert client.post(f"/message/{cid}/draft", json={"kind": "bogus"}).status_code == 400
    assert client.post("/message/999/draft", json={"kind": "thank_you"}).status_code == 404
    assert client.put("/message/item/999", json={"body": "x"}).status_code == 404


def test_the_app_has_no_send_route(client, cid):
    assert client.post("/message/item/1/send").status_code in (404, 405)
    assert client.post(f"/message/{cid}/send").status_code in (404, 405)
