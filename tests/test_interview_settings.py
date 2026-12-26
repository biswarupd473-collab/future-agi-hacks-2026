# test_interview_settings.py
# Tests the per-role interview length and the "what we saw" feedback note, plus the database migration that lets
# an older database file store feedback messages.
# It exists because these change how long every candidate has and what every finisher may be sent.
import json
import sqlite3
from datetime import datetime, timedelta
import pytest
from backend import interview, messages, realism
from backend.intake import IntakeError
from db.database import create_role, get_connection, insert_row, list_rows, update_row
from tests.test_interview import client, conn, fake_llm, role_id, scored, start, token  # noqa: F401
from tests.test_messages import cid, decide, llm  # noqa: F401  (the "conn" below is this file's own)


# ---- interview length ----
@pytest.mark.parametrize("raw,expected", [("", ""), (None, ""), (" 45 ", "45"), ("10", "10"), ("60", "60")])
def test_clean_interview_minutes_accepts_valid_values(raw, expected):
    assert realism.clean_interview_minutes(raw) == expected


@pytest.mark.parametrize("raw", ["9", "61", "abc", "-5", "20.5", "0"])
def test_clean_interview_minutes_refuses_bad_values(raw):
    with pytest.raises(IntakeError):
        realism.clean_interview_minutes(raw)


def test_minutes_default_to_thirty_and_ignore_a_broken_saved_value(conn):
    plain = create_role(conn, "A")
    assert realism.minutes_for_role(conn, plain) == 30
    broken = create_role(conn, "B", conditions={"interview_minutes": "999"})
    assert realism.minutes_for_role(conn, broken) == 30
    assert realism.minutes_for_role(conn, create_role(conn, "C", conditions={"interview_minutes": "15"})) == 15


def test_the_candidate_sees_the_roles_own_length(client, conn, role_id, token):
    update_row(conn, "roles", role_id, {"conditions_json": json.dumps({"interview_minutes": "15"})})
    assert client.get(f"/interview/{token}/info").json()["minutes"] == 15
    assert 14 <= start(client, token)["minutes_left"] <= 15


def test_default_length_is_still_thirty_in_info(client, token):
    assert client.get(f"/interview/{token}/info").json()["minutes"] == 30


def test_a_short_interview_ends_at_its_own_deadline(conn, role_id, fake_llm):
    from backend.links import create_link
    update_row(conn, "roles", role_id, {"conditions_json": json.dumps({"interview_minutes": "10"})})
    interview.start_interview(conn, {**create_link(conn, role_id), "role_id": role_id}, True)
    candidate = list_rows(conn, "candidates")[0]
    started = datetime.fromisoformat(candidate["started_at"])
    on_time = interview.handle_answer(conn, candidate["id"], "I did weekly posts for a year", now=started + timedelta(minutes=9))
    assert on_time["done"] is False
    late = interview.handle_answer(conn, candidate["id"], "one more answer", now=started + timedelta(minutes=11))
    assert late["done"] is True  # 11 minutes is over for this role, though it is under the default 30


# ---- feedback note ----
def finished(conn, cid):
    update_row(conn, "candidates", cid, {"status": "scored"})
    return cid


def test_feedback_can_be_drafted_for_a_finisher_without_any_decision(conn, cid, monkeypatch):
    monkeypatch.setattr(messages, "call_llm", lambda *a, **k: (_ for _ in ()).throw(AssertionError("no LLM")))
    body = messages.draft_message(conn, finished(conn, cid), "feedback")
    assert body["kind"] == "feedback" and body["status"] == "draft"
    assert body["body"].startswith("Hello Asha Rao,") and "I posted four times every week" in body["body"]
    assert "Calm under hard work, but human" in body["body"]  # a quality with less evidence is named, kindly
    assert "A person on our team makes every decision" in body["body"]


def test_feedback_has_no_scores_ranks_flags_or_timeline_promise(conn, cid):
    insert_row(conn, "flags", {"candidate_id": cid, "type": "date_mismatch", "note": json.dumps({"note": "secret flag text"})})
    body = messages.draft_message(conn, finished(conn, cid), "feedback")["body"]
    assert "secret flag text" not in body and "within" not in body and "4" not in body.replace("four", "")
    assert messages.LEAKS.search(body) is None


def test_feedback_waits_until_the_interview_is_scored(conn, cid):
    with pytest.raises(messages.MessageError) as error:
        messages.draft_message(conn, cid, "feedback")  # the fixture candidate has no scored status
    assert error.value.kind == "state"


def test_feedback_does_not_count_as_the_answer_to_a_decision(conn, cid):
    finished(conn, cid)
    decide(conn, cid, "reject")
    message = messages.draft_message(conn, cid, "feedback")
    messages.approve_message(conn, message["id"])
    assert messages.awaiting_message(conn, cid) is True


def test_feedback_route_and_unknown_state_code(client, conn, cid):
    assert client.post(f"/message/{cid}/draft", json={"kind": "feedback"}).status_code == 409
    finished(conn, cid)
    response = client.post(f"/message/{cid}/draft", json={"kind": "feedback"})
    assert response.status_code == 200 and response.json()["kind"] == "feedback"


# ---- migration of old databases ----
OLD_MESSAGES = """
CREATE TABLE messages (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    candidate_id INTEGER NOT NULL REFERENCES candidates(id) ON DELETE CASCADE,
    kind         TEXT NOT NULL CHECK (kind IN ('thank_you', 'shortlist', 'not_selected', 'schedule')),
    body         TEXT NOT NULL,
    status       TEXT NOT NULL DEFAULT 'draft' CHECK (status IN ('draft', 'approved')),
    created_at   TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
)"""


def old_database(path):
    """A database file made before the feedback kind existed, holding one candidate and one message."""
    fresh = get_connection(":memory:")
    schema = [r[0] for r in fresh.execute("SELECT sql FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'")]
    fresh.close()
    raw = sqlite3.connect(path)
    for statement in schema:
        if "CREATE TABLE messages" not in statement:
            raw.execute(statement)
    raw.execute(OLD_MESSAGES)
    raw.execute("INSERT INTO roles (title) VALUES ('Old role')")
    raw.execute("INSERT INTO candidates (role_id) VALUES (1)")
    raw.execute("INSERT INTO messages (candidate_id, kind, body) VALUES (1, 'thank_you', 'kept me')")
    raw.commit()
    raw.close()


def test_an_old_database_is_upgraded_and_keeps_its_messages(tmp_path):
    path = tmp_path / "old.db"
    old_database(path)
    conn = get_connection(path)
    assert [m["body"] for m in list_rows(conn, "messages")] == ["kept me"]
    insert_row(conn, "messages", {"candidate_id": 1, "kind": "feedback", "body": "new kind works"})
    with pytest.raises(sqlite3.IntegrityError):
        insert_row(conn, "messages", {"candidate_id": 1, "kind": "bogus", "body": "x"})
    conn.close()


def test_opening_an_upgraded_database_again_changes_nothing(tmp_path):
    path = tmp_path / "old.db"
    old_database(path)
    get_connection(path).close()
    again = get_connection(path)
    assert len(list_rows(again, "messages")) == 1
    again.close()
