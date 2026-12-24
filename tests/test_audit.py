# test_audit.py
# Tests the append-only audit log: writing rows, refusing free text, blocking UPDATE and DELETE,
# the hooks in scoring/decision/message approval/deletion, and that rows survive "delete my data".
# It exists because the log is the proof of what the AI did, so it must never hold a candidate's words.
import json
import sqlite3

import pytest

from backend import audit, consistency, messages, scoring
from db.database import delete_row, get_connection, insert_row, list_rows
# Reused fixtures and fakes from the other test files.
from tests.test_report import add_candidate, client, role_id  # noqa: F401
from tests.test_scoring import cid, check, conn, fake_llm, item  # noqa: F401


# ---- the module itself ----
def test_record_stores_hashes_and_summary_not_inputs(conn):
    row_id = audit.record(conn, actor="agent", action="score", role_id=1, candidate_id=2,
                          inputs={"quote": "secret words"}, output={"score": 4.0, "quality": "skill"},
                          prompts=("score",))
    row = conn.execute("SELECT * FROM audit_log WHERE id = ?", (row_id,)).fetchone()
    assert row["inputs_hash"] == audit.hash_value({"quote": "secret words"})
    assert "secret words" not in json.dumps(dict(row))
    assert row["prompt_version"] == audit.prompt_version("score") and len(row["prompt_version"]) == 12


def test_agent_rows_carry_the_model_name_and_human_rows_do_not(conn, monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "test-model")
    audit.record(conn, actor="agent", action="a")
    audit.record(conn, actor="human", action="b", actor_label="Asha")
    rows = list_rows(conn, "audit_log")
    assert rows[0]["model"] == "test-model" and rows[1]["model"] is None and rows[1]["actor_label"] == "Asha"


def test_free_text_in_the_output_is_refused(conn):
    with pytest.raises(ValueError):
        audit.record(conn, actor="agent", action="x", output={"reason": "She said she led a team of five"})
    assert list_rows(conn, "audit_log") == []


def test_free_text_nested_in_lists_and_keys_is_refused(conn):
    with pytest.raises(ValueError):
        audit.record(conn, actor="agent", action="x", output={"items": [{"ok": 1}, ["a long sentence with spaces"]]})
    with pytest.raises(ValueError):
        audit.record(conn, actor="agent", action="x", output={"a sentence key": 1})


def test_unknown_actor_is_refused(conn):
    with pytest.raises(ValueError):
        audit.record(conn, actor="robot", action="x")


def test_hash_is_stable_and_order_independent():
    assert audit.hash_value({"a": 1, "b": 2}) == audit.hash_value({"b": 2, "a": 1})
    assert audit.hash_value("x") != audit.hash_value("y")


def test_prompt_version_changes_with_the_file_and_is_unknown_for_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(audit, "PROMPTS_DIR", tmp_path)
    (tmp_path / "p.txt").write_text("one", encoding="utf-8")
    first = audit.prompt_version("p")
    (tmp_path / "p.txt").write_text("two", encoding="utf-8")
    assert audit.prompt_version("p") != first
    assert audit.prompt_version("missing") == "unknown"


def test_rows_cannot_be_updated_or_deleted(conn):
    row_id = audit.record(conn, actor="human", action="x")
    with pytest.raises(sqlite3.DatabaseError, match="append-only"):
        conn.execute("UPDATE audit_log SET action = 'y' WHERE id = ?", (row_id,))
    with pytest.raises(sqlite3.DatabaseError, match="append-only"):
        conn.execute("DELETE FROM audit_log WHERE id = ?", (row_id,))
    assert len(list_rows(conn, "audit_log")) == 1


def test_list_entries_filters_by_role_and_candidate_newest_first(conn):
    audit.record(conn, actor="human", action="a", role_id=1, candidate_id=5)
    audit.record(conn, actor="human", action="b", role_id=1, candidate_id=6)
    audit.record(conn, actor="human", action="c", role_id=2, candidate_id=7)
    assert [e["action"] for e in audit.list_entries(conn, 1)] == ["b", "a"]
    assert [e["action"] for e in audit.list_entries(conn, 1, candidate_id=5)] == ["a"]
    assert audit.list_entries(conn, 99) == []


def test_log_survives_deleting_the_candidate(conn, cid):
    audit.record(conn, actor="agent", action="score", role_id=1, candidate_id=cid)
    delete_row(conn, "candidates", cid)
    assert len(list_rows(conn, "audit_log")) == 1


# ---- hooks ----
def test_scoring_writes_one_row_with_scores_and_no_quotes(conn, cid, monkeypatch):
    fake_llm(monkeypatch, [item(conn, cid)], [check()])
    scoring.score_candidate(conn, cid)
    rows = [r for r in list_rows(conn, "audit_log") if r["action"] == "score"]
    assert len(rows) == 1 and rows[0]["actor"] == "agent" and rows[0]["candidate_id"] == cid
    output = json.loads(rows[0]["output_json"])
    skill = next(s for s in output["scores"] if s["quality"] == "skill")
    assert skill["score"] == 4.0 and skill["checker"] == "approved"
    assert "posted four times" not in rows[0]["output_json"] and rows[0]["inputs_hash"]


def test_scoring_failure_writes_no_audit_row(conn, cid, monkeypatch):
    from backend.llm import LLMError

    def boom(*args, **kwargs):
        raise LLMError("down")
    monkeypatch.setattr(scoring, "call_llm_json", boom)
    with pytest.raises(LLMError):
        scoring.score_candidate(conn, cid)
    assert list_rows(conn, "audit_log") == []


def test_consistency_logs_counts_and_hashes_only(conn, monkeypatch):
    from tests.test_consistency import RESUME
    rid = insert_row(conn, "roles", {"title": "R"})
    candidate = insert_row(conn, "candidates", {"role_id": rid, "redacted_text": RESUME, "status": "completed"})
    for n in (1, 2):
        insert_row(conn, "interview_turns", {"candidate_id": candidate, "state": "BACKGROUND",
                                             "speaker": "candidate", "text": f"answer number {n}", "turn_no": n})
    monkeypatch.setattr(consistency, "find_flags", lambda *a, **k: [
        {"type": "claim_conflict", "note": "n", "source_a": "resume", "quote_a": "q", "source_b": "turn 1", "quote_b": "r"}])
    consistency.run_consistency(conn, candidate)
    row = [r for r in list_rows(conn, "audit_log") if r["action"] == "consistency"][0]
    output = json.loads(row["output_json"])
    assert output["flag_count"] == 1 and output["types"] == ["claim_conflict"] and len(output["flag_hashes"][0]) == 16


def test_decision_is_logged_as_a_human_action(client, conn, role_id):
    candidate = add_candidate(conn, role_id, skill=4.0, name="Asha")
    assert client.post(f"/decision/{candidate}", json={"decision": "shortlist", "by_human": "Ravi"}).status_code == 200
    row = [r for r in list_rows(conn, "audit_log") if r["action"] == "decision"][0]
    assert row["actor"] == "human" and row["actor_label"] == "Ravi" and row["role_id"] == role_id
    assert json.loads(row["output_json"])["decision"] == "shortlist"


def test_a_refused_decision_is_not_logged(client, conn, role_id):
    candidate = add_candidate(conn, role_id, skill=4.0)
    assert client.post(f"/decision/{candidate}", json={"decision": "hire"}).status_code == 400
    assert list_rows(conn, "audit_log") == []


def test_message_approval_logs_a_hash_of_the_body(conn, role_id):
    candidate = add_candidate(conn, role_id, skill=4.0, name="Asha")
    message = insert_row(conn, "messages", {"candidate_id": candidate, "kind": "thank_you", "body": "Hello Asha"})
    messages.approve_message(conn, message)
    row = [r for r in list_rows(conn, "audit_log") if r["action"] == "message_approved"][0]
    output = json.loads(row["output_json"])
    assert output["body_hash"] == audit.hash_value("Hello Asha") and "Asha" not in row["output_json"]


def test_employer_delete_keeps_the_log_and_adds_a_deletion_row(client, conn, role_id):
    candidate = add_candidate(conn, role_id, skill=4.0, name="Asha")
    client.post(f"/decision/{candidate}", json={"decision": "ask_more", "by_human": "Ravi"})
    assert client.post(f"/report/{role_id}/{candidate}/delete").status_code == 200
    actions = [r["action"] for r in list_rows(conn, "audit_log")]
    assert actions == ["decision", "data_deleted"]
    assert list_rows(conn, "candidates") == []


# ---- the report route ----
def test_audit_route_lists_entries_and_filters(client, conn, role_id):
    first = add_candidate(conn, role_id, skill=4.0)
    second = add_candidate(conn, role_id, skill=3.0)
    client.post(f"/decision/{first}", json={"decision": "shortlist", "by_human": "Ravi"})
    client.post(f"/decision/{second}", json={"decision": "reject", "by_human": "Ravi"})
    everything = client.get(f"/report/{role_id}/audit").json()
    assert everything["role_id"] == role_id and len(everything["entries"]) == 2
    one = client.get(f"/report/{role_id}/audit?candidate_id={first}").json()
    assert [e["candidate_id"] for e in one["entries"]] == [first]


def test_audit_route_unknown_role_is_404(client):
    assert client.get("/report/999/audit").status_code == 404


def test_audit_route_is_not_mistaken_for_a_candidate_id(client, role_id):
    assert client.get(f"/report/{role_id}/audit").status_code == 200
