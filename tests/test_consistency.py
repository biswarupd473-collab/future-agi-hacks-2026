# test_consistency.py
# Tests the honesty check: flags need real quotes on both sides, never accuse, never change scores.
# The LLM is replaced by a fake, so no key or network is needed.

import json

import pytest

from backend import consistency
from backend.consistency import ConsistencyResult, FlagItem
from backend.llm import LLMError
from db.database import create_role, get_connection, insert_row, list_rows
from backend.redaction import save_candidate_text

RESUME = "I managed the club Instagram for 3 years and grew it to 5000 followers."
CLAIM = "I only started managing social media last month."


@pytest.fixture
def conn():
    connection = get_connection(":memory:")
    yield connection
    connection.close()


@pytest.fixture
def candidate_id(conn):
    cid = insert_row(conn, "candidates", {"role_id": create_role(conn, "Intern"), "display_name": "Asha Rao"})
    save_candidate_text(conn, cid, RESUME + " Contact asha@example.com")
    insert_row(conn, "interview_turns", {"candidate_id": cid, "state": "BACKGROUND", "speaker": "agent",
                                         "text": "Tell me about your experience.", "turn_no": 1})
    insert_row(conn, "interview_turns", {"candidate_id": cid, "state": "BACKGROUND", "speaker": "candidate",
                                         "text": CLAIM, "turn_no": 2})
    return cid


def flag(**changes):
    data = dict(type="date_mismatch", note="Please ask about this: duration differs.",
                source_a="resume", quote_a="managed the club Instagram for 3 years",
                source_b="turn 2", quote_b="only started managing social media last month")
    data.update(changes)
    return FlagItem(**data)


def fake(monkeypatch, *flags):
    calls = []

    def reply(system, messages, schema, **kw):
        calls.append(messages[0]["content"])
        return ConsistencyResult(flags=list(flags))

    monkeypatch.setattr(consistency, "call_llm_json", reply)
    return calls


def test_planted_mismatch_creates_a_flag_quoting_both_sides(conn, candidate_id, monkeypatch):
    fake(monkeypatch, flag())
    flags = consistency.run_consistency(conn, candidate_id)
    assert len(flags) == 1
    stored = list_rows(conn, "flags", candidate_id=candidate_id)[0]
    note = json.loads(stored["note"])
    assert stored["type"] == "date_mismatch"
    assert "3 years" in note["quote_a"] and "last month" in note["quote_b"]
    assert note["source_a"] == "resume" and note["source_b"] == "turn 2"
    assert note["note"].startswith("Please ask about this")


def test_flag_with_an_invented_quote_is_dropped(conn, candidate_id, monkeypatch):
    fake(monkeypatch, flag(quote_b="I have never used Instagram at all"),
         flag(quote_a="I ran a company for ten years"))
    assert consistency.run_consistency(conn, candidate_id) == []
    assert list_rows(conn, "flags", candidate_id=candidate_id) == []


def test_flag_pointing_to_a_missing_turn_or_the_same_place_twice_is_dropped(conn, candidate_id, monkeypatch):
    fake(monkeypatch, flag(source_b="turn 99"), flag(source_b="resume", quote_b=RESUME[:30]),
         flag(source_a="somewhere", quote_a="x" * 10))
    assert consistency.run_consistency(conn, candidate_id) == []


def test_agent_words_cannot_be_used_as_candidate_claims(conn, candidate_id, monkeypatch):
    fake(monkeypatch, flag(source_b="turn 1", quote_b="Tell me about your experience"))
    assert consistency.run_consistency(conn, candidate_id) == []


@pytest.mark.parametrize("note", ["The candidate is lying about this.", "This looks fake and dishonest.", "  "])
def test_accusing_or_empty_notes_are_made_neutral(conn, candidate_id, monkeypatch, note):
    fake(monkeypatch, flag(note=note))
    assert consistency.run_consistency(conn, candidate_id)[0]["note"] == consistency.NEUTRAL_NOTE


def test_flags_never_touch_scores(conn, candidate_id, monkeypatch):
    insert_row(conn, "scores", {"candidate_id": candidate_id, "quality": "honesty", "score": 4})
    fake(monkeypatch, flag())
    consistency.run_consistency(conn, candidate_id)
    assert list_rows(conn, "scores", candidate_id=candidate_id)[0]["score"] == 4


def test_llm_sees_only_redacted_text(conn, candidate_id, monkeypatch):
    calls = fake(monkeypatch)
    consistency.run_consistency(conn, candidate_id)
    assert "asha@example.com" not in calls[0] and "Asha" not in calls[0] and "3 years" in calls[0]


def test_rerun_replaces_old_flags_but_keeps_other_kinds(conn, candidate_id, monkeypatch):
    insert_row(conn, "flags", {"candidate_id": candidate_id, "type": "instruction_attempt", "note": "{}"})
    fake(monkeypatch, flag())
    consistency.run_consistency(conn, candidate_id)
    fake(monkeypatch, flag(type="claim_conflict"))
    consistency.run_consistency(conn, candidate_id)
    types = sorted(f["type"] for f in list_rows(conn, "flags", candidate_id=candidate_id))
    assert types == ["claim_conflict", "instruction_attempt"]


def test_nothing_to_compare_skips_the_llm(conn, monkeypatch):
    cid = insert_row(conn, "candidates", {"role_id": create_role(conn, "Intern")})
    calls = fake(monkeypatch, flag())
    assert consistency.run_consistency(conn, cid) == [] and calls == []


def test_no_more_than_five_flags(conn, candidate_id, monkeypatch):
    fake(monkeypatch, *[flag()] * 8)
    assert len(consistency.run_consistency(conn, candidate_id)) == 5


def test_llm_failure_is_passed_on_and_keeps_old_flags(conn, candidate_id, monkeypatch):
    fake(monkeypatch, flag())
    consistency.run_consistency(conn, candidate_id)

    def broken(*a, **k):
        raise LLMError("down")

    monkeypatch.setattr(consistency, "call_llm_json", broken)
    with pytest.raises(LLMError):
        consistency.run_consistency(conn, candidate_id)
    assert len(list_rows(conn, "flags", candidate_id=candidate_id)) == 1
