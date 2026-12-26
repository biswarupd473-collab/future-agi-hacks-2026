# test_candidate_qa.py
# Tests the candidate "ask us anything" lookup: topic matching, answers only from the intake, honest "I don't know",
# the per-role switch, the route, and the intake setting. No LLM is involved, which is the point of this feature.
# It exists because a wrong answer here would be a false promise about pay or hours.
import json
import pytest
from backend import candidate_qa, realism
from backend.intake import IntakeError
from db.database import create_role, list_rows, update_row
from tests.test_interview import client, conn, fake_llm, role_id, scored, start, token  # noqa: F401

CONDITIONS = {"pay_range": "200 per day", "hours": "20 per week", "location": "On site, Pune", "start_date": "1 March",
              "must_haves": "Polite", "deal_breakers": "Late replies"}


def role_with(conn, **extra):
    return create_role(conn, "Shop assistant", conditions={**CONDITIONS, **extra})


# ---- topics ----
@pytest.mark.parametrize("question,topics", [
    ("What is the salary?", ["pay"]), ("How many hours a week?", ["hours"]), ("Is it remote?", ["location"]),
    ("When would I start?", ["start"]), ("What is the pay and where is the office?", ["pay", "location"]),
    ("Do you offer training?", []), ("What is the weather like?", []), ("Tell me about the paycheck policy", [])])
def test_topics_are_matched_as_whole_words(question, topics):
    assert candidate_qa.topics_in(question) == topics


# ---- answers ----
def test_answers_come_only_from_the_intake(conn):
    rid = role_with(conn)
    assert candidate_qa.answer(conn, rid, "What is the pay?") == {
        "answer": "The pay range given by the employer is: 200 per day.", "topics": ["pay"], "known": True}
    assert "20 per week" in candidate_qa.answer(conn, rid, "How many hours?")["answer"]
    assert "Pune" in candidate_qa.answer(conn, rid, "Where is the job?")["answer"]
    assert "1 March" in candidate_qa.answer(conn, rid, "When do I start?")["answer"]


def test_several_topics_are_answered_together(conn):
    answer = candidate_qa.answer(conn, role_with(conn), "What is the pay and the location?")["answer"]
    assert "200 per day" in answer and "Pune" in answer


def test_unknown_questions_get_an_honest_dont_know(conn):
    result = candidate_qa.answer(conn, role_with(conn), "Will I get a laptop?")
    assert result == {"answer": candidate_qa.UNKNOWN, "topics": [], "known": False}


def test_a_blank_intake_field_is_not_guessed(conn):
    result = candidate_qa.answer(conn, role_with(conn, pay_range=""), "What is the salary?")
    assert result["answer"] == candidate_qa.UNKNOWN and result["topics"] == ["pay"] and result["known"] is False


def test_half_known_questions_say_what_is_missing(conn):
    result = candidate_qa.answer(conn, role_with(conn, pay_range=""), "What is the pay and the location?")
    assert "Pune" in result["answer"] and "I don't know" in result["answer"] and result["known"] is True


def test_must_haves_and_deal_breakers_are_never_revealed(conn):
    rid = role_with(conn)
    for question in ("What are the must-haves?", "What are the deal-breakers?", "How is my score calculated?"):
        assert candidate_qa.answer(conn, rid, question)["answer"] == candidate_qa.UNKNOWN


@pytest.mark.parametrize("question", ["", "   ", None, "x" * 301])
def test_empty_or_long_questions_are_refused(conn, question):
    with pytest.raises(candidate_qa.QAError):
        candidate_qa.answer(conn, role_with(conn), question)


# ---- the setting ----
@pytest.mark.parametrize("raw,expected", [("", ""), (None, ""), ("0", ""), ("off", ""), ("1", "1"), ("On", "1"), ("yes", "1")])
def test_clean_candidate_qa(raw, expected):
    assert realism.clean_candidate_qa(raw) == expected


def test_clean_candidate_qa_refuses_other_text():
    with pytest.raises(IntakeError):
        realism.clean_candidate_qa("maybe")


def test_the_feature_is_off_unless_the_role_switches_it_on(conn):
    assert realism.candidate_qa_enabled(conn, role_with(conn)) is False
    assert realism.candidate_qa_enabled(conn, role_with(conn, candidate_qa="1")) is True


# ---- the route ----
def set_conditions(conn, role_id, **conditions):
    update_row(conn, "roles", role_id, {"conditions_json": json.dumps(conditions)})


def test_route_answers_when_switched_on(client, conn, role_id, token):
    set_conditions(conn, role_id, **CONDITIONS, candidate_qa="1")
    first = start(client, token)
    assert first["qa_enabled"] is True
    body = client.post(f"/interview/{token}/ask", json={"session_key": first["session_key"], "question": "What are the hours?"}).json()
    assert body["known"] is True and "20 per week" in body["answer"]
    assert list_rows(conn, "audit_log") == []  # the question is not stored or logged


def test_route_is_404_when_not_switched_on(client, conn, role_id, token):
    set_conditions(conn, role_id, **CONDITIONS)
    first = start(client, token)
    assert first["qa_enabled"] is False
    response = client.post(f"/interview/{token}/ask", json={"session_key": first["session_key"], "question": "Pay?"})
    assert response.status_code == 404


def test_route_needs_a_valid_session_and_a_real_question(client, conn, role_id, token):
    set_conditions(conn, role_id, **CONDITIONS, candidate_qa="1")
    key = start(client, token)["session_key"]
    assert client.post(f"/interview/{token}/ask", json={"session_key": "wrong", "question": "Pay?"}).status_code == 403
    assert client.post(f"/interview/{token}/ask", json={"session_key": key, "question": "  "}).status_code == 400
    assert client.post("/interview/nope/ask", json={"session_key": key, "question": "Pay?"}).status_code == 404
