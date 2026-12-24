# test_scorecard.py
# Tests the role brief and scorecard: validation, fairness checks, generation, editing, approval.
# The LLM is replaced by a fake, so no key or network is needed.

import json

import pytest
from fastapi.testclient import TestClient

from backend import scorecard
from backend.deps import get_db
from backend.llm import LLMError
from backend.main import app
from backend.qualities import QUALITIES
from backend.scorecard import GeneratedPlan, RoleBrief, ScorecardError
from db.database import create_role, get_connection, insert_row, list_rows

WEIGHTS = {"clear_need": 10, "skill": 40, "experience": 10, "honesty": 10,
           "mindset": 10, "multitasking": 5, "calm": 5, "communication": 5, "collaboration": 5}


def make_plan(**changes) -> GeneratedPlan:
    """A valid fake LLM answer; keyword arguments replace parts of it."""
    data = {
        "brief": {"summary": "Helps run club events.", "responsibilities": ["Plan events"],
                  "must_haves": ["Communication"], "unknowns": ["Is travel needed?"]},
        "good_evidence": {key: [f"Example evidence for {key}"] for key in QUALITIES},
        "question_plan": {state: [f"Question for {state}?"] for state in scorecard.PLAN_STATES},
    }
    data.update(changes)
    return GeneratedPlan.model_validate(data)


@pytest.fixture
def conn():
    connection = get_connection(":memory:")
    yield connection
    connection.close()


@pytest.fixture
def role_id(conn):
    return create_role(conn, "Club member", conditions={"hours": "10/week"},
                       metrics={"success_measures": "3 events", "weights": WEIGHTS})


@pytest.fixture
def client(conn, monkeypatch):
    """Client with an in-memory database and a fake LLM that returns make_plan()."""
    app.dependency_overrides[get_db] = lambda: conn
    monkeypatch.setattr(scorecard, "call_llm_json", lambda *a, **k: make_plan())
    yield TestClient(app)
    app.dependency_overrides.clear()


# ---- weights ----

def test_normalize_weights_sums_to_100():
    result = scorecard.normalize_weights(WEIGHTS)
    assert abs(sum(result.values()) - 100) < 0.1
    assert result["skill"] == 40.0


def test_normalize_weights_errors():
    with pytest.raises(ScorecardError, match="missing"):
        scorecard.normalize_weights({"skill": 10})
    with pytest.raises(ScorecardError, match="zero"):
        scorecard.normalize_weights({key: 0 for key in QUALITIES})


# ---- scorecard checks ----

def test_valid_scorecard_is_built_with_names_and_weights():
    card = scorecard.build_scorecard(make_plan(), scorecard.normalize_weights(WEIGHTS))
    assert set(card.qualities) == set(QUALITIES)
    assert card.qualities["skill"].name == QUALITIES["skill"]
    assert card.weights["skill"] == 40.0


@pytest.mark.parametrize("bad_question", [
    "How old are you?", "Are you married?", "What is your gender?",
    "Which college did you go to?", "Do you have children?", "What is your religion?"])
def test_questions_about_protected_topics_are_rejected(bad_question):
    plan = make_plan(question_plan={s: ["Fine question?"] for s in scorecard.PLAN_STATES}
                     | {"BACKGROUND": [bad_question]})
    with pytest.raises(ValueError, match="fairness"):
        scorecard.build_scorecard(plan, scorecard.normalize_weights(WEIGHTS))


def test_protected_topic_in_good_evidence_is_rejected():
    evidence = {key: ["Shows skill"] for key in QUALITIES} | {"experience": ["Is male and energetic"]}
    with pytest.raises(ValueError, match="fairness"):
        scorecard.build_scorecard(make_plan(good_evidence=evidence), scorecard.normalize_weights(WEIGHTS))


def test_normal_words_are_not_flagged_by_fairness_check():
    plan = make_plan(question_plan={s: ["Tell me about the average day managing a message stage?"]
                                    for s in scorecard.PLAN_STATES})
    scorecard.build_scorecard(plan, scorecard.normalize_weights(WEIGHTS))


def test_scorecard_needs_all_states_and_all_qualities():
    weights = scorecard.normalize_weights(WEIGHTS)
    missing_state = make_plan(question_plan={"BACKGROUND": ["Q?"]})
    with pytest.raises(ValueError):
        scorecard.build_scorecard(missing_state, weights)
    empty_evidence = make_plan(good_evidence={"skill": ["x"]})
    with pytest.raises(ValueError):
        scorecard.build_scorecard(empty_evidence, weights)
    blank_questions = make_plan(question_plan={s: ["   "] for s in scorecard.PLAN_STATES})
    with pytest.raises(ValueError):
        scorecard.build_scorecard(blank_questions, weights)


def test_brief_needs_a_summary():
    with pytest.raises(ValueError):
        RoleBrief(summary="   ")


# ---- generate / get ----

def test_generate_stores_brief_and_scorecard(client, conn, role_id):
    body = client.post(f"/employer/generate/{role_id}").json()
    assert body["approved"] is False
    assert body["brief"]["summary"] == "Helps run club events."
    assert body["brief"]["unknowns"] == ["Is travel needed?"]
    assert body["scorecard"]["weights"]["skill"] == 40.0
    assert len(list_rows(conn, "scorecards")) == 1
    assert client.get(f"/employer/brief/{role_id}").json() == body


def test_get_before_generation_shows_nulls(client, role_id):
    body = client.get(f"/employer/brief/{role_id}").json()
    assert body["brief"] is None and body["scorecard"] is None and body["approved"] is False


def test_unknown_role_gives_404(client):
    assert client.get("/employer/brief/999").status_code == 404
    assert client.post("/employer/generate/999").status_code == 404
    assert client.post("/employer/approve/999").status_code == 404


def test_generate_without_weights_asks_for_them(client, conn):
    bare = create_role(conn, "No weights", metrics={"success_measures": "x"})
    response = client.post(f"/employer/generate/{bare}")
    assert response.status_code == 400 and "Weights" in response.json()["detail"]


def test_generate_passes_intake_text_to_llm_as_data(client, conn, role_id, monkeypatch):
    insert_row(conn, "role_files", {"role_id": role_id, "type": "text", "extracted_text": "Needs Excel"})
    seen = {}

    def spy(system, messages, schema, **kw):
        seen["system"], seen["message"] = system, messages[0]["content"]
        return make_plan()

    monkeypatch.setattr(scorecard, "call_llm_json", spy)
    client.post(f"/employer/generate/{role_id}")
    assert "Needs Excel" in seen["message"] and "Club member" in seen["message"]
    assert "Never invent facts" in seen["system"]


def test_very_long_intake_is_cut_to_the_limit(conn, role_id):
    insert_row(conn, "role_files", {"role_id": role_id, "type": "text", "extracted_text": "x" * 100000})
    role = {"id": role_id, "title": "T", "conditions_json": "{}", "metrics_json": "{}"}
    assert len(scorecard._intake_for_prompt(conn, role)) == scorecard.MAX_INTAKE_TEXT_CHARS


def test_llm_failure_gives_502_and_saves_nothing(client, conn, role_id, monkeypatch):
    def broken(*a, **k):
        raise LLMError("The LLM is down.")

    monkeypatch.setattr(scorecard, "call_llm_json", broken)
    response = client.post(f"/employer/generate/{role_id}")
    assert response.status_code == 502 and "down" in response.json()["detail"]
    assert list_rows(conn, "scorecards") == []


def test_unfair_generated_plan_is_refused_and_not_saved(client, conn, role_id, monkeypatch):
    bad = make_plan(question_plan={s: ["Q?"] for s in scorecard.PLAN_STATES} | {"SITUATIONS": ["How old are you?"]})
    monkeypatch.setattr(scorecard, "call_llm_json", lambda *a, **k: bad)
    response = client.post(f"/employer/generate/{role_id}")
    assert response.status_code == 400 and "fairness" in response.json()["detail"]
    assert list_rows(conn, "scorecards") == []


# ---- approve ----

def test_cannot_approve_before_generation(client, role_id):
    response = client.post(f"/employer/approve/{role_id}")
    assert response.status_code == 409


def test_approve_after_generation(client, role_id):
    client.post(f"/employer/generate/{role_id}")
    assert client.post(f"/employer/approve/{role_id}").json()["approved"] is True
    assert client.get(f"/employer/brief/{role_id}").json()["approved"] is True


def test_regenerating_resets_approval_and_keeps_one_scorecard(client, conn, role_id):
    client.post(f"/employer/generate/{role_id}")
    client.post(f"/employer/approve/{role_id}")
    body = client.post(f"/employer/generate/{role_id}").json()
    assert body["approved"] is False
    assert len(list_rows(conn, "scorecards")) == 1


# ---- edit ----

def edited_payload(client, role_id):
    body = client.post(f"/employer/generate/{role_id}").json()
    return {"brief": body["brief"], "scorecard": body["scorecard"]}


def test_edit_saves_changes_and_resets_approval(client, role_id):
    payload = edited_payload(client, role_id)
    client.post(f"/employer/approve/{role_id}")
    payload["brief"]["summary"] = "Edited summary"
    payload["scorecard"]["weights"]["skill"] = 80
    body = client.put(f"/employer/brief/{role_id}", json=payload).json()
    assert body["brief"]["summary"] == "Edited summary"
    assert body["approved"] is False
    assert abs(sum(body["scorecard"]["weights"].values()) - 100) < 0.1
    assert body["scorecard"]["weights"]["skill"] > 40


def test_edit_with_unfair_question_is_refused(client, role_id):
    payload = edited_payload(client, role_id)
    payload["scorecard"]["question_plan"]["BACKGROUND"] = ["What is your gender?"]
    response = client.put(f"/employer/brief/{role_id}", json=payload)
    assert response.status_code == 400 and "fairness" in response.json()["detail"]


@pytest.mark.parametrize("change", [
    lambda p: p.pop("brief"),
    lambda p: p["brief"].update(summary=""),
    lambda p: p["scorecard"]["weights"].update(skill=-5),
    lambda p: p["scorecard"]["weights"].update({k: 0 for k in QUALITIES}),
    lambda p: p["scorecard"]["qualities"].pop("honesty"),
    lambda p: p["scorecard"]["question_plan"].pop("MULTITASK"),
])
def test_bad_edits_are_refused_with_message(client, role_id, change):
    payload = edited_payload(client, role_id)
    change(payload)
    response = client.put(f"/employer/brief/{role_id}", json=payload)
    assert response.status_code == 400
    assert isinstance(response.json()["detail"], str)


def test_edit_with_non_object_body_is_refused(client, role_id):
    assert client.put(f"/employer/brief/{role_id}", json=[1, 2]).status_code == 422
    assert client.put(f"/employer/brief/{role_id}", json={}).status_code == 400


def test_saved_json_is_valid_json_in_database(client, conn, role_id):
    client.post(f"/employer/generate/{role_id}")
    row = list_rows(conn, "scorecards")[0]
    assert set(json.loads(row["qualities_json"])) == set(QUALITIES)
    assert set(json.loads(row["question_plan_json"])) == set(scorecard.PLAN_STATES)


# ---- the 8 candidate qualities (communication and collaboration were added later) ----
def test_clear_need_weight_is_optional_and_counts_as_zero():
    without = {key: 10 for key in QUALITIES if key != "clear_need"}
    result = scorecard.normalize_weights(without)
    assert result["clear_need"] == 0 and abs(sum(result.values()) - 100) < 0.1


def test_a_missing_candidate_quality_is_still_an_error():
    without = {key: 10 for key in QUALITIES if key not in ("clear_need", "collaboration")}
    with pytest.raises(ScorecardError, match="missing"):
        scorecard.normalize_weights(without)


def test_every_interview_stage_points_only_at_known_qualities():
    from backend.qualities import CANDIDATE_QUALITIES, STATE_QUALITIES
    assert {"communication", "collaboration"} <= set(CANDIDATE_QUALITIES)
    for state, keys in STATE_QUALITIES.items():
        assert keys and set(keys) <= set(CANDIDATE_QUALITIES), state


def test_role_saved_before_new_qualities_loads_with_them_filled_in(conn):
    """A scorecard saved with the old 7 qualities must still load, so interviews and reports do not crash."""
    role = create_role(conn, "Old role", conditions={}, metrics={"weights": WEIGHTS})
    old_keys = [k for k in QUALITIES if k not in ("communication", "collaboration")]
    insert_row(conn, "scorecards", {
        "role_id": role,
        "qualities_json": json.dumps({k: {"name": k, "good_evidence": ["x"]} for k in old_keys}),
        "weights_json": json.dumps({k: 10 for k in old_keys}),
        "question_plan_json": json.dumps({s: ["Q?"] for s in scorecard.PLAN_STATES}),
    })
    card = scorecard.load_plan(conn, role)["scorecard"]
    assert set(card["qualities"]) == set(QUALITIES) and set(card["weights"]) == set(QUALITIES)
    assert card["weights"]["collaboration"] == 0 and card["qualities"]["communication"]["good_evidence"] == []
