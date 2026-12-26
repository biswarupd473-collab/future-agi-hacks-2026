# test_references.py
# Tests the employer's strong and weak reference answers: saving, replacing, input checks, the routes, and that the
# scorer and calibration receive them as a yardstick (and nothing is sent when none are saved).
# It exists because these examples change the payload every scorer call sees.
import json
import pytest
from backend import calibration, references, scoring
from backend.scoring import ScoreItem, ScoreResult
from db.database import list_rows
from tests.test_report import add_candidate, client, conn, role_id  # noqa: F401


# ---- saving ----
def test_set_reference_saves_redacted_text(conn, role_id):
    row = references.set_reference(conn, role_id, "skill", "strong", "Write to ravi@example.com. I fixed it in one hour.")
    assert row["level"] == "strong" and "ravi@example.com" not in row["answer_text"]


def test_saving_again_replaces_instead_of_adding(conn, role_id):
    references.set_reference(conn, role_id, "skill", "weak", "first")
    references.set_reference(conn, role_id, "skill", "weak", "second")
    rows = list_rows(conn, "reference_answers")
    assert len(rows) == 1 and rows[0]["answer_text"] == "second"


@pytest.mark.parametrize("quality,level,answer", [
    ("nonsense", "strong", "x"), ("clear_need", "strong", "x"), ("skill", "medium", "x"),
    ("skill", "strong", "   "), ("skill", "strong", "x" * 1501)])
def test_bad_input_is_refused(conn, role_id, quality, level, answer):
    with pytest.raises(references.ReferenceError) as error:
        references.set_reference(conn, role_id, quality, level, answer)
    assert error.value.kind == "bad_input"


def test_unknown_role_is_refused(conn):
    with pytest.raises(references.ReferenceError) as error:
        references.set_reference(conn, 999, "skill", "strong", "x")
    assert error.value.kind == "not_found"


def test_remove_reference_and_missing_reference(conn, role_id):
    references.set_reference(conn, role_id, "skill", "strong", "x")
    references.remove_reference(conn, role_id, "skill", "strong")
    assert list_rows(conn, "reference_answers") == []
    with pytest.raises(references.ReferenceError):
        references.remove_reference(conn, role_id, "skill", "strong")


def test_references_are_deleted_with_the_role(conn, role_id):
    references.set_reference(conn, role_id, "skill", "strong", "x")
    conn.execute("DELETE FROM roles WHERE id = ?", (role_id,))
    assert list_rows(conn, "reference_answers") == []


def test_listing_and_grouping(conn, role_id):
    references.set_reference(conn, role_id, "calm", "weak", "w")
    references.set_reference(conn, role_id, "skill", "weak", "sw")
    references.set_reference(conn, role_id, "skill", "strong", "ss")
    assert [(r["quality"], r["level"]) for r in references.list_for_role(conn, role_id)] == [
        ("skill", "strong"), ("skill", "weak"), ("calm", "weak")]
    assert references.by_quality(conn, role_id) == {"skill": {"strong": "ss", "weak": "sw"}, "calm": {"weak": "w"}}
    assert references.by_quality(conn, 999) == {}


# ---- the scorer gets them ----
def capture_payloads(monkeypatch):
    """Replace the scorer LLM call; return the list of payloads it was sent."""
    seen = []

    def fake(system, messages, schema, **kw):
        if schema is ScoreResult:
            payload = json.loads(messages[0]["content"])
            seen.append(payload)
            quality, data = next(iter(payload["qualities"].items()))
            return ScoreResult(scores=[ScoreItem(quality=quality, score=4, confidence="high",
                                                 reason=f"Shown [#{data['evidence'][0]['id']}].",
                                                 evidence_ids=[data["evidence"][0]["id"]])])
        from backend.scoring import CheckResult
        return CheckResult(checks=[])
    monkeypatch.setattr(scoring, "call_llm_json", fake)
    return seen


def test_scorer_payload_includes_the_references_of_that_quality_only(conn, role_id, monkeypatch):
    references.set_reference(conn, role_id, "skill", "strong", "A strong example")
    references.set_reference(conn, role_id, "calm", "weak", "A calm weak example")
    seen = capture_payloads(monkeypatch)
    scoring.score_candidate(conn, add_candidate(conn, role_id, skill=None))
    skill_payload = seen[0]["qualities"]["skill"]
    assert skill_payload["reference_examples"] == {"strong": "A strong example"}
    assert "calm" not in json.dumps(skill_payload)


def test_scorer_payload_has_no_references_key_when_none_are_saved(conn, role_id, monkeypatch):
    seen = capture_payloads(monkeypatch)
    scoring.score_candidate(conn, add_candidate(conn, role_id, skill=None))
    assert "reference_examples" not in seen[0]["qualities"]["skill"]


def test_the_score_prompt_tells_the_model_how_to_use_references():
    from backend.llm import load_prompt
    prompt = load_prompt("score")
    assert "reference_examples" in prompt and "never cite them" in prompt


def test_calibration_uses_the_same_references(conn, role_id, monkeypatch):
    references.set_reference(conn, role_id, "skill", "weak", "A weak example")
    seen = []

    def fake(plan, title, evidence):
        seen.append(plan["references"])
        return [ScoreItem(quality="skill", score=3, confidence="low", reason="ok [#1]", evidence_ids=[1])]
    monkeypatch.setattr(calibration, "run_scorer", fake)
    calibration.add_sample(conn, role_id, "skill", "I fixed it", 3)
    result = calibration.run_calibration(conn, role_id)
    assert seen == [{"skill": {"weak": "A weak example"}}]
    assert result["references"] == [{"quality": "skill", "level": "weak", "answer": "A weak example"}]


# ---- routes ----
def test_routes_save_list_and_delete(client, role_id):
    body = {"quality": "skill", "level": "strong", "answer": "I fixed it in an hour."}
    assert client.put(f"/calibration/{role_id}/reference", json=body).json()["level"] == "strong"
    assert client.get(f"/calibration/{role_id}").json()["references"][0]["answer"] == "I fixed it in an hour."
    assert client.delete(f"/calibration/{role_id}/reference/skill/strong").json() == {"deleted": True}
    assert client.get(f"/calibration/{role_id}").json()["references"] == []


def test_routes_error_codes(client, role_id):
    assert client.put(f"/calibration/{role_id}/reference", json={"quality": "skill", "level": "x", "answer": "a"}).status_code == 400
    assert client.put("/calibration/999/reference", json={"quality": "skill", "level": "weak", "answer": "a"}).status_code == 404
    assert client.delete(f"/calibration/{role_id}/reference/skill/weak").status_code == 404
