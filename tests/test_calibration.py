# test_calibration.py
# Tests employer calibration: saving samples, the gap numbers, the verdict, the routes, and failure handling.
# It exists because this feature tells an employer whether to trust the agent's scores; a wrong gap would mislead.
# The scorer is replaced by a fake, so no LLM key or network is needed.
import pytest
from backend import calibration
from backend.llm import LLMError
from backend.scoring import ScoreItem
from db.database import create_role, list_rows
from tests.test_report import client, conn, role_id  # noqa: F401


def fake_scorer(scores):
    """A scorer that returns the given scores in order (None = not enough evidence)."""
    queue = list(scores)

    def run(plan, title, evidence):
        quality = next(iter(evidence))
        value = queue.pop(0)
        return [ScoreItem(quality=quality, score=value, confidence="medium", reason="Because [#1].",
                          evidence_ids=[1])]
    return run


def add(conn, role_id, human, quality="skill", answer="I posted daily and fixed the bug."):
    return calibration.add_sample(conn, role_id, quality, answer, human)


# ---- adding samples ----
def test_add_sample_saves_and_redacts(conn, role_id):
    row = add(conn, role_id, 3.5, answer="Email me at ravi@example.com. I posted daily.")
    assert row["human_score"] == 3.5 and "ravi@example.com" not in row["answer_text"]
    assert row["scored"] == 0 and row["agent_score"] is None


@pytest.mark.parametrize("quality,answer,score", [
    ("nonsense", "text", 3), ("skill", "   ", 3), ("skill", "text", 6), ("skill", "text", -1),
    ("skill", "text", 2.3), ("skill", "text", "abc"), ("skill", "text", None), ("clear_need", "text", 3),
    ("skill", "x" * 3001, 3)])
def test_bad_input_is_refused(conn, role_id, quality, answer, score):
    with pytest.raises(calibration.CalibrationError) as error:
        calibration.add_sample(conn, role_id, quality, answer, score)
    assert error.value.kind == "bad_input"


def test_unknown_role_and_sample_limit(conn, role_id):
    with pytest.raises(calibration.CalibrationError) as error:
        calibration.add_sample(conn, 999, "skill", "text", 3)
    assert error.value.kind == "not_found"
    for _ in range(calibration.MAX_SAMPLES):
        add(conn, role_id, 3)
    with pytest.raises(calibration.CalibrationError) as error:
        add(conn, role_id, 3)
    assert error.value.kind == "conflict"


def test_delete_sample_and_missing_sample(conn, role_id):
    sample = add(conn, role_id, 3)
    calibration.delete_sample(conn, sample["id"])
    assert list_rows(conn, "calibration_samples") == []
    with pytest.raises(calibration.CalibrationError):
        calibration.delete_sample(conn, sample["id"])


def test_samples_are_deleted_with_the_role(conn, role_id):
    add(conn, role_id, 3)
    conn.execute("DELETE FROM roles WHERE id = ?", (role_id,))
    assert list_rows(conn, "calibration_samples") == []


# ---- running and the gap ----
def test_close_agreement_gives_close_verdict(conn, role_id, monkeypatch):
    for human in (3, 4, 2):
        add(conn, role_id, human)
    monkeypatch.setattr(calibration, "run_scorer", fake_scorer([3.5, 4, 2]))
    result = calibration.run_calibration(conn, role_id)
    assert result["n_compared"] == 3 and result["mean_abs_gap"] == 0.17 and result["verdict"] == "close"
    assert result["within_half"] == 3 and result["by_quality"]["skill"]["n"] == 3


def test_agent_scoring_too_high_shows_positive_signed_gap_and_far_verdict(conn, role_id, monkeypatch):
    for human in (1, 1, 2):
        add(conn, role_id, human)
    monkeypatch.setattr(calibration, "run_scorer", fake_scorer([4, 4.5, 4]))
    result = calibration.run_calibration(conn, role_id)
    assert result["mean_signed_gap"] > 0 and result["verdict"] == "far" and result["within_half"] == 0


def test_some_gap_verdict(conn, role_id, monkeypatch):
    for human in (3, 3, 3):
        add(conn, role_id, human)
    monkeypatch.setattr(calibration, "run_scorer", fake_scorer([4, 4, 4]))
    assert calibration.run_calibration(conn, role_id)["verdict"] == "some_gap"


def test_fewer_than_three_compared_is_too_few(conn, role_id, monkeypatch):
    add(conn, role_id, 3)
    add(conn, role_id, 3)
    monkeypatch.setattr(calibration, "run_scorer", fake_scorer([3, 3]))
    result = calibration.run_calibration(conn, role_id)
    assert result["verdict"] == "too_few" and result["mean_abs_gap"] == 0


def test_not_enough_evidence_sample_is_listed_but_not_counted(conn, role_id, monkeypatch):
    for human in (3, 3, 3, 3):
        add(conn, role_id, human)
    monkeypatch.setattr(calibration, "run_scorer", fake_scorer([3, None, 3, 3]))
    result = calibration.run_calibration(conn, role_id)
    assert result["n_samples"] == 4 and result["n_compared"] == 3
    assert [s["gap"] for s in result["samples"]][1] is None


def test_report_before_running_has_no_gap(conn, role_id):
    add(conn, role_id, 3)
    result = calibration.report(conn, role_id)
    assert result["n_compared"] == 0 and result["mean_abs_gap"] is None and result["verdict"] == "too_few"


def test_run_without_samples_or_scorecard_is_refused(conn, role_id):
    with pytest.raises(calibration.CalibrationError) as error:
        calibration.run_calibration(conn, role_id)
    assert error.value.kind == "conflict"
    bare = create_role(conn, "No scorecard")
    add(conn, bare, 3)
    with pytest.raises(calibration.CalibrationError) as error:
        calibration.run_calibration(conn, bare)
    assert "scorecard" in str(error.value)


def test_llm_failure_keeps_finished_samples(conn, role_id, monkeypatch):
    add(conn, role_id, 3)
    add(conn, role_id, 3)
    calls = []

    def flaky(plan, title, evidence):
        calls.append(1)
        if len(calls) == 2:
            raise LLMError("down")
        return [ScoreItem(quality="skill", score=3, confidence="low", reason="ok [#1]", evidence_ids=[1])]
    monkeypatch.setattr(calibration, "run_scorer", flaky)
    with pytest.raises(LLMError):
        calibration.run_calibration(conn, role_id)
    assert [r["scored"] for r in list_rows(conn, "calibration_samples")] == [1, 0]


def test_run_writes_an_audit_row_without_free_text(conn, role_id, monkeypatch):
    add(conn, role_id, 3)
    monkeypatch.setattr(calibration, "run_scorer", fake_scorer([3]))
    calibration.run_calibration(conn, role_id)
    assert [r["action"] for r in list_rows(conn, "audit_log")] == ["calibration_run"]


# ---- routes ----
def test_routes_add_run_get_delete(client, role_id, monkeypatch):
    body = {"quality": "skill", "answer": "I fixed it.", "human_score": 4}
    sample = client.post(f"/calibration/{role_id}/samples", json=body).json()
    assert sample["human_score"] == 4
    monkeypatch.setattr(calibration, "run_scorer", fake_scorer([4]))
    assert client.post(f"/calibration/{role_id}/run").json()["n_compared"] == 1
    assert client.get(f"/calibration/{role_id}").json()["samples"][0]["agent_score"] == 4
    assert client.delete(f"/calibration/item/{sample['id']}").json() == {"deleted": True}
    assert client.get(f"/calibration/{role_id}").json()["n_samples"] == 0


def test_routes_error_codes(client, role_id, monkeypatch):
    assert client.get("/calibration/999").status_code == 404
    assert client.post(f"/calibration/{role_id}/samples", json={"quality": "skill", "answer": "", "human_score": 3}).status_code == 400
    assert client.post(f"/calibration/{role_id}/run").status_code == 409
    assert client.delete("/calibration/item/999").status_code == 404
    client.post(f"/calibration/{role_id}/samples", json={"quality": "skill", "answer": "x", "human_score": 3})

    def down(plan, title, evidence):
        raise LLMError("down")
    monkeypatch.setattr(calibration, "run_scorer", down)
    response = client.post(f"/calibration/{role_id}/run")
    assert response.status_code == 502 and "down" not in response.text


def test_routes_need_the_employer_token(client, role_id, monkeypatch):
    monkeypatch.setenv("EMPLOYER_TOKEN", "secret")
    assert client.get(f"/calibration/{role_id}").status_code == 401
    assert client.get(f"/calibration/{role_id}", headers={"X-Employer-Token": "secret"}).status_code == 200
