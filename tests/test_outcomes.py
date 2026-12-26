# test_outcomes.py
# Tests the outcomes comparison: recording how a hire went (only after an offer), the rank correlation, the verdict,
# the honest "too few" answer, and the routes.
# It exists because this report tells an employer whether the scores meant anything, so the maths must be right.
import pytest
from backend import outcomes, stages
from db.database import insert_row, list_rows
from tests.test_report import add_candidate, client, conn, role_id  # noqa: F401


def hired(conn, role_id, skill, outcome=None):
    """A scored candidate who was shortlisted, held a conversation and got an offer. Optionally with an outcome."""
    cid = add_candidate(conn, role_id, skill=skill)
    insert_row(conn, "decisions", {"candidate_id": cid, "decision": "shortlist", "by_human": "Ravi"})
    stages.set_stage(conn, cid, "conversation")
    stages.set_stage(conn, cid, "offer")
    if outcome:
        outcomes.record(conn, cid, outcome, "Ravi")
    return cid


# ---- the maths ----
def test_ranks_share_the_average_for_ties():
    assert outcomes._ranks([10, 20, 20, 30]) == [1.0, 2.5, 2.5, 4.0]
    assert outcomes._ranks([5]) == [1.0] and outcomes._ranks([]) == []


@pytest.mark.parametrize("xs,ys,expected", [
    ([1, 2, 3, 4], [10, 20, 30, 40], 1.0), ([1, 2, 3, 4], [40, 30, 20, 10], -1.0),
    ([1, 2, 3, 4], [1, 3, 2, 4], 0.8), ([1, 2, 3], [5, 5, 5], None), ([1], [1], None), ([], [], None)])
def test_rank_correlation(xs, ys, expected):
    assert outcomes.rank_correlation(xs, ys) == expected


def test_rank_correlation_refuses_lists_of_different_length():
    assert outcomes.rank_correlation([1, 2], [1]) is None


# ---- recording ----
def test_outcome_is_recorded_only_after_an_offer(conn, role_id):
    cid = add_candidate(conn, role_id, skill=4)
    with pytest.raises(outcomes.OutcomeError) as error:
        outcomes.record(conn, cid, "good")
    assert error.value.kind == "conflict"
    insert_row(conn, "decisions", {"candidate_id": cid, "decision": "shortlist", "by_human": "Ravi"})
    stages.set_stage(conn, cid, "conversation")
    with pytest.raises(outcomes.OutcomeError):
        outcomes.record(conn, cid, "good")  # a conversation is not an offer


def test_unknown_outcome_and_missing_candidate(conn, role_id):
    cid = hired(conn, role_id, 4)
    with pytest.raises(outcomes.OutcomeError) as error:
        outcomes.record(conn, cid, "great")
    assert error.value.kind == "bad_input"
    with pytest.raises(outcomes.OutcomeError) as error:
        outcomes.record(conn, 999, "good")
    assert error.value.kind == "not_found"


def test_recording_again_changes_the_outcome_and_keeps_one_row(conn, role_id):
    cid = hired(conn, role_id, 4)
    outcomes.record(conn, cid, "good", "Ravi")
    row = outcomes.record(conn, cid, "poor", "Meera")
    assert row["outcome"] == "poor" and row["by_human"] == "Meera" and len(list_rows(conn, "candidate_outcomes")) == 1
    assert [r["action"] for r in list_rows(conn, "audit_log") if r["action"] == "outcome_recorded"] == ["outcome_recorded"] * 2


def test_outcomes_are_deleted_with_the_candidate(conn, role_id):
    cid = hired(conn, role_id, 4, "good")
    conn.execute("DELETE FROM candidates WHERE id = ?", (cid,))
    assert list_rows(conn, "candidate_outcomes") == []


# ---- the report ----
def test_report_with_no_outcomes_is_empty_and_too_few(conn, role_id):
    result = outcomes.report(conn, role_id)
    assert result["n_hires"] == 0 and result["verdict"] == "too_few" and result["rank_correlation"] is None


def test_report_says_too_few_under_five_scored_hires(conn, role_id):
    for skill, outcome in [(5, "good"), (4, "good"), (2, "poor"), (1, "poor")]:
        hired(conn, role_id, skill, outcome)
    result = outcomes.report(conn, role_id)
    assert result["n_compared"] == 4 and result["verdict"] == "too_few" and result["rank_correlation"] == 0.89


def test_report_agrees_when_higher_scores_did_better(conn, role_id):
    for skill, outcome in [(5, "good"), (4.5, "good"), (3, "mixed"), (2, "poor"), (1, "poor")]:
        hired(conn, role_id, skill, outcome)
    result = outcomes.report(conn, role_id)
    assert result["verdict"] == "agrees" and result["rank_correlation"] > 0.9
    assert result["mean_score_by_outcome"]["good"] > result["mean_score_by_outcome"]["poor"]


def test_report_does_not_agree_when_scores_were_unrelated_or_backwards(conn, role_id):
    for skill, outcome in [(5, "poor"), (4.5, "poor"), (3, "mixed"), (2, "good"), (1, "good")]:
        hired(conn, role_id, skill, outcome)
    result = outcomes.report(conn, role_id)
    assert result["verdict"] == "does_not_agree" and result["rank_correlation"] < 0


def test_hire_without_a_score_is_listed_but_left_out_of_the_numbers(conn, role_id):
    hired(conn, role_id, None, "good")
    result = outcomes.report(conn, role_id)
    assert result["n_hires"] == 1 and result["n_compared"] == 0 and result["hires"][0]["final_percent"] is None


def test_report_is_blind_and_carries_the_caution(conn, role_id):
    cid = add_candidate(conn, role_id, skill=4, name="Asha Rao")
    insert_row(conn, "decisions", {"candidate_id": cid, "decision": "shortlist", "by_human": "Ravi"})
    stages.set_stage(conn, cid, "conversation")
    stages.set_stage(conn, cid, "offer")
    outcomes.record(conn, cid, "good")
    result = outcomes.report(conn, role_id)
    assert "Asha" not in str(result) and result["hires"][0]["label"] == f"Candidate #{cid}"
    assert "did not hire" in result["note"]


# ---- routes ----
def test_routes_record_and_report(client, conn, role_id):
    cid = hired(conn, role_id, 4)
    assert client.post(f"/report/{role_id}/{cid}/outcome", json={"outcome": "good", "by_human": "Ravi"}).json() == {
        "candidate_id": cid, "outcome": "good"}
    body = client.get(f"/report/{role_id}/outcomes").json()
    assert body["n_hires"] == 1 and body["hires"][0]["outcome"] == "good"


def test_route_error_codes(client, conn, role_id):
    cid = add_candidate(conn, role_id, skill=4)
    assert client.post(f"/report/{role_id}/{cid}/outcome", json={"outcome": "good"}).status_code == 409
    assert client.post(f"/report/{role_id}/{cid}/outcome", json={"outcome": "great"}).status_code == 400
    assert client.post(f"/report/{role_id}/999/outcome", json={"outcome": "good"}).status_code == 404
    assert client.get("/report/999/outcomes").status_code == 404


def test_outcome_routes_need_the_employer_token(client, role_id, monkeypatch):
    monkeypatch.setenv("EMPLOYER_TOKEN", "secret")
    assert client.get(f"/report/{role_id}/outcomes").status_code == 401
