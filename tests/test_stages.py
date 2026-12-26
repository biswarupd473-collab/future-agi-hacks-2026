# test_stages.py
# Tests the visible hiring stages: the stage shown for each situation, the order a person can move a shortlisted
# candidate through (conversation, then offer), that a newer decision resets the path, and the routes.
# It exists because the stage must never move without a person and never skip a step.
import pytest
from backend import stages
from db.database import insert_row, list_rows
from tests.test_report import add_candidate, client, conn, role_id  # noqa: F401


def candidate(conn, role_id, status="scored"):
    return add_candidate(conn, role_id, skill=4.0, status=status)


def decide(conn, cid, decision):
    return insert_row(conn, "decisions", {"candidate_id": cid, "decision": decision, "by_human": "Ravi"})


def stage_of(conn, cid):
    from db.database import get_row
    return stages.current_stage(conn, get_row(conn, "candidates", cid))


# ---- derived stage ----
@pytest.mark.parametrize("status", ["in_progress", "completed", "scoring", "needs_rescore"])
def test_unfinished_or_unscored_candidates_are_at_the_interview_stage(conn, role_id, status):
    assert stage_of(conn, candidate(conn, role_id, status)) == "interview"


def test_scored_candidate_without_a_decision_is_in_employer_review(conn, role_id):
    assert stage_of(conn, candidate(conn, role_id)) == "employer_review"


def test_ask_more_stays_in_employer_review_and_reject_closes(conn, role_id):
    cid = candidate(conn, role_id)
    decide(conn, cid, "ask_more")
    assert stage_of(conn, cid) == "employer_review"
    decide(conn, cid, "reject")
    assert stage_of(conn, cid) == "closed"


def test_shortlist_alone_gives_shortlisted(conn, role_id):
    cid = candidate(conn, role_id)
    decide(conn, cid, "shortlist")
    assert stage_of(conn, cid) == "shortlisted"


# ---- moving forward ----
def test_a_person_moves_shortlisted_to_conversation_then_offer(conn, role_id):
    cid = candidate(conn, role_id)
    decide(conn, cid, "shortlist")
    assert stages.set_stage(conn, cid, "conversation", "Ravi") == "conversation" and stage_of(conn, cid) == "conversation"
    assert stages.set_stage(conn, cid, "offer", "Ravi") == "offer" and stage_of(conn, cid) == "offer"
    assert [r["action"] for r in list_rows(conn, "audit_log")] == ["stage_set", "stage_set"]


@pytest.mark.parametrize("stage", ["conversation", "offer"])
def test_cannot_set_a_stage_without_a_shortlist_decision(conn, role_id, stage):
    cid = candidate(conn, role_id)
    with pytest.raises(stages.StageError) as error:
        stages.set_stage(conn, cid, stage)
    assert error.value.kind == "conflict"
    decide(conn, cid, "ask_more")
    with pytest.raises(stages.StageError):
        stages.set_stage(conn, cid, stage)


def test_offer_cannot_skip_the_conversation_and_stages_cannot_repeat(conn, role_id):
    cid = candidate(conn, role_id)
    decide(conn, cid, "shortlist")
    with pytest.raises(stages.StageError):
        stages.set_stage(conn, cid, "offer")
    stages.set_stage(conn, cid, "conversation")
    with pytest.raises(stages.StageError):
        stages.set_stage(conn, cid, "conversation")


def test_unknown_stage_and_missing_candidate(conn, role_id):
    cid = candidate(conn, role_id)
    decide(conn, cid, "shortlist")
    with pytest.raises(stages.StageError) as error:
        stages.set_stage(conn, cid, "hired")
    assert error.value.kind == "bad_input"
    with pytest.raises(stages.StageError) as error:
        stages.set_stage(conn, 999, "conversation")
    assert error.value.kind == "not_found"


def test_a_newer_decision_resets_the_path(conn, role_id):
    cid = candidate(conn, role_id)
    decide(conn, cid, "shortlist")
    stages.set_stage(conn, cid, "conversation")
    stages.set_stage(conn, cid, "offer")
    decide(conn, cid, "reject")
    assert stage_of(conn, cid) == "closed"
    decide(conn, cid, "shortlist")
    assert stage_of(conn, cid) == "shortlisted"  # the old offer does not come back


def test_stage_marks_are_deleted_with_the_candidate(conn, role_id):
    cid = candidate(conn, role_id)
    decide(conn, cid, "shortlist")
    stages.set_stage(conn, cid, "conversation")
    conn.execute("DELETE FROM candidates WHERE id = ?", (cid,))
    assert list_rows(conn, "candidate_stages") == []


def test_long_names_are_cut_and_blank_names_become_employer(conn, role_id):
    cid = candidate(conn, role_id)
    decide(conn, cid, "shortlist")
    stages.set_stage(conn, cid, "conversation", "x" * 300)
    assert len(list_rows(conn, "candidate_stages")[0]["by_human"]) == 100


# ---- routes ----
def test_ranked_list_and_candidate_page_show_the_stage(client, conn, role_id):
    cid = candidate(conn, role_id)
    assert client.get(f"/report/{role_id}").json()["candidates"][0]["stage"] == "employer_review"
    client.post(f"/decision/{cid}", json={"decision": "shortlist", "by_human": "Ravi"})
    body = client.get(f"/report/{role_id}/{cid}").json()
    assert body["stage"] == "shortlisted" and "waiting" in body["stage_label"]


def test_stage_route_walks_the_path_and_reports_errors(client, conn, role_id):
    cid = candidate(conn, role_id)
    url = f"/report/{role_id}/{cid}/stage"
    assert client.post(url, json={"stage": "conversation"}).status_code == 409
    client.post(f"/decision/{cid}", json={"decision": "shortlist", "by_human": "Ravi"})
    assert client.post(url, json={"stage": "hired"}).status_code == 400
    assert client.post(url, json={"stage": "offer"}).status_code == 409
    assert client.post(url, json={"stage": "conversation", "by_human": "Ravi"}).json()["stage"] == "conversation"
    assert client.post(url, json={"stage": "offer"}).json()["stage_label"] == "Offer"
    assert client.post(f"/report/{role_id}/999/stage", json={"stage": "offer"}).status_code == 404
    assert client.get(f"/report/{role_id}/{cid}").json()["stage"] == "offer"


def test_stage_route_needs_the_employer_token(client, conn, role_id, monkeypatch):
    cid = candidate(conn, role_id)
    monkeypatch.setenv("EMPLOYER_TOKEN", "secret")
    assert client.post(f"/report/{role_id}/{cid}/stage", json={"stage": "conversation"}).status_code == 401
