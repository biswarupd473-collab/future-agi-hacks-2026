# test_review.py
# Tests the human review queue: when an item opens, that it closes only through a person's decision with a
# reason, that nothing is rejected automatically, and the queue route with its evidence trail.
# It exists because this is the safety net that keeps low or doubtful scores from being final.
import json

import pytest

from backend import pipeline, review, scoring
from db.database import delete_row, insert_row, list_rows, update_row
from tests.test_report import add_candidate, client, conn, role_id  # noqa: F401


def summary(final):
    return {"final": final}


def row(quality="skill", score=4.0, confidence="high", checker="approved"):
    return {"quality": quality, "score": score, "confidence": confidence, "checker_status": checker}


# ---- threshold ----
def test_threshold_default_env_and_invalid(monkeypatch):
    monkeypatch.delenv("REVIEW_SCORE_THRESHOLD", raising=False)
    assert review.threshold() == 2.5
    monkeypatch.setenv("REVIEW_SCORE_THRESHOLD", "3.5")
    assert review.threshold() == 3.5
    for bad in ("abc", "-1", "9"):
        monkeypatch.setenv("REVIEW_SCORE_THRESHOLD", bad)
        assert review.threshold() == 2.5


# ---- reasons ----
def test_good_score_has_no_reasons():
    assert review.review_reasons([row()], summary(4.0), 2.5) == []


def test_low_final_no_score_low_confidence_and_checker_rejection():
    assert review.review_reasons([row()], summary(2.0), 2.5) == ["low_final"]
    assert review.review_reasons([], summary(None), 2.5) == ["no_score"]
    assert review.review_reasons([row(confidence="low")], summary(4.0), 2.5) == ["low_confidence:skill"]
    rejected = row("calm", None, None, "rejected")
    assert review.review_reasons([rejected], summary(4.0), 2.5) == ["checker_rejected:calm"]


def test_a_score_exactly_at_the_limit_is_not_queued():
    assert review.review_reasons([row()], summary(2.5), 2.5) == []


def test_insufficient_quality_alone_is_not_low_confidence():
    assert review.review_reasons([row("calm", None, None, "n/a")], summary(4.0), 2.5) == []


# ---- evaluate ----
def test_low_score_opens_one_item_and_audits_it(conn, role_id):
    cid = add_candidate(conn, role_id, skill=1.0)
    item = review.evaluate(conn, cid)
    assert item["status"] == "open" and json.loads(item["reasons_json"]) == ["low_final"]
    assert [r["action"] for r in list_rows(conn, "audit_log")] == ["review_opened"]


def test_strong_candidate_is_not_queued(conn, role_id):
    cid = add_candidate(conn, role_id, skill=4.5)
    assert review.evaluate(conn, cid) is None and list_rows(conn, "review_items") == []


def test_candidate_without_any_score_is_queued(conn, role_id):
    cid = add_candidate(conn, role_id, skill=None)
    assert json.loads(review.evaluate(conn, cid)["reasons_json"]) == ["no_score"]


def test_evaluating_twice_keeps_one_open_item_and_refreshes_reasons(conn, role_id):
    cid = add_candidate(conn, role_id, skill=1.0)
    first = review.evaluate(conn, cid)
    conn.execute("UPDATE scores SET score = 4.5 WHERE candidate_id = ? AND quality = 'skill'", (cid,))
    again = review.evaluate(conn, cid)
    assert again["id"] == first["id"] and again["status"] == "open" and json.loads(again["reasons_json"]) == []
    assert len(list_rows(conn, "review_items")) == 1


def test_candidate_with_a_decision_is_not_queued_again(conn, role_id):
    cid = add_candidate(conn, role_id, skill=1.0)
    insert_row(conn, "decisions", {"candidate_id": cid, "decision": "ask_more", "by_human": "Ravi"})
    assert review.evaluate(conn, cid) is None


def test_pipeline_queues_after_scoring_and_never_rejects(conn, role_id, monkeypatch):
    cid = add_candidate(conn, role_id, skill=1.0, status="completed")
    monkeypatch.setattr(pipeline.consistency, "run_consistency", lambda c, i: [])
    monkeypatch.setattr(pipeline.scoring, "score_candidate", lambda c, i: [])
    assert pipeline.run_for_candidate(conn, cid) == "scored"
    assert len(list_rows(conn, "review_items")) == 1
    assert list_rows(conn, "decisions") == []  # the queue never decides


# ---- closing through the decision route ----
def test_decision_for_a_queued_candidate_needs_a_reason(client, conn, role_id):
    cid = add_candidate(conn, role_id, skill=1.0)
    review.evaluate(conn, cid)
    response = client.post(f"/decision/{cid}", json={"decision": "reject", "by_human": "Ravi"})
    assert response.status_code == 400 and "reason" in response.json()["detail"]
    assert list_rows(conn, "decisions") == [] and review.open_item(conn, cid) is not None


def test_decision_with_a_reason_closes_the_item(client, conn, role_id):
    cid = add_candidate(conn, role_id, skill=1.0)
    review.evaluate(conn, cid)
    response = client.post(f"/decision/{cid}", json={"decision": "ask_more", "by_human": "Ravi",
                                                     "reason": "Strong quote, wants a second look"})
    assert response.status_code == 200
    item = list_rows(conn, "review_items")[0]
    assert item["status"] == "closed" and item["close_reason"] == "Strong quote, wants a second look"
    assert item["decision_id"] == list_rows(conn, "decisions")[0]["id"] and item["closed_at"]


def test_audit_row_holds_a_hash_of_the_reason_not_the_text(client, conn, role_id):
    cid = add_candidate(conn, role_id, skill=1.0)
    review.evaluate(conn, cid)
    client.post(f"/decision/{cid}", json={"decision": "ask_more", "by_human": "Ravi", "reason": "private thoughts"})
    decision_row = [r for r in list_rows(conn, "audit_log") if r["action"] == "decision"][0]
    assert "private thoughts" not in decision_row["output_json"]
    assert json.loads(decision_row["output_json"])["review_id"] == list_rows(conn, "review_items")[0]["id"]


def test_decision_without_a_queue_item_needs_no_reason(client, conn, role_id):
    cid = add_candidate(conn, role_id, skill=4.5)
    assert client.post(f"/decision/{cid}", json={"decision": "shortlist", "by_human": "Ravi"}).status_code == 200


def test_over_long_reason_is_refused(client, conn, role_id):
    cid = add_candidate(conn, role_id, skill=4.5)
    response = client.post(f"/decision/{cid}", json={"decision": "shortlist", "reason": "x" * 501})
    assert response.status_code == 400 and list_rows(conn, "decisions") == []


def test_deleting_the_candidate_deletes_the_item_but_not_the_audit_row(conn, role_id):
    cid = add_candidate(conn, role_id, skill=1.0)
    review.evaluate(conn, cid)
    delete_row(conn, "candidates", cid)
    assert list_rows(conn, "review_items") == [] and len(list_rows(conn, "audit_log")) == 1


# ---- routes ----
def test_queue_route_shows_the_evidence_trail(client, conn, role_id):
    cid = add_candidate(conn, role_id, skill=1.0, name="Asha")
    review.evaluate(conn, cid)
    data = client.get(f"/report/{role_id}/reviews").json()
    assert data["threshold"] == 2.5 and len(data["items"]) == 1
    item = data["items"][0]
    assert item["reasons"] == ["low_final"] and item["label"] == f"Candidate #{cid}"
    skill = next(q for q in item["trail"] if q["quality"] == "skill")
    assert skill["evidence"][0]["quote"] == "I posted daily"
    assert "Asha" not in json.dumps(item)  # the queue stays name-blind


def test_queue_route_filters_by_status(client, conn, role_id):
    cid = add_candidate(conn, role_id, skill=1.0)
    review.evaluate(conn, cid)
    client.post(f"/decision/{cid}", json={"decision": "ask_more", "by_human": "Ravi", "reason": "ok"})
    assert client.get(f"/report/{role_id}/reviews").json()["items"] == []
    assert len(client.get(f"/report/{role_id}/reviews?status=closed").json()["items"]) == 1
    assert len(client.get(f"/report/{role_id}/reviews?status=all").json()["items"]) == 1
    assert client.get(f"/report/{role_id}/reviews?status=bogus").status_code == 400


def test_queue_route_unknown_role_is_404(client):
    assert client.get("/report/999/reviews").status_code == 404


def test_ranked_list_and_candidate_page_show_the_open_review(client, conn, role_id):
    cid = add_candidate(conn, role_id, skill=1.0)
    review.evaluate(conn, cid)
    assert client.get(f"/report/{role_id}").json()["candidates"][0]["review_open"] is True
    page = client.get(f"/report/{role_id}/{cid}").json()
    assert page["review"]["reasons"] == ["low_final"] and "reasons_json" not in page["review"]

# ---- must-have qualities ----
def test_must_have_missing_and_low_give_reasons_even_when_the_final_is_good():
    scores = [row("skill", 4.5), row("calm", None, None, "n/a"), row("honesty", 2.0)]
    reasons = review.review_reasons(scores, summary(4.0), 2.5, ["calm", "honesty", "skill", "mindset"])
    assert reasons == ["must_have_missing:calm", "must_have_low:honesty", "must_have_missing:mindset"]


def test_must_have_at_the_limit_is_fine_and_no_must_haves_changes_nothing():
    assert review.review_reasons([row("skill", 2.5)], summary(4.0), 2.5, ["skill"]) == []
    assert review.review_reasons([row("skill", 1.0)], summary(4.0), 2.5) == []


def test_missing_must_have_queues_a_strong_candidate_but_never_rejects(conn, role_id):
    update_row(conn, "roles", role_id, {"conditions_json": json.dumps({"must_have_qualities": "calm"})})
    cid = add_candidate(conn, role_id, skill=4.5)
    item = review.evaluate(conn, cid)
    assert json.loads(item["reasons_json"]) == ["must_have_missing:calm"] and item["status"] == "open"
    assert list_rows(conn, "decisions") == []


def test_candidate_without_the_must_have_problem_is_not_queued(conn, role_id):
    update_row(conn, "roles", role_id, {"conditions_json": json.dumps({"must_have_qualities": "skill"})})
    assert review.evaluate(conn, add_candidate(conn, role_id, skill=4.5)) is None
