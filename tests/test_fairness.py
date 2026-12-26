# test_fairness.py
# Tests the fairness report: the 5-candidate minimum, the averages, coverage and pass rates, drift flags
# against the role average and the last snapshot, snapshot saving, the feature flag, and that no person is identifiable.
# It exists because small samples must stay hidden and the report must never reveal an individual.
import json

import pytest

from backend import fairness
from db.database import insert_row, list_rows
from tests.test_report import client, conn, role_id  # noqa: F401


def add(conn, role_id, scores, status="scored", name=None):
    """A candidate with the given {quality: score or None} rows."""
    cid = insert_row(conn, "candidates", {"role_id": role_id, "status": status, "display_name": name})
    for quality, score in scores.items():
        insert_row(conn, "scores", {"candidate_id": cid, "quality": quality, "score": score,
                                    "confidence": "high" if score is not None else None,
                                    "reason": "r", "checker_status": "approved", "evidence_ids": "[]"})
    return cid


def cohort(conn, role_id, skill, calm=None, **extra):
    """One scored candidate per value in `skill` (and `calm` if given, same length)."""
    for index, value in enumerate(skill):
        scores = {"skill": value}
        if calm is not None:
            scores["calm"] = calm[index]
        add(conn, role_id, scores, **extra)


def quality(stats, name):
    return next(q for q in stats["qualities"] if q["quality"] == name)


@pytest.fixture
def on(monkeypatch):
    monkeypatch.setenv("ENABLE_FAIRNESS", "1")


# ---- the minimum sample ----
def test_below_five_candidates_shows_only_the_count(conn, role_id):
    cohort(conn, role_id, [4, 4, 4, 4])
    stats = fairness.compute_stats(conn, role_id)
    assert stats == {"n": 4, "enough": False, "min": 5, "pass_score": 3.0, "qualities": [], "overall": None}


def test_no_candidates_is_handled(conn, role_id):
    assert fairness.compute_stats(conn, role_id)["n"] == 0


def test_candidates_who_are_not_scored_are_not_counted(conn, role_id):
    cohort(conn, role_id, [4, 4, 4, 4])
    add(conn, role_id, {"skill": 1}, status="needs_rescore")
    add(conn, role_id, {"skill": 1}, status="in_progress")
    assert fairness.compute_stats(conn, role_id)["enough"] is False


def test_a_quality_with_fewer_than_five_scores_is_hidden(conn, role_id):
    cohort(conn, role_id, [4, 4, 4, 4, 4], calm=[3, 3, 3, 3, None])
    stats = fairness.compute_stats(conn, role_id)
    calm = quality(stats, "calm")
    assert stats["enough"] and calm["shown"] is False and calm["n_scored"] == 4 and "average" not in calm
    assert quality(stats, "skill")["shown"] is True


# ---- the numbers ----
def test_average_coverage_and_pass_rate(conn, role_id):
    cohort(conn, role_id, [1, 2, 3, 4, 5])
    add(conn, role_id, {"skill": None})
    skill = quality(fairness.compute_stats(conn, role_id), "skill")
    assert skill["average"] == 3.0 and skill["pass_rate"] == 0.6      # 3, 4, 5 pass out of the five scored
    assert skill["coverage"] == 0.83 and skill["n_scored"] == 5       # 5 of 6 candidates have a score


def test_overall_uses_the_weighted_final_score(conn, role_id):
    cohort(conn, role_id, [4, 4, 4, 4, 2])
    overall = fairness.compute_stats(conn, role_id)["overall"]
    assert overall == {"n_scored": 5, "average": 3.6, "pass_rate": 0.8}


def test_overall_is_hidden_when_fewer_than_five_have_a_final_score(conn, role_id):
    cohort(conn, role_id, [4, 4, 4, 4])
    add(conn, role_id, {"skill": None})
    stats = fairness.compute_stats(conn, role_id)
    assert stats["enough"] and stats["overall"] is None


# ---- drift against the role average ----
def test_a_quality_far_from_the_others_is_flagged(conn, role_id):
    cohort(conn, role_id, [5, 5, 5, 4, 5], calm=[2, 2, 2, 2, 2])
    flags = fairness.drift_flags(fairness.compute_stats(conn, role_id), None)
    assert {f["quality"] for f in flags} == {"skill", "calm"} and {f["kind"] for f in flags} == {"vs_role_average"}
    assert "above" in next(f for f in flags if f["quality"] == "skill")["note"]


def test_similar_qualities_give_no_flag(conn, role_id):
    cohort(conn, role_id, [3, 4, 3, 4, 3], calm=[3, 3, 4, 3, 4])
    assert fairness.drift_flags(fairness.compute_stats(conn, role_id), None) == []


def test_one_shown_quality_cannot_drift_from_nothing(conn, role_id):
    cohort(conn, role_id, [5, 5, 5, 5, 5])
    assert fairness.drift_flags(fairness.compute_stats(conn, role_id), None) == []


def test_drift_notes_are_neutral_and_point_at_questions_not_people(conn, role_id):
    cohort(conn, role_id, [5, 5, 5, 5, 5], calm=[1, 1, 1, 1, 1])
    for flag in fairness.drift_flags(fairness.compute_stats(conn, role_id), None):
        assert "questions" in flag["note"] and "candidates" not in flag["note"].lower().replace("please check", "")


# ---- snapshots and drift against them ----
def test_snapshot_needs_five_scored_candidates(conn, role_id):
    cohort(conn, role_id, [4, 4, 4])
    with pytest.raises(ValueError):
        fairness.save_snapshot(conn, role_id)
    assert list_rows(conn, "fairness_snapshots") == []


def test_snapshot_holds_only_numbers_and_is_audited(conn, role_id):
    cohort(conn, role_id, [4, 3, 4, 3, 4], name="Asha Rao")
    saved = fairness.save_snapshot(conn, role_id, "Ravi")
    row = list_rows(conn, "fairness_snapshots")[0]
    assert saved == {"id": row["id"], "n": 5}
    assert "Asha" not in row["stats_json"] and "candidate" not in row["stats_json"]
    audit = [r for r in list_rows(conn, "audit_log") if r["action"] == "fairness_snapshot"][0]
    assert audit["actor_label"] == "Ravi" and json.loads(audit["output_json"]) == {"n": 5, "snapshot_id": row["id"]}


def test_movement_since_the_last_snapshot_is_flagged(conn, role_id):
    cohort(conn, role_id, [4, 4, 4, 4, 4])
    fairness.save_snapshot(conn, role_id)
    cohort(conn, role_id, [1, 1, 1, 1, 1])          # average falls from 4.0 to 2.5, pass rate from 100% to 50%
    report = fairness.report(conn, role_id)
    kinds = {(f["kind"], f["quality"]) for f in report["drift"]}
    assert ("vs_last_snapshot", "skill") in kinds
    note = next(f["note"] for f in report["drift"] if f["kind"] == "vs_last_snapshot")
    assert "average 4.0 to 2.5" in note and "pass rate 1.0 to 0.5" in note
    assert report["last_snapshot"]["n"] == 5


def test_coverage_movement_is_flagged(conn, role_id):
    cohort(conn, role_id, [4, 4, 4, 4, 4])
    fairness.save_snapshot(conn, role_id)
    for _ in range(5):
        add(conn, role_id, {"skill": None})
    note = next(f["note"] for f in fairness.report(conn, role_id)["drift"] if f["kind"] == "vs_last_snapshot")
    assert "coverage 1.0 to 0.5" in note


def test_no_movement_means_no_snapshot_flag(conn, role_id):
    cohort(conn, role_id, [4, 3, 4, 3, 4])
    fairness.save_snapshot(conn, role_id)
    assert [f for f in fairness.report(conn, role_id)["drift"] if f["kind"] == "vs_last_snapshot"] == []


def test_report_without_snapshot_or_enough_data(conn, role_id):
    report = fairness.report(conn, role_id)
    assert report["last_snapshot"] is None and report["drift"] == [] and "never used for scoring" in report["note"]


# ---- routes and the flag ----
def test_routes_are_404_when_the_flag_is_off(client, role_id, monkeypatch):
    monkeypatch.delenv("ENABLE_FAIRNESS", raising=False)
    assert client.get(f"/report/{role_id}/fairness").status_code == 404
    assert client.post(f"/report/{role_id}/fairness/snapshot").status_code == 404


def test_route_returns_the_report(client, conn, role_id, on):
    cohort(conn, role_id, [4, 3, 4, 3, 4])
    data = client.get(f"/report/{role_id}/fairness").json()
    assert data["enough"] is True and data["n"] == 5 and quality(data, "skill")["average"] == 3.6


def test_route_hides_everything_below_five(client, conn, role_id, on):
    cohort(conn, role_id, [4, 3, 4])
    data = client.get(f"/report/{role_id}/fairness").json()
    assert data["enough"] is False and data["qualities"] == [] and data["overall"] is None


def test_route_never_contains_names_or_candidate_ids(client, conn, role_id, on):
    cohort(conn, role_id, [4, 3, 4, 3, 4], name="Asha Rao")
    assert "Asha" not in client.get(f"/report/{role_id}/fairness").text
    assert "candidate_id" not in client.get(f"/report/{role_id}/fairness").text


def test_snapshot_route_saves_and_refuses_small_samples(client, conn, role_id, on):
    cohort(conn, role_id, [4, 3, 4])
    assert client.post(f"/report/{role_id}/fairness/snapshot", json={}).status_code == 409
    cohort(conn, role_id, [4, 3])
    assert client.post(f"/report/{role_id}/fairness/snapshot", json={"by_human": "Ravi"}).json()["n"] == 5


def test_unknown_role_is_404(client, on):
    assert client.get("/report/999/fairness").status_code == 404
    assert client.post("/report/999/fairness/snapshot", json={}).status_code == 404


def test_fairness_is_not_mistaken_for_a_candidate_id(client, role_id, on):
    assert client.get(f"/report/{role_id}/fairness").status_code == 200


def test_flag_values(monkeypatch):
    monkeypatch.delenv("ENABLE_FAIRNESS", raising=False)
    assert fairness.enabled() is False
    monkeypatch.setenv("ENABLE_FAIRNESS", "yes")
    assert fairness.enabled() is True
