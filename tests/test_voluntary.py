# test_voluntary.py
# Tests the optional self-reported details (age band, gender, and height/weight only for roles with a physical
# requirement): validation, the routes, group statistics in the fairness report, and that none of it can reach scoring.
# It exists because these details are sensitive: they must stay optional, aggregate-only and out of every decision.
import json
from pathlib import Path

import pytest

from backend import fairness, messages, scoring, voluntary
from db.database import get_row, insert_row, list_rows, update_row
from tests.test_consent import client, conn, token  # noqa: F401

FRONTEND = Path(__file__).resolve().parent.parent / "frontend"


@pytest.fixture
def role(conn, token):
    return get_row(conn, "links", token)["role_id"]


def finished(conn, role, final=4.0, age=None, gender=None, height=None, weight=None, status="scored"):
    """A candidate with a "skill" score (which is also the final score) and optional volunteered details."""
    cid = insert_row(conn, "candidates", {"role_id": role, "status": status, "display_name": "Asha Rao"})
    insert_row(conn, "scores", {"candidate_id": cid, "quality": "skill", "score": final, "confidence": "high",
                                "reason": "r", "checker_status": "approved", "evidence_ids": "[]"})
    if any(v is not None for v in (age, gender, height, weight)):
        insert_row(conn, "voluntary_profiles", {"candidate_id": cid, "age_band": age, "gender": gender,
                                                "height_cm": height, "weight_kg": weight})
    return cid


def wants_physical(conn, role, text="Lifts boxes up to 20 kg"):
    update_row(conn, "roles", role, {"physical_requirement": text})


# ---- options ----
def test_options_always_offer_prefer_not_to_say_and_hide_physical_by_default():
    options = voluntary.options({"physical_requirement": None})
    assert options["age_bands"][-1] == {"value": "prefer_not_to_say", "label": "Prefer not to say"}
    assert options["genders"][-1]["value"] == "prefer_not_to_say" and options["physical_requirement"] == ""
    assert voluntary.options(None)["physical_requirement"] == ""
    assert voluntary.options({"physical_requirement": "Lifting"})["physical_requirement"] == "Lifting"


# ---- saving ----
def test_valid_details_are_saved(conn, role):
    cid = finished(conn, role, status="completed")
    assert voluntary.save(conn, cid, "25_34", "woman") == {"saved": True, "fields_given": 2}
    stored = voluntary.get(conn, cid)
    assert stored["age_band"] == "25_34" and stored["gender"] == "woman" and stored["height_cm"] is None


def test_skipping_everything_is_allowed_and_stores_empty_values(conn, role):
    cid = finished(conn, role, status="completed")
    assert voluntary.save(conn, cid, "prefer_not_to_say", "", None, None)["fields_given"] == 0
    stored = voluntary.get(conn, cid)
    assert stored["age_band"] is None and stored["gender"] is None


def test_saving_again_replaces_the_old_answer(conn, role):
    cid = finished(conn, role, status="completed")
    voluntary.save(conn, cid, "25_34", "man")
    voluntary.save(conn, cid, "35_44", None)
    assert len(list_rows(conn, "voluntary_profiles")) == 1 and voluntary.get(conn, cid)["age_band"] == "35_44"
    assert voluntary.get(conn, cid)["gender"] is None


@pytest.mark.parametrize("kwargs", [{"age_band": "30"}, {"age_band": "teen"}, {"gender": "robot"}, {"gender": "WOMAN"}])
def test_values_outside_the_choices_are_refused(conn, role, kwargs):
    cid = finished(conn, role, status="completed")
    with pytest.raises(voluntary.VoluntaryError):
        voluntary.save(conn, cid, **kwargs)
    assert voluntary.get(conn, cid) is None


def test_details_cannot_be_given_during_the_interview(conn, role):
    cid = finished(conn, role, status="in_progress")
    with pytest.raises(voluntary.VoluntaryError):
        voluntary.save(conn, cid, "25_34")
    with pytest.raises(voluntary.VoluntaryError):
        voluntary.save(conn, 999, "25_34")


def test_height_and_weight_are_refused_when_the_role_has_no_physical_requirement(conn, role):
    cid = finished(conn, role, status="completed")
    with pytest.raises(voluntary.VoluntaryError, match="does not ask"):
        voluntary.save(conn, cid, None, None, 170, 60)
    assert voluntary.get(conn, cid) is None


def test_height_and_weight_are_saved_when_the_role_needs_them(conn, role):
    wants_physical(conn, role)
    cid = finished(conn, role, status="completed")
    assert voluntary.save(conn, cid, None, None, "172.5", 64)["fields_given"] == 2
    stored = voluntary.get(conn, cid)
    assert stored["height_cm"] == 172.5 and stored["weight_kg"] == 64


@pytest.mark.parametrize("height,weight", [(50, None), (300, None), (None, 5), (None, 400), ("tall", None), (None, "heavy")])
def test_height_and_weight_outside_sane_ranges_are_refused(conn, role, height, weight):
    wants_physical(conn, role)
    cid = finished(conn, role, status="completed")
    with pytest.raises(voluntary.VoluntaryError):
        voluntary.save(conn, cid, None, None, height, weight)


def test_deleting_the_candidate_deletes_the_details(conn, role):
    cid = finished(conn, role, age="25_34", gender="man")
    conn.execute("DELETE FROM candidates WHERE id = ?", (cid,))
    assert list_rows(conn, "voluntary_profiles") == []


# ---- the candidate routes ----
def start_and_finish(client, conn, token):
    key = client.post(f"/interview/{token}/consent", json={"agree": True}).json()["session_key"]
    update_row(conn, "candidates", list_rows(conn, "candidates")[0]["id"], {"status": "completed"})
    return key


def test_route_saves_details_and_logs_only_a_count(client, conn, token):
    key = start_and_finish(client, conn, token)
    response = client.post(f"/interview/{token}/voluntary", json={"session_key": key, "age_band": "25_34", "gender": "woman"})
    assert response.status_code == 200 and response.json() == {"saved": True, "fields_given": 2}
    entry = [r for r in list_rows(conn, "audit_log") if r["action"] == "voluntary_details"][0]
    assert json.loads(entry["output_json"]) == {"fields_given": 2}
    assert "25_34" not in entry["output_json"] and "woman" not in entry["output_json"]


def test_route_refuses_during_the_interview_a_bad_session_and_bad_values(client, conn, token):
    key = client.post(f"/interview/{token}/consent", json={"agree": True}).json()["session_key"]
    assert client.post(f"/interview/{token}/voluntary", json={"session_key": key, "age_band": "25_34"}).status_code == 400
    update_row(conn, "candidates", list_rows(conn, "candidates")[0]["id"], {"status": "completed"})
    assert client.post(f"/interview/{token}/voluntary", json={"session_key": "wrong"}).status_code == 403
    assert client.post(f"/interview/{token}/voluntary", json={"session_key": key, "gender": "robot"}).status_code == 400
    assert list_rows(conn, "voluntary_profiles") == []


def test_view_offers_the_options_after_the_interview(client, conn, token, role):
    wants_physical(conn, role, "Stands for long hours")
    key = start_and_finish(client, conn, token)
    view = client.post(f"/interview/{token}/resume", json={"session_key": key}).json()
    assert view["done"] is True and view["voluntary"]["physical_requirement"] == "Stands for long hours"
    assert [o["value"] for o in view["voluntary"]["genders"]] == ["woman", "man", "non_binary", "prefer_not_to_say"]


def test_notice_tells_candidates_about_the_optional_details(client, token):
    notice = client.get(f"/interview/{token}/info").json()["notice"]
    text = next(p["text"] for p in notice["points"] if p["heading"] == "Optional details")
    assert "never used for scoring" in text and "prefer not to say" in text


# ---- the employer side ----
def test_candidate_page_shows_physical_details_only_for_a_role_that_asks(client, conn, role):
    cid = finished(conn, role, height=170, weight=60, age="25_34", gender="woman")
    assert client.get(f"/report/{role}/{cid}").json()["physical"] is None
    wants_physical(conn, role, "Lifts 20 kg")
    page = client.get(f"/report/{role}/{cid}").json()
    assert page["physical"] == {"requirement": "Lifts 20 kg", "height_cm": 170, "weight_kg": 60}


def test_age_band_and_gender_never_appear_on_any_employer_candidate_view(client, conn, role):
    cid = finished(conn, role, age="45_54", gender="non_binary")
    wants_physical(conn, role)
    text = client.get(f"/report/{role}/{cid}").text + client.get(f"/report/{role}").text
    for hidden in ("45_54", "non_binary", "age_band", "gender"):
        assert hidden not in text, hidden


# ---- nothing reaches scoring, review or messages ----
def test_scorer_and_messages_never_see_the_details():
    """The scoring, review, message and interview-flow code never mentions the stored details."""
    import backend.scoring as scoring_module
    source = Path(scoring_module.__file__).read_text(encoding="utf-8")
    for module in (source, Path(messages.__file__).read_text(encoding="utf-8"),
                   (Path(scoring_module.__file__).parent / "review.py").read_text(encoding="utf-8"),
                   (Path(scoring_module.__file__).parent / "interview.py").read_text(encoding="utf-8").split("def view(")[0]):
        assert "voluntary_profiles" not in module and "age_band" not in module


def test_only_fairness_and_the_routes_read_the_details():
    backend = Path(voluntary.__file__).parent
    users = {p.name for p in backend.glob("*.py") if "voluntary" in p.read_text(encoding="utf-8") and p.name != "voluntary.py"}
    assert users == {"fairness.py", "interview.py", "routes_interview.py", "routes_report.py"}


# ---- group statistics ----
def cohort_of(conn, role, count, final, age=None, gender=None):
    for _ in range(count):
        finished(conn, role, final=final, age=age, gender=gender)


def groups(report, dimension):
    return next(c for c in report["cohorts"] if c["dimension"] == dimension)


def test_group_appears_only_from_ten_scored_candidates(conn, role):
    cohort_of(conn, role, 10, 4.0, age="25_34")
    cohort_of(conn, role, 9, 4.0, age="35_44")
    age = groups(fairness.report(conn, role), "age_band")
    assert [g["value"] for g in age["groups"]] == ["25_34"] and age["hidden_groups"] == 1
    assert age["groups"][0]["n_scored"] == 10 and age["groups"][0]["average"] == 4.0


def test_people_who_skipped_or_have_no_final_score_are_left_out(conn, role):
    cohort_of(conn, role, 9, 4.0, gender="man")
    finished(conn, role, final=4.0, gender="prefer_not_to_say")       # stored as nothing
    insert_row(conn, "voluntary_profiles", {"candidate_id": finished(conn, role, final=None), "gender": "man"})
    insert_row(conn, "voluntary_profiles", {"candidate_id": finished(conn, role, final=4.0, status="needs_rescore"), "gender": "man"})
    assert groups(fairness.report(conn, role), "gender")["groups"] == []


def test_a_large_gap_between_groups_is_flagged_neutrally(conn, role):
    cohort_of(conn, role, 10, 4.5, gender="man")
    cohort_of(conn, role, 10, 3.5, gender="woman")
    flags = fairness.report(conn, role)["cohort_flags"]
    gaps = [f for f in flags if f["kind"] == "gap" and f["dimension"] == "gender"]
    assert {f["group"] for f in gaps} == {"man", "woman"}
    note = next(f["note"] for f in gaps if f["group"] == "woman")
    assert "1.00 points below" in note and "not at the people" in note


def test_four_fifths_rule_flags_a_low_pass_rate(conn, role):
    cohort_of(conn, role, 10, 4.0, age="25_34")                                    # 100% pass
    cohort_of(conn, role, 6, 3.2, age="45_54")
    cohort_of(conn, role, 4, 2.8, age="45_54")                                    # 60% pass, under 80% of 100%
    flags = [f for f in fairness.report(conn, role)["cohort_flags"] if f["kind"] == "four_fifths"]
    assert [f["group"] for f in flags] == ["45_54"] and "0.6" in flags[0]["note"]


def test_similar_groups_give_no_flags(conn, role):
    cohort_of(conn, role, 10, 4.0, gender="man")
    cohort_of(conn, role, 10, 4.2, gender="woman")
    assert fairness.report(conn, role)["cohort_flags"] == []


def test_one_visible_group_cannot_be_compared(conn, role):
    cohort_of(conn, role, 10, 4.0, gender="man")
    cohort_of(conn, role, 3, 1.0, gender="woman")
    assert fairness.report(conn, role)["cohort_flags"] == []


def test_a_hidden_group_never_enters_a_comparison(conn, role):
    cohort_of(conn, role, 10, 4.0, gender="man")
    cohort_of(conn, role, 10, 4.1, gender="woman")
    cohort_of(conn, role, 2, 0.0, gender="non_binary")     # tiny group with very low scores
    report = fairness.report(conn, role)
    assert report["cohort_flags"] == [] and "non_binary" not in json.dumps(report)


def test_report_has_no_ids_names_or_height_weight(conn, role):
    cohort_of(conn, role, 10, 4.0, gender="man", age="25_34")
    cohort_of(conn, role, 10, 4.0, gender="woman", age="35_44")
    wants_physical(conn, role)
    finished(conn, role, height=180, weight=70)
    text = json.dumps(fairness.report(conn, role))
    for private in ("candidate_id", "Asha", "height", "weight"):
        assert private not in text


def test_fairness_route_includes_groups_when_enabled(client, conn, role, monkeypatch):
    monkeypatch.setenv("ENABLE_FAIRNESS", "1")
    cohort_of(conn, role, 10, 4.0, gender="man")
    data = client.get(f"/report/{role}/fairness").json()
    assert groups(data, "gender")["groups"][0]["label"] == "Man" and data["cohort_flags"] == []


# ---- pages ----
def test_pages_use_the_new_route_and_stay_safe():
    page = (FRONTEND / "interview.html").read_text(encoding="utf-8")
    assert 'post("voluntary"' in page and 'id="v-age"' in page and "prefer_not_to_say" in page
    assert ".innerHTML" not in page and "Optional details" in page
    assert 'name="physical_requirement"' in (FRONTEND / "intake.html").read_text(encoding="utf-8")
