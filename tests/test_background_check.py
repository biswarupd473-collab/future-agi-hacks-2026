# test_background_check.py
# Tests the background-check adapter: the shortlist rule, the candidate's agreement, the mock provider, that no name
# is stored, the audit trail, the routes, and that a result can never change a score or a decision.
# It exists because a background check is a high-stakes step: it must be asked by a person, agreed by the candidate
# and stay information only.
import json

import pytest

from backend import background_check as bc
from db.database import get_row, insert_row, list_rows, update_row
from tests.test_consent import client, conn, token  # noqa: F401
from tests.test_documents import importers  # noqa: F401


@pytest.fixture
def role(conn, token):
    return get_row(conn, "links", token)["role_id"]


@pytest.fixture
def on(monkeypatch):
    monkeypatch.setenv("ENABLE_BACKGROUND_CHECK", "1")
    monkeypatch.delenv("BACKGROUND_PROVIDER", raising=False)


def shortlisted(conn, role, decision="shortlist"):
    cid = insert_row(conn, "candidates", {"role_id": role, "status": "scored", "display_name": "Asha Rao", "contact": "asha@example.com"})
    insert_row(conn, "decisions", {"candidate_id": cid, "decision": decision, "by_human": "Ravi"})
    return cid


def agreed(conn, role, name="Asha Rao"):
    cid = shortlisted(conn, role)
    bc.request_check(conn, cid, "Ravi")
    bc.answer(conn, cid, True, name)
    return cid


def everything_stored(conn) -> str:
    """All rows of all tables as one string, to prove a value is nowhere in the database."""
    out = []
    for table in [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'")]:
        out += [json.dumps(dict(r), default=str) for r in conn.execute(f"SELECT * FROM {table}")]
    return "\n".join(out)


# ---- flag and provider ----
def test_flag_values(monkeypatch):
    monkeypatch.delenv("ENABLE_BACKGROUND_CHECK", raising=False)
    assert bc.enabled() is False
    monkeypatch.setenv("ENABLE_BACKGROUND_CHECK", "true")
    assert bc.enabled() is True


def test_default_provider_is_the_mock_and_says_it_checks_nothing(monkeypatch):
    monkeypatch.delenv("BACKGROUND_PROVIDER", raising=False)
    provider = bc.get_provider()
    assert isinstance(provider, bc.MockProvider) and "no real check" in provider.name


def test_unknown_provider_is_an_error(monkeypatch):
    monkeypatch.setenv("BACKGROUND_PROVIDER", "acme")
    with pytest.raises(bc.BackgroundError) as error:
        bc.get_provider()
    assert error.value.kind == "provider"


def test_mock_provider_outcomes():
    mock = bc.MockProvider()
    clear, review = mock.start({"full_name": "Asha Rao"}), mock.start({"full_name": "Please REVIEW me"})
    assert mock.fetch(clear) == "clear" and mock.fetch(review) == "needs_review"
    assert "Asha" not in clear and clear != mock.start({"full_name": "Asha Rao"})


# ---- requesting ----
def test_only_shortlisted_candidates_can_be_asked(conn, role):
    none = insert_row(conn, "candidates", {"role_id": role, "status": "scored"})
    for cid in (none, shortlisted(conn, role, "ask_more"), shortlisted(conn, role, "reject")):
        with pytest.raises(bc.BackgroundError) as error:
            bc.request_check(conn, cid, "Ravi")
        assert error.value.kind == "not_shortlisted"
    assert list_rows(conn, "background_checks") == []


def test_latest_decision_counts(conn, role):
    cid = shortlisted(conn, role)
    insert_row(conn, "decisions", {"candidate_id": cid, "decision": "reject", "by_human": "Ravi"})
    with pytest.raises(bc.BackgroundError):
        bc.request_check(conn, cid, "Ravi")


def test_unknown_candidate(conn):
    with pytest.raises(bc.BackgroundError) as error:
        bc.request_check(conn, 999, "Ravi")
    assert error.value.kind == "not_found"


def test_request_creates_a_waiting_check_and_an_audit_row(conn, role):
    cid = shortlisted(conn, role)
    check = bc.request_check(conn, cid, " Ravi ")
    assert check["status"] == "requested" and check["requested_by"] == "Ravi" and "reference" not in check
    assert bc.waiting_for_candidate(conn, cid) is True
    entry = [r for r in list_rows(conn, "audit_log") if r["action"] == "background_check_requested"][0]
    assert entry["actor"] == "human" and entry["actor_label"] == "Ravi"


def test_a_second_request_is_refused_but_a_declined_one_may_be_asked_again(conn, role):
    cid = shortlisted(conn, role)
    bc.request_check(conn, cid, "Ravi")
    with pytest.raises(bc.BackgroundError) as error:
        bc.request_check(conn, cid, "Ravi")
    assert error.value.kind == "exists"
    bc.answer(conn, cid, False)
    assert bc.request_check(conn, cid, "Ravi")["status"] == "requested"
    assert len(list_rows(conn, "background_checks")) == 2


# ---- the candidate's answer ----
def test_nothing_runs_until_the_candidate_agrees(conn, role):
    cid = shortlisted(conn, role)
    bc.request_check(conn, cid, "Ravi")
    with pytest.raises(bc.BackgroundError) as error:
        bc.refresh(conn, cid)
    assert error.value.kind == "bad_state" and list_rows(conn, "background_checks")[0]["reference"] is None


def test_agreeing_starts_the_check_and_never_stores_the_name(conn, role):
    cid = shortlisted(conn, role)
    bc.request_check(conn, cid, "Ravi")
    check = bc.answer(conn, cid, True, "Asha Priya Rao")
    assert check["status"] == "pending" and "no real check" in check["provider"]
    stored = everything_stored(conn)
    assert "Priya" not in stored and list_rows(conn, "background_checks")[0]["reference"].startswith("mock-")
    assert bc.waiting_for_candidate(conn, cid) is False


def test_declining_stores_the_decision_and_no_reference(conn, role):
    cid = shortlisted(conn, role)
    bc.request_check(conn, cid, "Ravi")
    assert bc.answer(conn, cid, False, "ignored name")["status"] == "declined"
    assert list_rows(conn, "background_checks")[0]["reference"] is None and "ignored name" not in everything_stored(conn)


@pytest.mark.parametrize("name", ["", "   ", "x" * 201])
def test_agreeing_needs_a_sensible_name_and_changes_nothing_without_one(conn, role, name):
    cid = shortlisted(conn, role)
    bc.request_check(conn, cid, "Ravi")
    with pytest.raises(bc.BackgroundError) as error:
        bc.answer(conn, cid, True, name)
    assert error.value.kind == "bad_input" and bc.current(conn, cid)["status"] == "requested"


def test_answering_with_nothing_waiting_is_refused(conn, role):
    cid = shortlisted(conn, role)
    with pytest.raises(bc.BackgroundError) as error:
        bc.answer(conn, cid, True, "Asha")
    assert error.value.kind == "bad_state"
    bc.request_check(conn, cid, "Ravi")
    bc.answer(conn, cid, True, "Asha")
    with pytest.raises(bc.BackgroundError):
        bc.answer(conn, cid, True, "Asha")          # cannot answer twice


def test_a_broken_provider_setting_leaves_the_request_waiting(conn, role, monkeypatch):
    cid = shortlisted(conn, role)
    bc.request_check(conn, cid, "Ravi")
    monkeypatch.setenv("BACKGROUND_PROVIDER", "acme")
    with pytest.raises(bc.BackgroundError) as error:
        bc.answer(conn, cid, True, "Asha")
    assert error.value.kind == "provider" and bc.current(conn, cid)["status"] == "requested"


# ---- results ----
def test_refresh_stores_the_result_and_audits_it(conn, role):
    cid = agreed(conn, role)
    assert bc.refresh(conn, cid)["status"] == "clear"
    entry = [r for r in list_rows(conn, "audit_log") if r["action"] == "background_check_result"][0]
    assert json.loads(entry["output_json"])["status"] == "clear" and entry["actor"] == "agent"


def test_needs_review_is_a_status_not_a_verdict(conn, role):
    cid = agreed(conn, role, name="Needs Review Person")
    assert bc.refresh(conn, cid)["status"] == "needs_review"
    assert "Review" not in everything_stored(conn)


def test_refreshing_again_does_not_repeat_the_audit_row(conn, role):
    cid = agreed(conn, role)
    bc.refresh(conn, cid)
    bc.refresh(conn, cid)
    assert len([r for r in list_rows(conn, "audit_log") if r["action"] == "background_check_result"]) == 1


def test_an_unexpected_provider_answer_keeps_the_check_pending(conn, role, monkeypatch):
    cid = agreed(conn, role)
    monkeypatch.setattr(bc.MockProvider, "fetch", lambda self, reference: "hired")
    with pytest.raises(bc.BackgroundError) as error:
        bc.refresh(conn, cid)
    assert error.value.kind == "provider" and bc.current(conn, cid)["status"] == "pending"


def test_deleting_the_candidate_deletes_the_check(conn, role):
    cid = agreed(conn, role)
    conn.execute("DELETE FROM candidates WHERE id = ?", (cid,))
    assert list_rows(conn, "background_checks") == []
    assert len([r for r in list_rows(conn, "audit_log") if r["action"].startswith("background_check")]) >= 2   # the log stays


def test_a_result_changes_no_score_and_no_decision(conn, role):
    cid = agreed(conn, role, name="Needs Review Person")
    insert_row(conn, "scores", {"candidate_id": cid, "quality": "skill", "score": 4.0, "confidence": "high", "reason": "r",
                                "checker_status": "approved", "evidence_ids": "[]"})
    before = (list_rows(conn, "scores"), list_rows(conn, "decisions"), list_rows(conn, "review_items"))
    bc.refresh(conn, cid)
    assert (list_rows(conn, "scores"), list_rows(conn, "decisions"), list_rows(conn, "review_items")) == before


def test_no_decision_or_scoring_code_imports_the_adapter():
    assert not importers("background_check") & {"scoring.py", "review.py", "messages.py", "adaptive.py", "pipeline.py",
                                                "consistency.py", "fairness.py", "memory.py", "redaction.py"}
    assert importers("background_check") == {"interview.py", "routes_interview.py", "routes_report.py"}


# ---- routes ----
def finished_session(client, conn, token):
    key = client.post(f"/interview/{token}/consent", json={"agree": True}).json()["session_key"]
    cid = list_rows(conn, "candidates")[0]["id"]
    update_row(conn, "candidates", cid, {"status": "completed"})
    return key, cid


def test_routes_are_404_when_the_flag_is_off(client, conn, role, token, monkeypatch):
    monkeypatch.delenv("ENABLE_BACKGROUND_CHECK", raising=False)
    cid = shortlisted(conn, role)
    for method in (client.get, client.post):
        assert method(f"/report/{role}/{cid}/background-check").status_code == 404
    assert client.post(f"/report/{role}/{cid}/background-check/refresh").status_code == 404
    key, _ = finished_session(client, conn, token)
    assert client.post(f"/interview/{token}/background-check", json={"session_key": key, "agree": True}).status_code == 404


def test_full_flow_over_http(client, conn, role, token, on):
    key, cid = finished_session(client, conn, token)
    base = f"/report/{role}/{cid}/background-check"
    assert client.post(base, json={"by_human": "Ravi"}).status_code == 409                    # not shortlisted yet
    insert_row(conn, "decisions", {"candidate_id": cid, "decision": "shortlist", "by_human": "Ravi"})
    assert client.get(base).json()["check"] is None
    assert client.post(base, json={"by_human": "Ravi"}).json()["check"]["status"] == "requested"
    assert client.post(base, json={}).status_code == 409                                       # already asked
    assert client.post(f"/interview/{token}/resume", json={"session_key": key}).json()["background_check_waiting"] is True
    assert client.post(f"{base}/refresh").status_code == 409                                   # candidate has not agreed
    assert client.post(f"/interview/{token}/background-check", json={"session_key": key, "agree": True}).status_code == 400
    answer = client.post(f"/interview/{token}/background-check", json={"session_key": key, "agree": True, "full_name": "Asha Rao"})
    assert answer.status_code == 200 and answer.json() == {"status": "pending"}
    assert client.post(f"/interview/{token}/resume", json={"session_key": key}).json()["background_check_waiting"] is False
    assert client.post(f"{base}/refresh").json()["check"]["status"] == "clear"
    assert client.get(base).json()["check"]["status"] == "clear" and "reference" not in client.get(base).text
    assert "Asha Rao" not in everything_stored(conn).replace('"display_name": null', "")


def test_candidate_route_errors(client, conn, role, token, on):
    key, cid = finished_session(client, conn, token)
    body = {"session_key": key, "agree": False}
    assert client.post(f"/interview/{token}/background-check", json=body).status_code == 409       # nothing waiting
    assert client.post(f"/interview/{token}/background-check", json={**body, "session_key": "bad"}).status_code == 403
    insert_row(conn, "decisions", {"candidate_id": cid, "decision": "shortlist", "by_human": "Ravi"})
    client.post(f"/report/{role}/{cid}/background-check", json={})
    assert client.post(f"/interview/{token}/background-check", json=body).json() == {"status": "declined"}


def test_provider_problem_is_a_503_for_the_candidate(client, conn, role, token, on, monkeypatch):
    key, cid = finished_session(client, conn, token)
    insert_row(conn, "decisions", {"candidate_id": cid, "decision": "shortlist", "by_human": "Ravi"})
    client.post(f"/report/{role}/{cid}/background-check", json={})
    monkeypatch.setenv("BACKGROUND_PROVIDER", "acme")
    assert client.post(f"/interview/{token}/background-check", json={"session_key": key, "agree": True, "full_name": "A B"}).status_code == 503


def test_employer_routes_check_the_candidate_and_role(client, conn, role, on):
    cid = shortlisted(conn, role)
    assert client.get(f"/report/{role}/999/background-check").status_code == 404
    assert client.get(f"/report/{role + 1}/{cid}/background-check").status_code == 404


def test_notice_gets_the_background_paragraph(client, token, on):
    notice = client.get(f"/interview/{token}/info").json()["notice"]
    assert notice["points"][-1]["heading"] == "Background check" and notice["version"].endswith("+bgcheck")
