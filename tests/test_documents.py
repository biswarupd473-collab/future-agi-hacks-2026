# test_documents.py
# Tests the optional degree/certificate reading: cleaning of what the model returns, the resume word match,
# storage rules (the picture is never stored), the candidate and employer routes, and that nothing reaches scoring.
# It exists because uploaded documents are sensitive: they must stay optional, employer-only and out of every score.
import json
import re
from pathlib import Path

import pytest

from backend import consent, documents
from backend.llm import LLMError
from db.database import get_row, insert_row, list_rows, update_row
from tests.test_consent import client, conn, token  # noqa: F401

PNG = b"\x89PNG\r\n\x1a\n" + b"0" * 40
BACKEND = Path(documents.__file__).parent


@pytest.fixture
def role(conn, token):
    return get_row(conn, "links", token)["role_id"]


@pytest.fixture
def on(monkeypatch):
    monkeypatch.setenv("ENABLE_DOCUMENTS", "1")


def fake_reading(monkeypatch, **fields):
    """Replace the vision model with a fixed reading; returns the list of messages it was given."""
    seen = []
    values = {"readable": True, "doc_type": "degree", "credential": "Bachelor of Commerce", "issuer": "Example Institute", "year": "2021"}
    values.update(fields)

    def reply(system, messages, schema, **kw):
        seen.append(messages)
        return documents.DocumentReading(**values)
    monkeypatch.setattr(documents, "call_llm_json", reply)
    return seen


def finished(conn, role, resume="I hold a Bachelor of Commerce and ran the club shop.", status="completed"):
    return insert_row(conn, "candidates", {"role_id": role, "status": status, "original_text": resume, "display_name": "Asha Rao"})


def test_flag_values(monkeypatch):
    monkeypatch.delenv("ENABLE_DOCUMENTS", raising=False)
    assert documents.enabled() is False
    for value in ("1", "true", "YES", "on"):
        monkeypatch.setenv("ENABLE_DOCUMENTS", value)
        assert documents.enabled() is True
    monkeypatch.setenv("ENABLE_DOCUMENTS", "0")
    assert documents.enabled() is False


# ---- matching the resume ----
@pytest.mark.parametrize("credential,resume,expected", [
    ("Bachelor of Commerce", "I hold a Bachelor of Commerce degree.", "found_in_resume"),
    ("Bachelor of Commerce", "I studied commerce.", "not_in_resume"),           # 1 of 2 long words (bachelor, commerce) is under 60%
    ("Master of Science in Physics", "I did a BA in history.", "not_in_resume"),
    ("", "Any resume text", "unclear"), ("Bachelor of Arts", "", "unclear"), ("Bachelor of Arts", "   ", "unclear"),
    ("BA", "I hold a BA", "unclear")])                                            # no word of 4+ letters to compare
def test_match_resume(credential, resume, expected):
    assert documents.match_resume(credential, resume) == expected


# ---- reading ----
def test_reading_is_cleaned(monkeypatch):
    fake_reading(monkeypatch, credential="Bachelor\x00 of\nArts " + "x" * 300, issuer="  Example\tInstitute  ", year="year 2021", doc_type="passport")
    reading = documents.read_document(PNG, "image/png")
    assert len(reading["credential"]) == 120 and "\x00" not in reading["credential"] and "\n" not in reading["credential"]
    assert reading["issuer"] == "Example Institute" and reading["year"] == "" and reading["doc_type"] == "other"


def test_a_four_digit_year_is_kept(monkeypatch):
    fake_reading(monkeypatch, year="2021")
    assert documents.read_document(PNG, "image/png")["year"] == "2021"


def test_the_model_gets_only_the_picture_never_the_resume_or_name(conn, role, monkeypatch):
    seen = fake_reading(monkeypatch)
    cid = finished(conn, role)
    documents.add_document(conn, cid, "degree.png", PNG)
    text = json.dumps(seen[0])
    assert "image_url" in text and "Asha" not in text and "club shop" not in text


def test_model_failure_is_a_clear_error_and_stores_nothing(conn, role, monkeypatch):
    def broken(*args, **kwargs):
        raise LLMError("down")
    monkeypatch.setattr(documents, "call_llm_json", broken)
    cid = finished(conn, role)
    with pytest.raises(documents.DocumentError, match="could not read"):
        documents.add_document(conn, cid, "degree.png", PNG)
    assert list_rows(conn, "documents") == []


# ---- storing ----
def test_only_details_are_stored_never_the_picture(conn, role, monkeypatch):
    fake_reading(monkeypatch)
    row = documents.add_document(conn, finished(conn, role), "degree.png", PNG)
    assert row["credential"] == "Bachelor of Commerce" and row["claim_match"] == "found_in_resume"
    columns = {r["name"] for r in conn.execute("PRAGMA table_info(documents)")}
    assert not columns & {"data", "image", "path", "file", "bytes", "content"}
    assert "0000" not in json.dumps(row)
    assert not list(Path(documents.__file__).parent.parent.glob("uploads/**/*.png"))


def test_an_unreadable_document_is_stored_as_unreadable_and_unclear(conn, role, monkeypatch):
    fake_reading(monkeypatch, readable=False, credential="Bachelor of Commerce")
    row = documents.add_document(conn, finished(conn, role), "degree.png", PNG)
    assert row["readable"] == 0 and row["claim_match"] == "unclear"


def test_not_in_resume_is_recorded_without_judgement(conn, role, monkeypatch):
    fake_reading(monkeypatch, credential="Diploma in Welding")
    assert documents.add_document(conn, finished(conn, role), "d.png", PNG)["claim_match"] == "not_in_resume"


def test_cannot_upload_during_the_interview(conn, role, monkeypatch):
    fake_reading(monkeypatch)
    with pytest.raises(documents.DocumentError, match="after you finish"):
        documents.add_document(conn, finished(conn, role, status="in_progress"), "d.png", PNG)
    with pytest.raises(documents.DocumentError):
        documents.add_document(conn, 999, "d.png", PNG)


def test_at_most_three_documents(conn, role, monkeypatch):
    fake_reading(monkeypatch)
    cid = finished(conn, role)
    for _ in range(3):
        documents.add_document(conn, cid, "d.png", PNG)
    with pytest.raises(documents.DocumentError, match="at most 3"):
        documents.add_document(conn, cid, "d.png", PNG)


@pytest.mark.parametrize("name,data,message", [
    ("big.png", PNG + b"0" * (5 * 1024 * 1024), "too big"), ("empty.png", b"", "empty"),
    ("notes.txt", b"hello", "picture"), ("cv.pdf", b"%PDF-1.4 fake", "picture"), ("evil.exe", b"MZ" + b"0" * 20, "not supported")])
def test_only_small_pictures_are_accepted(conn, role, monkeypatch, name, data, message):
    seen = fake_reading(monkeypatch)
    with pytest.raises(documents.DocumentError, match=message):
        documents.add_document(conn, finished(conn, role), name, data)
    assert seen == [] and list_rows(conn, "documents") == []


def test_deleting_the_candidate_deletes_the_details(conn, role, monkeypatch):
    fake_reading(monkeypatch)
    cid = finished(conn, role)
    documents.add_document(conn, cid, "d.png", PNG)
    conn.execute("DELETE FROM candidates WHERE id = ?", (cid,))
    assert list_rows(conn, "documents") == []


# ---- the candidate route ----
def start_finished(client, conn, token):
    key = client.post(f"/interview/{token}/consent", json={"agree": True}).json()["session_key"]
    update_row(conn, "candidates", list_rows(conn, "candidates")[0]["id"], {"status": "completed"})
    return key


def upload(client, token, key, data=PNG, name="degree.png"):
    return client.post(f"/interview/{token}/document", data={"session_key": key}, files={"file": (name, data, "image/png")})


def test_route_is_404_when_the_flag_is_off(client, conn, token, monkeypatch):
    monkeypatch.delenv("ENABLE_DOCUMENTS", raising=False)
    key = start_finished(client, conn, token)
    assert upload(client, token, key).status_code == 404


def test_route_reads_and_stores_details_and_logs_no_text(client, conn, token, on, monkeypatch):
    fake_reading(monkeypatch)
    key = start_finished(client, conn, token)
    response = upload(client, token, key)
    assert response.status_code == 200
    assert response.json() == {"readable": True, "credential": "Bachelor of Commerce", "issuer": "Example Institute", "year": "2021"}
    entry = [r for r in list_rows(conn, "audit_log") if r["action"] == "document_added"][0]
    assert "Commerce" not in entry["output_json"] and json.loads(entry["output_json"])["readable"] is True


def test_route_errors(client, conn, token, on, monkeypatch):
    fake_reading(monkeypatch)
    key = start_finished(client, conn, token)
    assert upload(client, token, "wrong-key").status_code == 403
    assert upload(client, token, key, data=b"hello", name="notes.txt").status_code == 400
    monkeypatch.setattr(documents, "call_llm_json", lambda *a, **k: (_ for _ in ()).throw(LLMError("down")))
    assert upload(client, token, key).status_code == 503
    assert list_rows(conn, "documents") == []


def test_route_refuses_before_the_interview_ends(client, conn, token, on, monkeypatch):
    fake_reading(monkeypatch)
    key = client.post(f"/interview/{token}/consent", json={"agree": True}).json()["session_key"]
    assert upload(client, token, key).status_code == 400


def test_view_tells_the_page_when_documents_are_on(client, conn, token, on):
    key = start_finished(client, conn, token)
    assert client.post(f"/interview/{token}/resume", json={"session_key": key}).json()["documents_enabled"] is True


def test_notice_gets_a_paragraph_and_a_new_version(client, conn, token, on):
    notice = client.get(f"/interview/{token}/info").json()["notice"]
    assert notice["version"] == consent.version(documents=True) and notice["points"][-1]["heading"].startswith("Document")
    assert "not stored" in notice["points"][-1]["text"]
    old = client.post(f"/interview/{token}/consent", json={"agree": True, "notice_version": consent.version()})
    assert old.status_code == 400


# ---- the employer route ----
def test_employer_sees_the_details(client, conn, role, on, monkeypatch):
    fake_reading(monkeypatch)
    cid = finished(conn, role)
    documents.add_document(conn, cid, "d.png", PNG)
    data = client.get(f"/report/{role}/{cid}/documents").json()
    assert data["documents"][0]["credential"] == "Bachelor of Commerce" and data["documents"][0]["claim_match"] == "found_in_resume"


def test_employer_route_is_404_when_off_and_checks_the_candidate(client, conn, role, monkeypatch):
    cid = finished(conn, role)
    monkeypatch.delenv("ENABLE_DOCUMENTS", raising=False)
    assert client.get(f"/report/{role}/{cid}/documents").status_code == 404
    monkeypatch.setenv("ENABLE_DOCUMENTS", "1")
    assert client.get(f"/report/{role}/999/documents").status_code == 404
    assert client.get(f"/report/{role + 1}/{cid}/documents").status_code == 404


# ---- blind scoring stays intact ----
def importers(name: str) -> set[str]:
    """Backend modules that import the given backend module (for example "documents")."""
    pattern = re.compile(rf"^from backend import [^\n]*\b{name}\b|^from backend\.{name} import|^import backend\.{name}", re.MULTILINE)
    return {p.name for p in BACKEND.glob("*.py") if p.name != f"{name}.py" and pattern.search(p.read_text(encoding="utf-8"))}


def test_scoring_review_messages_and_adaptive_never_import_documents_or_background_checks():
    for name in ("documents", "background_check"):
        assert not importers(name) & {"scoring.py", "review.py", "messages.py", "adaptive.py", "pipeline.py",
                                      "consistency.py", "memory.py", "redaction.py", "fairness.py"}, name


def test_only_the_expected_modules_import_documents():
    assert importers("documents") == {"interview.py", "routes_interview.py", "routes_report.py"}
