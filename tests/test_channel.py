# test_channel.py
# Tests the interview channel (text or voice): the role column, the intake field, the consent notice paragraph,
# and that voice stays in the browser (the server has no audio route and the page falls back to typing).
# It exists because "voice" must never mean audio reaching the server, and the notice must say who may hear it.
import re
from pathlib import Path

import pytest

from backend import consent, interview
from db.database import get_connection, get_row, list_rows, update_row
from tests.test_consent import client as interview_client, token  # noqa: F401
from tests.test_intake import GOOD_FORM, client as intake_client, conn  # noqa: F401

FRONTEND = Path(__file__).resolve().parent.parent / "frontend"
INTERVIEW_PAGE = (FRONTEND / "interview.html").read_text(encoding="utf-8")


# ---- the role column and the intake field ----
def test_intake_defaults_to_text(conn, intake_client):
    role_id = intake_client.post("/employer/intake", data=GOOD_FORM).json()["role_id"]
    assert get_row(conn, "roles", role_id)["channel"] == "text"


def test_intake_saves_the_voice_channel(conn, intake_client):
    role_id = intake_client.post("/employer/intake", data={**GOOD_FORM, "channel": "voice"}).json()["role_id"]
    assert get_row(conn, "roles", role_id)["channel"] == "voice"


@pytest.mark.parametrize("bad", ["phone", "VOICE", "text; DROP TABLE roles"])
def test_intake_refuses_an_unknown_channel_and_saves_nothing(conn, intake_client, bad):
    response = intake_client.post("/employer/intake", data={**GOOD_FORM, "channel": bad})
    assert response.status_code == 400 and "channel" in response.json()["detail"]
    assert list_rows(conn, "roles") == []


def test_old_database_gets_channel_text(tmp_path):
    import sqlite3
    path = tmp_path / "old.db"
    old = sqlite3.connect(path)
    old.execute("CREATE TABLE roles (id INTEGER PRIMARY KEY AUTOINCREMENT, title TEXT NOT NULL, brief_json TEXT, "
                "conditions_json TEXT, metrics_json TEXT, approved INTEGER NOT NULL DEFAULT 0, created_at TEXT)")
    old.execute("INSERT INTO roles (title) VALUES ('Old role')")
    old.commit()
    old.close()
    conn = get_connection(path)
    assert get_row(conn, "roles", 1)["channel"] == "text"
    conn.close()


def test_role_channel_helper(conn):
    from db.database import create_role
    role = create_role(conn, "R")
    assert interview.role_channel(conn, role) == "text" and interview.role_channel(conn, 999) == "text"
    update_row(conn, "roles", role, {"channel": "voice"})
    assert interview.role_channel(conn, role) == "voice"


# ---- consent notice ----
def make_voice(conn, token):
    role_id = get_row(conn, "links", token)["role_id"]
    update_row(conn, "roles", role_id, {"channel": "voice"})


def test_text_role_has_no_voice_paragraph(interview_client, token):
    info = interview_client.get(f"/interview/{token}/info").json()
    assert info["channel"] == "text" and info["notice"]["version"] == consent.CONSENT_VERSION
    assert not any(p["heading"].startswith("Voice") for p in info["notice"]["points"])


def test_voice_role_notice_says_the_browser_vendor_may_process_audio(conn, interview_client, token):
    make_voice(conn, token)
    info = interview_client.get(f"/interview/{token}/info").json()
    voice = info["notice"]["points"][-1]
    assert info["channel"] == "voice" and info["notice"]["version"].endswith("+voice")
    assert "browser's vendor" in voice["text"] and "may process your audio" in voice["text"]
    assert "never receives or stores audio" in voice["text"]


def test_voice_consent_stores_the_voice_version(conn, interview_client, token):
    make_voice(conn, token)
    version = interview_client.get(f"/interview/{token}/info").json()["notice"]["version"]
    assert interview_client.post(f"/interview/{token}/consent",
                                 json={"agree": True, "notice_version": version}).status_code == 200
    assert list_rows(conn, "candidates")[0]["consent_version"] == version


def test_voice_consent_refuses_the_text_notice_version(conn, interview_client, token):
    make_voice(conn, token)
    response = interview_client.post(f"/interview/{token}/consent",
                                     json={"agree": True, "notice_version": consent.version(False, False)})
    assert response.status_code == 400 and list_rows(conn, "candidates") == []


def test_view_carries_the_channel_so_resume_works_after_the_link_expires(conn, interview_client, token):
    make_voice(conn, token)
    first = interview_client.post(f"/interview/{token}/consent", json={"agree": True}).json()
    assert first["channel"] == "voice"
    resumed = interview_client.post(f"/interview/{token}/resume", json={"session_key": first["session_key"]}).json()
    assert resumed["channel"] == "voice"


def test_version_combinations():
    assert consent.version() == consent.CONSENT_VERSION
    assert consent.version(True, True) == consent.CONSENT_VERSION + "+github+voice"
    assert len(consent.get_notice(True, True)["points"]) == 8


# ---- voice stays in the browser ----
def test_server_has_no_audio_route(interview_client):
    from backend.main import app
    paths = app.openapi()["paths"]
    assert not any("audio" in path or "voice" in path or "speech" in path for path in paths)
    interview_paths = {p: spec for p, spec in paths.items() if p.startswith("/interview")}
    # The only multipart route is the optional document picture; nothing accepts audio.
    multipart = {p for p, spec in interview_paths.items()
                 for method in spec.values() if "multipart/form-data" in str(method.get("requestBody", {}))}
    assert multipart == {"/interview/{token}/document"}


def test_page_uses_browser_speech_only_and_never_uploads_audio():
    for needed in ("SpeechRecognition", "webkitSpeechRecognition", "speechSynthesis", "getUserMedia"):
        assert needed in INTERVIEW_PAGE, needed
    for forbidden in ("MediaRecorder", "new Blob", "audio/webm"):
        assert forbidden not in INTERVIEW_PAGE, forbidden


def test_only_the_document_picture_is_uploaded_with_a_form():
    """FormData is used once, for the optional document picture (images only), never for audio."""
    assert INTERVIEW_PAGE.count("new FormData()") == 1 and 'form.append("file", file)' in INTERVIEW_PAGE
    assert 'accept="image/png,image/jpeg,image/gif,image/webp"' in INTERVIEW_PAGE


def test_page_has_mic_button_test_and_read_aloud_toggle_inside_a_hidden_block():
    for element in ('id="mic"', 'id="mic-test"', 'id="read-aloud"'):
        assert element in INTERVIEW_PAGE
    assert re.search(r'<div id="voice-tools" hidden>', INTERVIEW_PAGE)
    assert 'view.channel === "voice"' in INTERVIEW_PAGE


def test_page_falls_back_to_typing_on_every_failure():
    assert INTERVIEW_PAGE.count("You can keep typing") >= 1
    for message in ("not supported in this browser", "Could not start dictation", "Could not use the microphone"):
        assert message in INTERVIEW_PAGE
    assert "recognition.onerror" in INTERVIEW_PAGE and "stopListening();" in INTERVIEW_PAGE


def test_intake_page_has_the_channel_choice():
    source = (FRONTEND / "intake.html").read_text(encoding="utf-8")
    assert 'name="channel"' in source and 'value="voice"' in source and 'value="text"' in source


# ---- the physical requirement field on the same intake form ----
def test_intake_saves_the_physical_requirement_trimmed(conn, intake_client):
    role_id = intake_client.post("/employer/intake", data={**GOOD_FORM, "physical_requirement": " Lifts 20 kg "}).json()["role_id"]
    assert get_row(conn, "roles", role_id)["physical_requirement"] == "Lifts 20 kg"


def test_intake_without_a_physical_requirement_stores_none(conn, intake_client):
    role_id = intake_client.post("/employer/intake", data=GOOD_FORM).json()["role_id"]
    assert get_row(conn, "roles", role_id)["physical_requirement"] is None


def test_intake_refuses_an_over_long_physical_requirement(conn, intake_client):
    response = intake_client.post("/employer/intake", data={**GOOD_FORM, "physical_requirement": "x" * 501})
    assert response.status_code == 400 and list_rows(conn, "roles") == []
