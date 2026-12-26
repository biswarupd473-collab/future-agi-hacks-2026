# test_consent.py
# Tests the AI-use notice: its content, the /info route, and that consent stores the notice version and time.
# It exists because the notice is a legal-style promise to candidates and must not silently lose a point.
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend import consent, routes_interview, scorecard
from backend.deps import get_db
from backend.links import create_link
from backend.main import app
from db.database import create_role, get_connection, get_row, list_rows
from tests.test_scorecard import WEIGHTS, make_plan


@pytest.fixture
def conn():
    connection = get_connection(":memory:")
    yield connection
    connection.close()


@pytest.fixture
def token(conn):
    """An approved role with one open link."""
    role_id = create_role(conn, "Club member", conditions={"hours": "10/week"},
                          metrics={"success_measures": "3 events", "weights": WEIGHTS})
    plan = make_plan()
    scorecard.save_plan(conn, role_id, plan.brief,
                        scorecard.build_scorecard(plan, scorecard.normalize_weights(WEIGHTS)))
    scorecard.approve(conn, role_id)
    return create_link(conn, role_id, max_uses=5)["token"]


@pytest.fixture
def client(conn, monkeypatch):
    monkeypatch.setattr(routes_interview, "_score_in_background", lambda cid: None)
    app.dependency_overrides[get_db] = lambda: conn
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_notice_has_version_and_all_required_points():
    notice = consent.get_notice()
    headings = [p["heading"] for p in notice["points"]]
    assert notice["version"] == consent.CONSENT_VERSION
    assert headings == ["AI is used", "What is recorded", "How long it is kept", "Human review", "Optional details", "Delete your data"]
    assert all(p["text"].strip() for p in notice["points"])


def test_info_route_returns_the_notice(client, token):
    data = client.get(f"/interview/{token}/info").json()
    assert data["notice"]["version"] == consent.CONSENT_VERSION
    assert len(data["notice"]["points"]) == 6


def test_info_route_still_rejects_an_invalid_link(client):
    response = client.get("/interview/not-a-real-token/info")
    assert response.status_code == 404 and "notice" not in response.json()


def test_consent_stores_version_and_time(client, conn, token):
    response = client.post(f"/interview/{token}/consent",
                           json={"agree": True, "notice_version": consent.CONSENT_VERSION})
    assert response.status_code == 200
    candidate = list_rows(conn, "candidates")[0]
    assert candidate["consent_version"] == consent.CONSENT_VERSION
    assert candidate["consent_at"]


def test_consent_without_a_version_uses_the_current_one(client, conn, token):
    assert client.post(f"/interview/{token}/consent", json={"agree": True}).status_code == 200
    assert list_rows(conn, "candidates")[0]["consent_version"] == consent.CONSENT_VERSION


def test_consent_with_an_old_notice_version_is_refused_and_uses_no_link_use(client, conn, token):
    response = client.post(f"/interview/{token}/consent", json={"agree": True, "notice_version": "old-v0"})
    assert response.status_code == 400 and "reload" in response.json()["detail"]
    assert list_rows(conn, "candidates") == []
    assert get_row(conn, "links", token)["used_count"] == 0


def test_consent_not_agreed_stores_nothing(client, conn, token):
    assert client.post(f"/interview/{token}/consent", json={"agree": False}).status_code == 400
    assert list_rows(conn, "candidates") == []


def test_old_database_gets_the_new_columns(tmp_path):
    import sqlite3
    path = tmp_path / "old.db"
    old = sqlite3.connect(path)
    old.execute("CREATE TABLE roles (id INTEGER PRIMARY KEY AUTOINCREMENT, title TEXT NOT NULL, brief_json TEXT, "
                "conditions_json TEXT, metrics_json TEXT, approved INTEGER NOT NULL DEFAULT 0, created_at TEXT)")
    old.execute("CREATE TABLE candidates (id INTEGER PRIMARY KEY AUTOINCREMENT, role_id INTEGER NOT NULL, "
                "redacted_text TEXT, original_text TEXT, consent INTEGER NOT NULL DEFAULT 0, "
                "status TEXT NOT NULL DEFAULT 'new')")
    old.commit()
    old.close()
    conn = get_connection(path)
    columns = [r["name"] for r in conn.execute("PRAGMA table_info(candidates)")]
    conn.close()
    assert "consent_version" in columns and "consent_at" in columns


def test_interview_page_shows_the_ai_badge_and_renders_the_notice_safely():
    page = Path(__file__).resolve().parent.parent / "frontend" / "interview.html"
    html = page.read_text(encoding="utf-8")
    assert 'class="ai-badge"' in html and "notice_version" in html
    assert ".innerHTML" not in html
