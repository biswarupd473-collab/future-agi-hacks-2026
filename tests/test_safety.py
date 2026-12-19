# test_safety.py
# Tests the safety nets: friendly errors without internals, demo mode seeding that never overwrites,
# database migration of old files, and the edge cases from Prompt 14 that cross several modules.

import sqlite3

import pytest
from fastapi.testclient import TestClient

from backend import demo_mode, routes_interview
from backend.deps import get_db
from backend.main import app
from db.database import create_role, delete_row, get_connection, list_rows


# ---- friendly errors ----

def test_unexpected_error_shows_a_friendly_message_without_internals(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("secret internal detail: /home/app/.env")

    conn = get_connection(":memory:")
    app.dependency_overrides[get_db] = lambda: conn
    monkeypatch.setattr(routes_interview, "check_link", boom)
    try:
        response = TestClient(app, raise_server_exceptions=False).get("/interview/anything/info")
    finally:
        app.dependency_overrides.clear()
        conn.close()
    assert response.status_code == 500
    assert "Something went wrong" in response.json()["detail"]
    assert "secret" not in response.text and "RuntimeError" not in response.text


def test_unknown_page_is_a_plain_404():
    assert TestClient(app).get("/nothing-here").status_code == 404


# ---- demo mode ----

@pytest.fixture
def demo_files(tmp_path, monkeypatch):
    demo = tmp_path / "demo.db"
    seeded = get_connection(demo)
    create_role(seeded, "Seeded role")
    seeded.close()
    monkeypatch.setattr(demo_mode, "DEMO_DB", demo)
    monkeypatch.setenv("HIRING_DB_PATH", str(tmp_path / "live.db"))
    return tmp_path


def test_demo_mode_copies_the_demo_database_when_none_exists(demo_files, monkeypatch):
    monkeypatch.setenv("DEMO_MODE", "1")
    assert demo_mode.prepare_demo_database() is True
    conn = get_connection(demo_files / "live.db")
    assert [r["title"] for r in list_rows(conn, "roles")] == ["Seeded role"]


def test_demo_mode_never_overwrites_existing_data(demo_files, monkeypatch):
    monkeypatch.setenv("DEMO_MODE", "true")
    live = get_connection(demo_files / "live.db")
    create_role(live, "Real role")
    live.close()
    assert demo_mode.prepare_demo_database() is False
    assert [r["title"] for r in list_rows(get_connection(demo_files / "live.db"), "roles")] == ["Real role"]


@pytest.mark.parametrize("value", ["", "0", "no", "off"])
def test_demo_mode_is_off_unless_switched_on(demo_files, monkeypatch, value):
    monkeypatch.setenv("DEMO_MODE", value)
    assert demo_mode.prepare_demo_database() is False and not (demo_files / "live.db").exists()


def test_demo_mode_without_a_demo_file_does_nothing(demo_files, monkeypatch):
    monkeypatch.setenv("DEMO_MODE", "1")
    monkeypatch.setattr(demo_mode, "DEMO_DB", demo_files / "missing.db")
    assert demo_mode.prepare_demo_database() is False


# ---- database migration ----

def test_old_database_files_get_the_new_columns(tmp_path):
    old = tmp_path / "old.db"
    raw = sqlite3.connect(old)
    raw.executescript("""
        CREATE TABLE roles (id INTEGER PRIMARY KEY AUTOINCREMENT, title TEXT NOT NULL, brief_json TEXT,
            conditions_json TEXT, metrics_json TEXT, approved INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);
        CREATE TABLE candidates (id INTEGER PRIMARY KEY AUTOINCREMENT, role_id INTEGER NOT NULL,
            redacted_text TEXT, original_text TEXT, consent INTEGER NOT NULL DEFAULT 0,
            status TEXT NOT NULL DEFAULT 'new');
        CREATE TABLE scores (id INTEGER PRIMARY KEY AUTOINCREMENT, candidate_id INTEGER NOT NULL,
            quality TEXT NOT NULL, score REAL, confidence TEXT, reason TEXT, checker_status TEXT);
    """)
    raw.commit()
    raw.close()
    conn = get_connection(old)
    columns = {r["name"] for r in conn.execute("PRAGMA table_info(candidates)")}
    assert {"session_hash", "progress_json", "started_at", "display_name", "contact"} <= columns
    assert {"evidence_ids", "checker_note"} <= {r["name"] for r in conn.execute("PRAGMA table_info(scores)")}
    get_connection(old)  # opening again must not fail or duplicate columns


def test_delete_row_removes_children_and_reports_missing_rows():
    conn = get_connection(":memory:")
    role_id = create_role(conn, "R")
    assert delete_row(conn, "roles", role_id) is True
    assert delete_row(conn, "roles", role_id) is False
    with pytest.raises(ValueError):
        delete_row(conn, "nope", 1)
