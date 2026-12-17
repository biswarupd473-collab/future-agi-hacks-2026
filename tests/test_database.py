# test_database.py
# Tests the SQLite helpers in db/database.py.
# It exists to prove tables are created and rows can be written and read back.

import sqlite3

import pytest

from db.database import (create_role, get_connection, get_role, get_row,
                         insert_row, list_rows, update_row)


@pytest.fixture
def conn():
    """A fresh in-memory database for each test."""
    connection = get_connection(":memory:")
    yield connection
    connection.close()


def test_all_tables_are_created(conn):
    names = {r["name"] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table'")}
    expected = {"roles", "role_files", "scorecards", "links", "candidates",
                "interview_turns", "evidence", "scores", "flags", "decisions"}
    assert expected <= names


def test_create_role_and_read_it_back(conn):
    role_id = create_role(
        conn, "Club core-team member",
        brief={"summary": "Runs events"},
        conditions={"hours": "10/week"},
        metrics={"tasks_per_week": 5})
    role = get_role(conn, role_id)
    assert role["title"] == "Club core-team member"
    assert role["brief_json"] == {"summary": "Runs events"}
    assert role["conditions_json"] == {"hours": "10/week"}
    assert role["metrics_json"] == {"tasks_per_week": 5}
    assert role["approved"] is False
    assert role["created_at"]


def test_role_without_optional_fields(conn):
    role = get_role(conn, create_role(conn, "Intern"))
    assert role["brief_json"] is None


def test_get_missing_role_returns_none(conn):
    assert get_role(conn, 999) is None


def test_empty_title_is_rejected(conn):
    with pytest.raises(ValueError):
        create_role(conn, "   ")


def test_unicode_and_very_long_title(conn):
    title = "Intern \u0995\u09b0\u09cd\u09ae\u09c0 " + "x" * 10000
    assert get_role(conn, create_role(conn, title))["title"] == title.strip()


def test_link_uses_token_as_key(conn):
    role_id = create_role(conn, "Intern")
    token = insert_row(conn, "links", {"token": "abc123", "role_id": role_id, "max_uses": 3})
    assert token == "abc123"
    link = get_row(conn, "links", "abc123")
    assert link["max_uses"] == 3 and link["used_count"] == 0


def test_list_rows_filters_by_candidate(conn):
    role_id = create_role(conn, "Intern")
    a = insert_row(conn, "candidates", {"role_id": role_id})
    b = insert_row(conn, "candidates", {"role_id": role_id})
    insert_row(conn, "evidence", {"candidate_id": a, "quality": "Q2", "quote": "I built X", "turn_no": 3})
    insert_row(conn, "evidence", {"candidate_id": b, "quality": "Q2", "quote": "I did Y", "turn_no": 2})
    rows = list_rows(conn, "evidence", candidate_id=a)
    assert len(rows) == 1 and rows[0]["quote"] == "I built X"


def test_score_can_be_null_for_insufficient_evidence(conn):
    cand = insert_row(conn, "candidates", {"role_id": create_role(conn, "Intern")})
    score_id = insert_row(conn, "scores", {"candidate_id": cand, "quality": "Q4", "score": None})
    assert get_row(conn, "scores", score_id)["score"] is None


def test_score_above_five_is_rejected(conn):
    cand = insert_row(conn, "candidates", {"role_id": create_role(conn, "Intern")})
    with pytest.raises(sqlite3.IntegrityError):
        insert_row(conn, "scores", {"candidate_id": cand, "quality": "Q1", "score": 6})


def test_deleting_candidate_deletes_their_data(conn):
    cand = insert_row(conn, "candidates", {"role_id": create_role(conn, "Intern")})
    insert_row(conn, "flags", {"candidate_id": cand, "type": "mismatch", "note": "dates"})
    conn.execute("DELETE FROM candidates WHERE id = ?", (cand,))
    assert list_rows(conn, "flags", candidate_id=cand) == []


def test_row_with_missing_parent_is_rejected(conn):
    with pytest.raises(sqlite3.IntegrityError):
        insert_row(conn, "candidates", {"role_id": 999})


def test_unknown_table_or_column_is_rejected(conn):
    with pytest.raises(ValueError):
        insert_row(conn, "roles; DROP TABLE roles", {"title": "x"})
    with pytest.raises(ValueError):
        insert_row(conn, "roles", {"nope": "x"})
    with pytest.raises(ValueError):
        list_rows(conn, "roles", nope=1)


def test_update_row_changes_values_and_reports_missing_rows(conn):
    role_id = create_role(conn, "Intern")
    assert update_row(conn, "roles", role_id, {"approved": 1, "title": "Senior intern"}) is True
    role = get_role(conn, role_id)
    assert role["approved"] is True and role["title"] == "Senior intern"
    assert update_row(conn, "roles", 999, {"approved": 1}) is False


def test_update_row_rejects_bad_columns(conn):
    role_id = create_role(conn, "Intern")
    with pytest.raises(ValueError):
        update_row(conn, "roles", role_id, {"nope": 1})
    with pytest.raises(ValueError):
        update_row(conn, "roles", role_id, {})