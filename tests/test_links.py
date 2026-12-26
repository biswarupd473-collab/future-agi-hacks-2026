# test_links.py
# Tests private interview links: creating them, checking them, and the candidate intro page.
# Uses an in-memory database; no LLM or network is needed.

from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient

from backend.deps import get_db
from backend.links import LinkError, check_link, create_link
from backend.main import app
from db.database import create_role, get_connection, get_row, update_row


@pytest.fixture
def conn():
    connection = get_connection(":memory:")
    yield connection
    connection.close()


@pytest.fixture
def approved_role(conn):
    role_id = create_role(conn, "Club member")
    update_row(conn, "roles", role_id, {"approved": 1})
    return role_id


@pytest.fixture
def client(conn):
    app.dependency_overrides[get_db] = lambda: conn
    yield TestClient(app)
    app.dependency_overrides.clear()


# ---- create_link ----

def test_create_link_makes_long_unique_tokens(conn, approved_role):
    first = create_link(conn, approved_role)
    second = create_link(conn, approved_role)
    assert len(first["token"]) >= 40 and first["token"] != second["token"]
    row = get_row(conn, "links", first["token"])
    assert row["role_id"] == approved_role and row["used_count"] == 0 and row["max_uses"] == 50


def test_unapproved_role_cannot_get_a_link(conn):
    role_id = create_role(conn, "Draft role")
    with pytest.raises(LinkError) as error:
        create_link(conn, role_id)
    assert error.value.kind == "not_approved"


def test_unknown_role_cannot_get_a_link(conn):
    with pytest.raises(LinkError) as error:
        create_link(conn, 999)
    assert error.value.kind == "invalid"


@pytest.mark.parametrize("hours,uses", [(0, 5), (721, 5), (-1, 5), (24, 0), (24, 1001)])
def test_out_of_range_numbers_are_refused(conn, approved_role, hours, uses):
    with pytest.raises(LinkError) as error:
        create_link(conn, approved_role, expires_in_hours=hours, max_uses=uses)
    assert error.value.kind == "invalid"


# ---- check_link ----

def test_valid_link_passes(conn, approved_role):
    token = create_link(conn, approved_role)["token"]
    assert check_link(conn, token)["role_id"] == approved_role


def test_fake_token_is_invalid(conn, approved_role):
    for fake in ("nope", "", "' OR 1=1 --", "a" * 5000):
        with pytest.raises(LinkError) as error:
            check_link(conn, fake)
        assert error.value.kind == "invalid"


def test_expired_link_is_refused(conn, approved_role):
    token = create_link(conn, approved_role)["token"]
    past = (datetime.now(timezone.utc) - timedelta(seconds=1)).isoformat()
    update_row(conn, "links", token, {"expires_at": past})
    with pytest.raises(LinkError) as error:
        check_link(conn, token)
    assert error.value.kind == "expired"


def test_used_up_link_is_refused(conn, approved_role):
    token = create_link(conn, approved_role, max_uses=2)["token"]
    update_row(conn, "links", token, {"used_count": 1})
    check_link(conn, token)
    update_row(conn, "links", token, {"used_count": 2})
    with pytest.raises(LinkError) as error:
        check_link(conn, token)
    assert error.value.kind == "used_up"


def test_link_stops_working_if_role_is_no_longer_approved(conn, approved_role):
    token = create_link(conn, approved_role)["token"]
    update_row(conn, "roles", approved_role, {"approved": 0})
    with pytest.raises(LinkError) as error:
        check_link(conn, token)
    assert error.value.kind == "not_approved"


# ---- employer route ----

def test_route_creates_link_with_url(client, approved_role):
    body = client.post(f"/employer/link/{approved_role}").json()
    assert body["url"].endswith("/interview/" + body["token"])
    assert body["url"].startswith("http")


def test_route_accepts_options(client, conn, approved_role):
    body = client.post(f"/employer/link/{approved_role}",
                       json={"expires_in_hours": 1, "max_uses": 3}).json()
    assert body["max_uses"] == 3
    assert get_row(conn, "links", body["token"])["max_uses"] == 3


def test_route_errors(client, conn):
    draft = create_role(conn, "Draft")
    assert client.post(f"/employer/link/{draft}").status_code == 409
    assert client.post("/employer/link/999").status_code == 404
    update_row(conn, "roles", draft, {"approved": 1})
    assert client.post(f"/employer/link/{draft}", json={"max_uses": 0}).status_code == 400
    assert client.post(f"/employer/link/{draft}", json={"max_uses": "five"}).status_code == 400
    assert client.post(f"/employer/link/{draft}", json={"max_uses": True}).status_code == 400


# ---- candidate pages ----

def test_valid_link_opens_intro_page(client, approved_role):
    token = client.post(f"/employer/link/{approved_role}").json()["token"]
    response = client.get(f"/interview/{token}")
    assert response.status_code == 200 and "AI-assisted" in response.text


def test_info_shows_only_the_title_and_the_notice(client, approved_role):
    token = client.post(f"/employer/link/{approved_role}").json()["token"]
    data = client.get(f"/interview/{token}/info").json()
    # No brief, scorecard or weights; only the title, time and the public AI-use notice.
    assert set(data) == {"title", "minutes", "notice", "verification_enabled", "channel", "documents_enabled", "language"}
    assert data["title"] == "Club member" and data["minutes"] == 30


def test_fake_token_is_refused_with_clear_message(client):
    page = client.get("/interview/not-a-real-token")
    assert page.status_code == 404 and "not valid" in page.text
    info = client.get("/interview/not-a-real-token/info")
    assert info.status_code == 404 and "not valid" in info.json()["detail"]


def test_expired_and_used_up_links_show_gone_pages(client, conn, approved_role):
    token = client.post(f"/employer/link/{approved_role}").json()["token"]
    update_row(conn, "links", token, {"used_count": 50})
    assert client.get(f"/interview/{token}").status_code == 410
    update_row(conn, "links", token, {"used_count": 0,
                                      "expires_at": (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat()})
    page = client.get(f"/interview/{token}")
    assert page.status_code == 410 and "expired" in page.text


def test_unapproved_role_link_is_closed(client, conn, approved_role):
    token = client.post(f"/employer/link/{approved_role}").json()["token"]
    update_row(conn, "roles", approved_role, {"approved": 0})
    assert client.get(f"/interview/{token}").status_code == 403
